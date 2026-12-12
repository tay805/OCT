import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.cache import open_cache
from octbench.common import file_sha256, load_config, obj_sha256, read_json, write_json
from octbench.train import build_model, gpu_transform


def gpu_info():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, check=True).stdout.strip()
        name, driver = [x.strip() for x in q.split(",")[:2]]
        return name, driver
    except Exception:
        return "none", "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--kermany_cache", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cc = cfg["compute"]
    inf = cfg["inference"]
    t = cfg["train"]
    out = Path(a.results) / "compute" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu, driver = gpu_info()
    env = {"gpu": gpu, "driver": driver, "cuda": torch.version.cuda, "torch": torch.__version__,
           "timm": timm.__version__}
    key_hash = obj_sha256({"compute": cc, "inference": inf, "models": cfg["models"], "env": env})
    split = pd.read_csv(Path(a.splits) / "split.csv")
    rows_idx = split.index[split["subset"] == "test"].values
    images = None
    bs = inf["batch_size"]
    n_batches = cc["warmup_batches"] + cc["timed_batches"]
    order = np.resize(rows_idx, n_batches * bs)
    rows = []
    for m in cfg["models"]:
        res_path = out / f"{m}.json"
        if res_path.exists() and read_json(res_path).get("key_hash") == key_hash:
            rows.append(read_json(res_path))
            continue
        if images is None:
            images = open_cache(a.kermany_cache)
        ckpt = Path(a.results) / a.tag / m / ("seed" + str(cc["seed"])) / "best.pt"
        model = build_model(cfg["models"][m], len(cfg["classes"]), pretrained=False)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.to(device).eval()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        pre_t, fwd_t = [], []
        with torch.no_grad():
            for b in range(n_batches):
                x = torch.from_numpy(np.array(images[np.sort(order[b * bs:(b + 1) * bs])]))[:, None].to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                xn = gpu_transform(x, t, False)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16, enabled=inf["amp"] and device.type == "cuda"):
                    p = torch.softmax(model(xn).float(), 1)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                if b >= cc["warmup_batches"]:
                    pre_t.append(t1 - t0)
                    fwd_t.append(t2 - t1)
        r = {"model": m, "batch_size": bs, "timed_batches": cc["timed_batches"],
             "warmup_batches": cc["warmup_batches"],
             "forward_ms_per_image_mean": float(np.mean(fwd_t) / bs * 1000),
             "forward_ms_per_image_sd_over_batches": float(np.std(fwd_t, ddof=1) / bs * 1000),
             "preprocess_ms_per_image_mean": float(np.mean(pre_t) / bs * 1000),
             "peak_inference_memory_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None,
             "checkpoint_sha256": file_sha256(ckpt), "key_hash": key_hash, **env}
        write_json(res_path, r)
        rows.append(r)
        print(m, round(r["forward_ms_per_image_mean"], 3), "ms/image", flush=True)
    comp = pd.DataFrame(rows).drop(columns=["key_hash"])
    train = []
    for m in cfg["models"]:
        for s in cfg["seeds"]:
            j = read_json(Path(a.results) / a.tag / m / ("seed" + str(s)) / "run.json")
            train.append({"model": m, "seed": s, "n_params": j["n_params"], "epochs_run": j["epochs_run"],
                          "train_wallclock_seconds": j["train_wallclock_seconds"],
                          "peak_train_memory_bytes": j["peak_train_memory_bytes"], "n_resumes": j["n_resumes"]})
    tr = pd.DataFrame(train)
    tr.to_csv(out / "training_per_run.csv", index=False)
    agg = tr.groupby("model").agg(n_params=("n_params", "first"),
                                  train_hours_mean=("train_wallclock_seconds", lambda x: x.mean() / 3600),
                                  train_hours_sd=("train_wallclock_seconds", lambda x: x.std() / 3600),
                                  epochs_mean=("epochs_run", "mean"),
                                  peak_train_memory_bytes_max=("peak_train_memory_bytes", "max")).reset_index()
    xs = []
    for m in cfg["models"]:
        for s in cfg["xai"]["seeds"]:
            f = Path(a.results) / "xai" / a.tag / m / ("seed" + str(s)) / "measures.csv"
            if f.exists():
                d = pd.read_csv(f)
                for e, g in d.groupby("explainer"):
                    xs.append({"model": m, "explainer": e, "explain_seconds_per_image_mean": g["seconds"].mean()})
    summary = agg.merge(comp, on="model")
    summary.to_csv(out / "compute_summary.csv", index=False)
    pd.DataFrame(xs).to_csv(out / "explain_seconds.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
