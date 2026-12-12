import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from octbench.cache import open_cache
from octbench.common import file_sha256, obj_sha256, read_json, write_json
from octbench.train import build_model, gpu_transform


def conditions(rc):
    out = []
    for kind, values in rc["corruptions"].items():
        for i, v in enumerate(values):
            out.append((kind, i + 1, float(v)))
    return out


def corrupt(x, kind, value, gen):
    if kind == "noise_sd":
        n = torch.randn(x.shape, generator=gen).to(x.device)
        return (x + value * n).clamp_(0, 1)
    if kind == "blur_sigma_px":
        k = 2 * math.ceil(3 * value) + 1
        return TF.gaussian_blur(x, [k, k], [value, value])
    if kind == "contrast_factor":
        m = x.mean((1, 2, 3), keepdim=True)
        return (m + value * (x - m)).clamp_(0, 1)
    if kind == "width_scale":
        h, w = x.shape[-2:]
        small = TF.resize(x, [h, max(2, int(round(w * value)))], interpolation=InterpolationMode.BILINEAR, antialias=True)
        return TF.resize(small, [h, w], interpolation=InterpolationMode.BILINEAR, antialias=True)
    raise ValueError(kind)


@torch.no_grad()
def corrupt_run(cfg, model_key, seed, split_csv, kermany_cache, octdl_index, octdl_cache, results_dir, tag="benchmark"):
    rc = cfg["robustness"]
    t = cfg["train"]
    classes = cfg["classes"]
    run_dir = Path(results_dir) / tag / model_key / ("seed" + str(seed))
    ckpt = run_dir / "best.pt"
    ckpt_sha = file_sha256(ckpt)
    if ckpt_sha != read_json(run_dir / "run.json")["best_checkpoint_sha256"]:
        raise RuntimeError("checkpoint hash differs from run.json: " + str(ckpt))
    out = Path(results_dir) / "robustness" / tag / "corrupt" / model_key / ("seed" + str(seed))
    out.mkdir(parents=True, exist_ok=True)
    key = {"checkpoint_sha256": ckpt_sha, "robustness": rc, "train": t, "inference": cfg["inference"],
           "split_sha256": file_sha256(split_csv), "octdl_index_sha256": file_sha256(octdl_index)}
    key_hash = obj_sha256(key)
    meta_path = out / "meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    if meta.get("key_hash") != key_hash:
        meta = {"key_hash": key_hash, "key": key, "done": []}
    conds = conditions(rc)
    names = [f"{d}__{k}_{s}" for d in rc["datasets"] for k, s, _ in conds]
    if all(n in meta["done"] and (out / (n + ".csv")).exists() for n in names):
        print("skip", out)
        return out
    cls_idx = {c: i for i, c in enumerate(classes)}
    sets = {}
    df = pd.read_csv(split_csv)
    part = df[df["subset"] == "test"]
    sets["kermany_test"] = (kermany_cache, part.index.values, part["image_id"].values, part["label"].map(cls_idx).values)
    o = pd.read_csv(octdl_index)
    sets["octdl"] = (octdl_cache, o.index.values, o["image_id"].values,
                     o["label"].map(cls_idx).fillna(-1).astype(int).values)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["models"][model_key], len(classes), pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.to(device).eval()
    bs = cfg["inference"]["batch_size"]
    amp = cfg["inference"]["amp"]
    for d in rc["datasets"]:
        cache_dir, rows, ids, labels = sets[d]
        images = open_cache(cache_dir)
        for kind, sev, value in conds:
            name = f"{d}__{kind}_{sev}"
            if name in meta["done"] and (out / (name + ".csv")).exists():
                continue
            probs = []
            for s in range(0, len(rows), bs):
                x = torch.from_numpy(np.array(images[rows[s:s + bs]])).to(device)[:, None].float().div_(255.0)
                gen = torch.Generator().manual_seed(int(rc["noise_seed"]) + s)
                x = corrupt(x, kind, value, gen)
                x = gpu_transform((x * 255.0).round_().clamp_(0, 255), t, False)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
                    logits = model(x)
                probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
            P = np.concatenate(probs)
            res = pd.DataFrame({"image_id": ids, "label_index": labels})
            for i, c in enumerate(classes):
                res["p_" + c] = P[:, i]
            tmp = out / (name + ".csv.tmp")
            res.to_csv(tmp, index=False)
            tmp.replace(out / (name + ".csv"))
            meta["done"] = sorted(set(meta["done"]) | {name})
            write_json(meta_path, meta)
        print(model_key, seed, d, "done", flush=True)
    return out
