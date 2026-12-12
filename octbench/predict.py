from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from octbench.cache import open_cache
from octbench.common import file_sha256, obj_sha256, read_json, write_json
from octbench.train import CachedDataset, build_model, predict

KERMANY_SUBSETS = ["val_select", "val_tune", "test_extended", "test"]


def predict_run(cfg, model_key, seed, split_csv, kermany_cache, octdl_index, octdl_cache, results_dir, tag="benchmark"):
    run_dir = Path(results_dir) / tag / model_key / ("seed" + str(seed))
    run = read_json(run_dir / "run.json")
    ckpt = run_dir / "best.pt"
    ckpt_sha = file_sha256(ckpt)
    if ckpt_sha != run["best_checkpoint_sha256"]:
        raise RuntimeError("checkpoint hash differs from run.json: " + str(ckpt))
    out = Path(results_dir) / "predictions" / tag / model_key / ("seed" + str(seed))
    out.mkdir(parents=True, exist_ok=True)
    key = {"checkpoint_sha256": ckpt_sha, "split_sha256": file_sha256(split_csv),
           "octdl_index_sha256": file_sha256(octdl_index), "train": cfg["train"], "inference": cfg["inference"]}
    key_hash = obj_sha256(key)
    meta_path = out / "meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    if meta.get("key_hash") != key_hash:
        meta = {"key_hash": key_hash, "key": key, "done": []}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = cfg["classes"]
    cls_idx = {c: i for i, c in enumerate(classes)}
    model = build_model(cfg["models"][model_key], len(classes), pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.to(device)
    inf = cfg["inference"]
    jobs = []
    df = pd.read_csv(split_csv)
    for s in KERMANY_SUBSETS:
        part = df[df["subset"] == s]
        jobs.append(("kermany_" + s, kermany_cache, part.index.values, part["image_id"].values,
                     part["label"].map(cls_idx).values))
    o = pd.read_csv(octdl_index)
    jobs.append(("octdl", octdl_cache, o.index.values, o["image_id"].values,
                 o["label"].map(cls_idx).fillna(-1).astype(int).values))
    for name, cache_dir, rows, ids, labels in jobs:
        if name in meta["done"] and (out / (name + ".csv")).exists():
            continue
        images = open_cache(cache_dir)
        loader = DataLoader(CachedDataset(images, rows, labels), batch_size=inf["batch_size"], shuffle=False,
                            num_workers=cfg["train"]["num_workers"], pin_memory=True)
        probs, y = predict(model, loader, device, inf["amp"], cfg["train"])
        res = pd.DataFrame({"image_id": ids, "label_index": y})
        for i, c in enumerate(classes):
            res["p_" + c] = probs[:, i]
        res["pred_index"] = probs.argmax(1)
        tmp = out / (name + ".csv.tmp")
        res.to_csv(tmp, index=False)
        tmp.replace(out / (name + ".csv"))
        meta["done"] = sorted(set(meta["done"]) | {name})
        write_json(meta_path, meta)
        print(model_key, seed, name, len(res), flush=True)
    return out
