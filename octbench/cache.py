import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from octbench.common import file_sha256


def _load(args):
    path, size = args
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def build_cache(index_csv, data_root, out_dir, size, workers=4, block=2000):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(index_csv)
    meta_path = out_dir / "meta.json"
    meta = {"index_sha256": file_sha256(index_csv), "size": size, "n": len(df), "block": block}
    arr_path = out_dir / "images.u8"
    done_path = out_dir / "blocks_done.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) == meta and arr_path.exists():
        done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
        arr = np.memmap(arr_path, dtype=np.uint8, mode="r+", shape=(len(df), size, size))
    else:
        for p in [arr_path, done_path]:
            if p.exists():
                p.unlink()
        arr = np.memmap(arr_path, dtype=np.uint8, mode="w+", shape=(len(df), size, size))
        meta_path.write_text(json.dumps(meta))
        done = set()
    paths = [str(Path(data_root) / p) for p in df["rel_path"]]
    n_blocks = (len(df) + block - 1) // block
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for b in range(n_blocks):
            if b in done:
                continue
            s, e = b * block, min(len(df), (b + 1) * block)
            for k, img in enumerate(ex.map(_load, [(p, size) for p in paths[s:e]], chunksize=64)):
                arr[s + k] = img
            arr.flush()
            done.add(b)
            tmp = done_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(done)))
            os.replace(tmp, done_path)
            print("cached block", b + 1, "of", n_blocks, flush=True)
    return arr_path


def open_cache(out_dir):
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    done = set(json.loads((out_dir / "blocks_done.json").read_text()))
    if len(done) != (meta["n"] + meta["block"] - 1) // meta["block"]:
        raise RuntimeError("image cache incomplete: " + str(out_dir))
    return np.memmap(out_dir / "images.u8", dtype=np.uint8, mode="r", shape=(meta["n"], meta["size"], meta["size"]))
