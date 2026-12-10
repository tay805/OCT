import hashlib
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

KERMANY_PATTERN = re.compile(r"^(CNV|DME|DRUSEN|NORMAL)-(\d+)-(\d+)\.jpe?g$", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
OCTDL_MAP = {"DME": "DME", "NO": "NORMAL"}


def index_kermany(root):
    rows = []
    skipped = []
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        m = KERMANY_PATTERN.match(p.name)
        if m is None:
            skipped.append(str(p))
            continue
        parts = [x.lower() for x in p.relative_to(root).parts[:-1]]
        if "test" in parts:
            official = "test"
        elif "train" in parts:
            official = "train"
        elif "val" in parts:
            official = "val"
        else:
            official = "unknown"
        rows.append({
            "path": str(p),
            "image_id": p.name,
            "label": m.group(1).upper(),
            "patient_id": "K" + m.group(2),
            "official_split": official,
            "folder_label": p.parent.name.upper(),
        })
    return pd.DataFrame(rows), skipped


def index_octdl(root):
    root = Path(root)
    csvs = sorted(root.rglob("OCTDL_labels.csv"))
    if not csvs:
        raise FileNotFoundError("OCTDL_labels.csv not found under " + str(root))
    labels = pd.read_csv(csvs[0])
    cols = {c.lower(): c for c in labels.columns}
    need = ["file_name", "disease", "patient_id"]
    missing = [c for c in need if c not in cols]
    if missing:
        raise KeyError("OCTDL_labels.csv lacks columns " + str(missing) + "; found " + str(list(labels.columns)))
    files = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            files.setdefault(p.stem, []).append(p)
    rows = []
    unmatched = []
    for _, r in labels.iterrows():
        stem = Path(str(r[cols["file_name"]])).stem
        hits = files.get(stem, [])
        if len(hits) != 1:
            unmatched.append({"file_name": r[cols["file_name"]], "n_matches": len(hits)})
            continue
        disease = str(r[cols["disease"]]).upper()
        rows.append({
            "path": str(hits[0]),
            "image_id": hits[0].name,
            "label_octdl": disease,
            "label": OCTDL_MAP.get(disease, ""),
            "in_label_space": disease in OCTDL_MAP,
            "patient_id": "O" + str(r[cols["patient_id"]]),
            "eye": r[cols["eye"]] if "eye" in cols else "",
        })
    return pd.DataFrame(rows), pd.DataFrame(unmatched)


def _hash_one(path):
    with Image.open(path) as im:
        g = im.convert("L")
        arr = np.asarray(g)
        md5 = hashlib.md5(arr.tobytes() + str(arr.shape).encode()).hexdigest()
        ph = int(str(imagehash.phash(g, hash_size=8)), 16)
        return md5, ph, arr.shape[0], arr.shape[1]


def hash_images(paths, workers=4):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(_hash_one, paths, chunksize=256))
    md5 = [o[0] for o in out]
    ph = np.array([o[1] for o in out], dtype=np.uint64)
    h = [o[2] for o in out]
    w = [o[3] for o in out]
    return md5, ph, h, w


def _popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    b = x.view(np.uint8).reshape(x.shape + (8,))
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return table[b].sum(axis=-1)


def near_duplicate_pairs(hashes_a, groups_a, hashes_b, groups_b, max_dist, same=False, block=512):
    pairs = []
    within = 0
    groups_a = np.asarray(groups_a)
    groups_b = np.asarray(groups_b)
    n = len(hashes_a)
    for s in range(0, n, block):
        a = hashes_a[s:s + block]
        d = _popcount64(np.bitwise_xor(a[:, None], hashes_b[None, :]))
        ii, jj = np.nonzero(d <= max_dist)
        ii = ii + s
        if same:
            keep = jj > ii
            ii, jj = ii[keep], jj[keep]
        cross = groups_a[ii] != groups_b[jj]
        within += int((~cross).sum())
        ii, jj = ii[cross], jj[cross]
        dd = d[ii - s, jj]
        pairs.append(np.stack([ii, jj, dd], axis=1))
    out = np.concatenate(pairs).astype(np.int64) if pairs else np.zeros((0, 3), dtype=np.int64)
    return out, within


def cached_hashes(paths, cache_dir, workers=4, chunk=5000):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    done = {}
    for f in sorted(cache_dir.glob("part_*.csv")):
        c = pd.read_csv(f, dtype={"md5": str, "phash": str})
        for r in c.itertuples():
            done[r.path] = (r.md5, int(r.phash), int(r.height), int(r.width))
    todo = [p for p in paths if p not in done]
    n_parts = len(list(cache_dir.glob("part_*.csv")))
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        md5, ph, h, w = hash_images(part, workers)
        rows = pd.DataFrame({"path": part, "md5": md5, "phash": [str(int(x)) for x in ph], "height": h, "width": w})
        target = cache_dir / ("part_%05d.csv" % n_parts)
        tmp = cache_dir / ("part_%05d.csv.tmp" % n_parts)
        rows.to_csv(tmp, index=False)
        os.replace(tmp, target)
        n_parts += 1
        for r in rows.itertuples():
            done[r.path] = (r.md5, int(r.phash), int(r.height), int(r.width))
        print("hashed", min(s + chunk, len(todo)), "of", len(todo))
    md5 = [done[p][0] for p in paths]
    ph = np.array([done[p][1] for p in paths], dtype=np.uint64)
    return md5, ph, [done[p][2] for p in paths], [done[p][3] for p in paths]


def _ssim_one(args):
    from skimage.metrics import structural_similarity
    pa, pb, size = args
    imgs = []
    for p in (pa, pb):
        with Image.open(p) as im:
            imgs.append(np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float64))
    return float(structural_similarity(imgs[0], imgs[1], data_range=255.0))


def cached_ssim(path_pairs, cache_dir, size, workers=4, chunk=2000):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    done = {}
    for f in sorted(cache_dir.glob("part_*.csv")):
        for r in pd.read_csv(f).itertuples():
            done[(r.path_a, r.path_b)] = float(r.ssim)
    todo = [p for p in dict.fromkeys(path_pairs) if p not in done]
    n_parts = len(list(cache_dir.glob("part_*.csv")))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for s in range(0, len(todo), chunk):
            part = todo[s:s + chunk]
            vals = list(ex.map(_ssim_one, [(a, b, size) for a, b in part], chunksize=32))
            rows = pd.DataFrame({"path_a": [a for a, _ in part], "path_b": [b for _, b in part], "ssim": vals})
            tmp = cache_dir / ("part_%05d.csv.tmp" % n_parts)
            rows.to_csv(tmp, index=False)
            os.replace(tmp, cache_dir / ("part_%05d.csv" % n_parts))
            n_parts += 1
            done.update({(a, b): v for (a, b), v in zip(part, vals)})
            print("ssim", min(s + chunk, len(todo)), "of", len(todo), flush=True)
    return np.array([done[p] for p in path_pairs], dtype=np.float64)
