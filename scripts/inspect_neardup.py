import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def tile(path, size):
    with Image.open(path) as im:
        return im.convert("L").resize((size, size), Image.BILINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--kermany_root", required=True)
    ap.add_argument("--per_group", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--size", type=int, default=224)
    a = ap.parse_args()
    sp = Path(a.splits)
    pairs = pd.read_csv(sp / "near_duplicate_pairs.csv")
    split = pd.read_csv(sp / "split.csv")
    removed = pd.read_csv(sp / "removed.csv")
    info = {r.image_id: (str(Path(a.kermany_root) / r.rel_path), r.label, r.patient_id) for r in split.itertuples()}
    root_prefix = str(Path(a.kermany_root))
    for r in removed.itertuples():
        rel = r.path.split("/kermany/", 1)[1] if "/kermany/" in r.path else r.path
        name = Path(r.path).name
        parts = name.split("-")
        info[r.image_id] = (str(Path(root_prefix) / rel), parts[0].upper(), "K" + parts[1])
    pairs["label_a"] = [info[i][1] for i in pairs["image_a"]]
    pairs["label_b"] = [info[i][1] for i in pairs["image_b"]]
    pairs["same_label"] = pairs["label_a"] == pairs["label_b"]
    summary = {
        "pairs": int(len(pairs)),
        "pairs_by_hamming": {int(k): int(v) for k, v in pairs["hamming"].value_counts().sort_index().items()},
        "same_label_fraction_by_hamming": {int(k): float(v) for k, v in pairs.groupby("hamming")["same_label"].mean().items()},
        "label_pairs": {f"{x}|{y}": int(n) for (x, y), n in pairs.groupby(["label_a", "label_b"]).size().items()},
        "subset_pairs": {f"{x}|{y}": int(n) for (x, y), n in pairs.groupby(["subset_a", "subset_b"]).size().items()},
        "sample_seed": a.seed,
        "sample_rule": f"{a.per_group} pairs drawn at random from hamming 0-1 and {a.per_group} from hamming 3-4",
    }
    rng = np.random.default_rng(a.seed)
    low = pairs[pairs["hamming"] <= 1]
    high = pairs[pairs["hamming"] >= 3]
    pick = []
    for g in [low, high]:
        if len(g):
            pick.append(g.iloc[rng.choice(len(g), size=min(a.per_group, len(g)), replace=False)])
    sample = pd.concat(pick) if pick else pairs.head(0)
    s = a.size
    pad = 28
    cols = 3
    rows = (len(sample) + cols - 1) // cols
    canvas = Image.new("L", (cols * (2 * s + 20), max(1, rows) * (s + pad)), 255)
    draw = ImageDraw.Draw(canvas)
    for k, r in enumerate(sample.itertuples()):
        x0 = (k % cols) * (2 * s + 20)
        y0 = (k // cols) * (s + pad)
        canvas.paste(tile(info[r.image_a][0], s), (x0, y0 + pad))
        canvas.paste(tile(info[r.image_b][0], s), (x0 + s, y0 + pad))
        draw.text((x0 + 2, y0 + 2), f"#{k + 1} d={r.hamming} {r.label_a}/{r.subset_a} {info[r.image_a][2]}", fill=0)
        draw.text((x0 + 2, y0 + 14), f"{r.label_b}/{r.subset_b} {info[r.image_b][2]}", fill=0)
    canvas.save(sp / "neardup_pairs.png")
    sample[["image_a", "subset_a", "label_a", "image_b", "subset_b", "label_b", "hamming"]].to_csv(
        sp / "neardup_sample.csv", index=False)
    (sp / "neardup_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
