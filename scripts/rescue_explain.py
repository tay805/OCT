import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_fill_holes, gaussian_filter
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.cache import open_cache
from octbench.common import file_sha256, load_config, read_json, write_json
from octbench.train import build_model
from octbench.xai import Explainer


def retina_mask(img, sigma):
    b = gaussian_filter(img, sigma)
    m = b > threshold_otsu(b)
    out = np.zeros_like(m)
    for j in range(m.shape[1]):
        r = np.where(m[:, j])[0]
        if len(r):
            out[r[0]:r[-1] + 1, j] = True
    return binary_fill_holes(out)


def overlay(img, cam, mask):
    g = (img * 255).astype(np.uint8)
    c = cam / cam.max() if cam.max() > 0 else cam
    rgb = np.stack([g, g, g], -1).astype(float)
    heat = np.stack([c, np.clip(1 - np.abs(c - 0.5) * 2, 0, 1) * c, np.zeros_like(c)], -1) * 255
    rgb = 0.6 * rgb + 0.4 * heat
    edge = mask ^ np.roll(mask, 1, 0)
    rgb[edge] = [0, 255, 255]
    left = Image.fromarray(np.stack([g, g, g], -1))
    right = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
    tile = Image.new("RGB", (left.width * 2, left.height))
    tile.paste(left, (0, 0))
    tile.paste(right, (left.width, 0))
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--octdl_cache", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rc = cfg["robustness"]
    t = cfg["train"]
    classes = cfg["classes"]
    k_dme = classes.index("DME")
    k_cnv = classes.index("CNV")
    models = list(cfg["models"])
    out = Path(a.results) / "robustness" / a.tag / "rescue"
    out.mkdir(parents=True, exist_ok=True)
    fused = pd.read_csv(Path(a.results) / "fusion" / a.tag / "octdl_predictions.csv")
    key = {"fusion": file_sha256(Path(a.results) / "fusion" / a.tag / "octdl_predictions.csv"), "robustness": rc,
           "xai": cfg["xai"]["target_layers"]}
    if (out / "rescue_meta.json").exists() and read_json(out / "rescue_meta.json").get("key") == key:
        print("skip", out)
        return
    pred_dir = Path(a.results) / "predictions" / a.tag
    avg = {}
    for m in models:
        ps = [pd.read_csv(pred_dir / m / ("seed" + str(s)) / "octdl.csv").set_index("image_id") for s in cfg["seeds"]]
        avg[m] = sum(p[["p_" + c for c in classes]] for p in ps) / len(ps)
    dme = fused[fused["label_index"] == k_dme].copy()
    dme["group_kind"] = np.where((dme["pred_ensemble"] == k_cnv) & (dme["pred_m2"] == k_dme), "rescued",
                                 np.where(dme["pred_ensemble"] == k_dme, "found_by_ensemble", "missed_by_m2"))
    pdme = np.stack([avg[m].loc[dme["image_id"], "p_DME"].values for m in models], 1)
    votes = np.stack([avg[m].loc[dme["image_id"]].values.argmax(1) == k_dme for m in models], 1)
    dme["models_voting_dme"] = [";".join(np.array(models)[v]) for v in votes]
    dme["n_models_voting_dme"] = votes.sum(1)
    dme["explained_model"] = np.array(models)[pdme.argmax(1)]
    dme["explained_model_p_dme"] = pdme.max(1)
    idx = pd.read_csv(Path(a.splits) / "octdl_index.csv").reset_index().set_index("image_id")
    images = open_cache(a.octdl_cache)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    share = np.full(len(dme), np.nan)
    area = np.full(len(dme), np.nan)
    tiles = {"rescued": [], "found_by_ensemble": []}
    for m in models:
        sel = np.where(dme["explained_model"].values == m)[0]
        if not len(sel):
            continue
        run_dir = Path(a.results) / a.tag / m / ("seed" + str(rc["rescue_seed"]))
        ckpt = run_dir / "best.pt"
        if file_sha256(ckpt) != read_json(run_dir / "run.json")["best_checkpoint_sha256"]:
            raise RuntimeError("checkpoint hash differs from run.json: " + str(ckpt))
        model = build_model(cfg["models"][m], len(classes), pretrained=False)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.to(device).eval()
        ex = Explainer(model, cfg["xai"]["target_layers"][m], t, cfg["xai"], getattr(model, "num_prefix_tokens", 0))
        for i in sel:
            row = idx.loc[dme["image_id"].values[i], "index"]
            x = torch.from_numpy(np.array(images[[row]])).float().div(255.0)[:, None].to(device)
            x1 = F.interpolate(x, size=(t["image_size"], t["image_size"]), mode="bilinear", align_corners=False,
                               antialias=True)
            cam = ex.cam(x1, torch.tensor([k_dme], device=device), False)[0].cpu().numpy()
            img = x1[0, 0].cpu().numpy()
            mask = retina_mask(img, rc["retina_blur_sigma_px"])
            share[i] = float(cam[mask].sum() / cam.sum()) if cam.sum() > 0 else np.nan
            area[i] = float(mask.mean())
            kind = dme["group_kind"].values[i]
            if kind in tiles and len(tiles[kind]) < rc["rescue_figure_max"]:
                tiles[kind].append(overlay(img, cam, mask))
        del model, ex
    dme["cam_share_in_retina"] = share
    dme["retina_area_share"] = area
    cols = ["image_id", "group", "group_kind", "pred_ensemble", "pred_m2", "models_voting_dme", "n_models_voting_dme",
            "explained_model", "explained_model_p_dme", "cam_share_in_retina", "retina_area_share"]
    dme[cols].to_csv(out / "octdl_dme_rescue.csv", index=False)
    summary = dme.groupby("group_kind").agg(
        n=("image_id", "size"), median_models_voting_dme=("n_models_voting_dme", "median"),
        median_cam_share_in_retina=("cam_share_in_retina", "median"),
        median_retina_area_share=("retina_area_share", "median")).reset_index()
    summary.to_csv(out / "octdl_dme_rescue_summary.csv", index=False)
    for kind, ts in tiles.items():
        if not ts:
            continue
        w, h = ts[0].size
        cols_n = 4
        rows_n = (len(ts) + cols_n - 1) // cols_n
        grid = Image.new("RGB", (cols_n * w, rows_n * h), "white")
        for j, tile in enumerate(ts):
            grid.paste(tile, ((j % cols_n) * w, (j // cols_n) * h))
        grid.save(out / (kind + "_gradcam.png"))
    write_json(out / "rescue_meta.json", {"key": key})
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
