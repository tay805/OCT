import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import load_config, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    classes = cfg["classes"]
    models = list(cfg["models"])
    pred_dir = Path(a.results) / "predictions" / a.tag
    idx = pd.read_csv(Path(a.splits) / "octdl_index.csv").set_index("image_id")
    probs = {}
    ids = None
    for m in models:
        ps = []
        for s in cfg["seeds"]:
            d = pd.read_csv(pred_dir / m / ("seed" + str(s)) / "octdl.csv")
            if ids is None:
                ids = d["image_id"].values
                y = d["label_index"].values
            if not np.array_equal(d["image_id"].values, ids):
                raise RuntimeError("prediction files list different images")
            ps.append(d[["p_" + c for c in classes]].values)
        probs[m] = np.array(ps)
    k_dme = classes.index("DME")
    k_norm = classes.index("NORMAL")
    dme = y == k_dme
    nor = y == k_norm
    per_run_miss = np.array([[probs[m][s][dme].argmax(1) != k_dme for s in range(len(cfg["seeds"]))] for m in models])
    avg = {m: probs[m].mean(0) for m in models}
    pm = np.array([avg[m][dme].argmax(1) for m in models])
    ens = np.mean([avg[m] for m in models], 0)
    ens_pred = ens[dme].argmax(1)
    pid = idx.loc[ids[dme], "patient_id"].values
    g = pd.DataFrame({"pid": pid, "miss": ens_pred != k_dme}).groupby("pid")["miss"].agg(["size", "sum"])
    h = idx.loc[ids, "height"].values
    w = idx.loc[ids, "width"].values
    hit = dme & (ens.argmax(1) == k_dme)
    miss = dme & (ens.argmax(1) != k_dme)
    out = {
        "n_dme": int(dme.sum()), "n_normal": int(nor.sum()),
        "dme_images_missed_by_k_of_runs": np.bincount(per_run_miss.sum((0, 1)), minlength=per_run_miss.shape[0] * per_run_miss.shape[1] + 1).tolist(),
        "seed_avg_dme_sensitivity": {m: float((avg[m][dme].argmax(1) == k_dme).mean()) for m in models},
        "seed_avg_normal_not_called_dme": {m: float((avg[m][nor].argmax(1) != k_dme).mean()) for m in models},
        "dme_missed_by_all_models": int((pm != k_dme).all(0).sum()),
        "dme_found_by_all_models": int((pm == k_dme).all(0).sum()),
        "oracle_any_model_dme_sensitivity": float((pm == k_dme).any(0).mean()),
        "mean_softmax_ensemble_dme_sensitivity": float((ens_pred == k_dme).mean()),
        "mean_softmax_ensemble_normal_accuracy": float((ens[nor].argmax(1) == k_norm).mean()),
        "ensemble_dme_predicted_as": {classes[c]: int((ens_pred == c).sum()) for c in range(len(classes))},
        "ensemble_missed_dme_median_p_dme": float(np.median(ens[dme][ens_pred != k_dme, k_dme])) if (ens_pred != k_dme).any() else None,
        "dme_patients": int(len(g)), "dme_patients_with_any_miss": int((g["sum"] > 0).sum()),
        "dme_patients_all_images_missed": int((g["sum"] == g["size"]).sum()),
        "width_median_hit_miss_normal": [float(np.median(w[hit])), float(np.median(w[miss])), float(np.median(w[nor]))],
        "height_median_hit_miss_normal": [float(np.median(h[hit])), float(np.median(h[miss])), float(np.median(h[nor]))],
        "aspect_median_hit_miss_normal": [float(np.median((w / h)[hit])), float(np.median((w / h)[miss])), float(np.median((w / h)[nor]))],
        "width_hit_vs_miss_mannwhitney_p": float(mannwhitneyu(w[hit], w[miss]).pvalue),
        "aspect_hit_vs_miss_mannwhitney_p": float(mannwhitneyu((w / h)[hit], (w / h)[miss]).pvalue),
    }
    out_dir = Path(a.results) / "analysis" / a.tag
    write_json(out_dir / "octdl_dme_gap.json", out)
    print(out)


if __name__ == "__main__":
    main()
