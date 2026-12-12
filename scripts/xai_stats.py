import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import load_config
from octbench.metrics import holm, rank_biserial, safe_wilcoxon

MEASURES = ["deletion_auc", "insertion_auc", "randomisation_abs_spearman", "stability_spearman"]
LOWER_BETTER = {"deletion_auc": True, "insertion_auc": False, "randomisation_abs_spearman": True,
                "stability_spearman": False}


def compare(a, b, ginv, counts):
    d = a - b
    w = counts[:, ginv].astype(float)
    boot = (w * d[None, :]).sum(1) / w.sum(1)
    return {"mean_diff": float(d.mean()), "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)), "wilcoxon_p": safe_wilcoxon(d),
            "zero_differences": int((d == 0).sum()), "rank_biserial": rank_biserial(d), "n_images": int(len(d))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    st = cfg["stats"]
    xdir = Path(a.results) / "xai" / a.tag
    out = Path(a.results) / "metrics" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    groups = pd.read_csv(Path(a.splits) / "split.csv", usecols=["image_id", "group_id"]).set_index("image_id")["group_id"]
    frames = []
    for m in cfg["models"]:
        for s in cfg["xai"]["seeds"]:
            d = pd.read_csv(xdir / m / ("seed" + str(s)) / "measures.csv")
            d.insert(0, "seed", s)
            d.insert(0, "model", m)
            frames.append(d)
    allm = pd.concat(frames)
    allm["correct"] = allm["label_index"] == allm["pred_index"]
    allm["randomisation_abs_spearman"] = allm["randomisation_spearman"].abs()
    summ = allm.groupby(["model", "seed", "explainer"])[MEASURES + ["randomisation_spearman", "seconds"]].agg(["mean", "median", "std"])
    summ.columns = [f"{c}_{k}" for c, k in summ.columns]
    summ.reset_index().to_csv(out / "xai_summary.csv", index=False)
    rng = np.random.default_rng(st["bootstrap_seed"])
    ids = allm["image_id"].drop_duplicates().sort_values().values
    g = groups.loc[ids].values
    gcodes, ginv_all = np.unique(g, return_inverse=True)
    pos = {i: k for k, i in enumerate(ids)}
    counts = rng.multinomial(len(gcodes), np.full(len(gcodes), 1.0 / len(gcodes)), size=st["bootstrap_resamples"])
    rows = []
    for s in cfg["xai"]["seeds"]:
        for m in cfg["models"]:
            sub = allm[(allm["model"] == m) & (allm["seed"] == s)]
            exps = sorted(sub["explainer"].unique())
            for e1, e2 in combinations(exps, 2):
                x1 = sub[sub["explainer"] == e1].set_index("image_id").loc[ids]
                x2 = sub[sub["explainer"] == e2].set_index("image_id").loc[ids]
                for meas in MEASURES:
                    r = compare(x1[meas].values, x2[meas].values, ginv_all, counts)
                    r.update({"family": f"explainers_within_{m}", "seed": s, "measure": meas, "a": e1, "b": e2})
                    rows.append(r)
        cam = allm[(allm["explainer"] == "gradcam") & (allm["seed"] == s)]
        for m1, m2 in combinations(list(cfg["models"]), 2):
            x1 = cam[cam["model"] == m1].set_index("image_id").loc[ids]
            x2 = cam[cam["model"] == m2].set_index("image_id").loc[ids]
            for meas in MEASURES:
                r = compare(x1[meas].values, x2[meas].values, ginv_all, counts)
                r.update({"family": "gradcam_between_models", "seed": s, "measure": meas, "a": m1, "b": m2})
                rows.append(r)
    res = pd.DataFrame(rows)
    res["p_holm"] = np.nan
    for _, idx in res.groupby(["family", "seed", "measure"]).groups.items():
        res.loc[idx, "p_holm"] = holm(res.loc[idx, "wilcoxon_p"].values)
    excl = (res["ci_low"] > 0) | (res["ci_high"] < 0)
    sig = (res["p_holm"] < st["alpha"]) & excl
    a_better = np.where(res["measure"].map(LOWER_BETTER), res["mean_diff"] < 0, res["mean_diff"] > 0)
    res["verdict"] = np.where(~sig, "not significant", np.where(a_better, res["a"] + " better", res["b"] + " better"))
    cols = ["family", "seed", "measure", "a", "b", "n_images", "mean_diff", "ci_low", "ci_high", "wilcoxon_p",
            "p_holm", "zero_differences", "rank_biserial", "verdict"]
    res[cols].to_csv(out / "xai_pairwise.csv", index=False)
    print(summ.reset_index().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
