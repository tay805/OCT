import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import file_sha256, load_config, obj_sha256, read_json, write_json
from octbench.metrics import pairwise, run_metrics, verdicts


def load_set(pred_dir, model, seed, name, classes):
    df = pd.read_csv(Path(pred_dir) / model / ("seed" + str(seed)) / (name + ".csv"))
    return df, df[["p_" + c for c in classes]].values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    st = cfg["stats"]
    classes = cfg["classes"]
    models = list(cfg["models"])
    seeds = cfg["seeds"]
    pred_dir = Path(a.results) / "predictions" / a.tag
    out = Path(a.results) / "metrics" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for m in models:
        for s in seeds:
            for name in st["datasets"]:
                f = pred_dir / m / ("seed" + str(s)) / (name + ".csv")
                inputs[str(f.relative_to(pred_dir))] = file_sha256(f)
    split = pd.read_csv(Path(a.splits) / "split.csv", usecols=["image_id", "group_id"])
    octdl = pd.read_csv(Path(a.splits) / "octdl_index.csv", usecols=["image_id", "patient_id", "label_octdl"])
    key = {"inputs": inputs, "stats": st, "split": file_sha256(Path(a.splits) / "split.csv"),
           "octdl_index": file_sha256(Path(a.splits) / "octdl_index.csv")}
    key_hash = obj_sha256(key)
    if (out / "metrics_meta.json").exists() and read_json(out / "metrics_meta.json").get("key_hash") == key_hash:
        print("skip", out)
        return
    gmap = {"kermany_test": dict(zip(split["image_id"], split["group_id"])),
            "octdl": dict(zip(octdl["image_id"], octdl["patient_id"]))}
    per_run = []
    pair_tables = []
    ood = []
    for name in st["datasets"]:
        avg = {}
        ref_ids = None
        for m in models:
            ps = []
            for s in seeds:
                df, P = load_set(pred_dir, m, s, name, classes)
                if ref_ids is None:
                    ref_ids = df["image_id"].values
                    y_all = df["label_index"].values
                if not np.array_equal(df["image_id"].values, ref_ids):
                    raise RuntimeError("prediction files list different images: " + name)
                keep = y_all >= 0
                r = run_metrics(P[keep], y_all[keep], classes, st["ece_bins"])
                r.update({"model": m, "seed": s, "dataset": name})
                per_run.append(r)
                ps.append(P)
                if name == "octdl":
                    lab = octdl.set_index("image_id").loc[df["image_id"], "label_octdl"].values
                    pred = np.array(classes)[P.argmax(1)]
                    for lo in sorted(set(lab[~keep])):
                        sel = lab == lo
                        row = {"model": m, "seed": s, "octdl_class": lo, "n_images": int(sel.sum())}
                        for c in classes:
                            row["predicted_" + c] = int((pred[sel] == c).sum())
                        ood.append(row)
            avg[m] = np.mean(ps, axis=0)
        keep = y_all >= 0
        groups = np.array([gmap[name][i] for i in ref_ids[keep]])
        for m in models:
            r = run_metrics(avg[m][keep], y_all[keep], classes, st["ece_bins"])
            r.update({"model": m, "seed": "mean_softmax", "dataset": name})
            per_run.append(r)
        df, fams = pairwise({m: avg[m][keep] for m in models}, y_all[keep], groups, classes,
                            st["bootstrap_resamples"], st["bootstrap_seed"])
        df = verdicts(df, fams, st["alpha"])
        df.insert(0, "dataset", name)
        pair_tables.append(df)
        print(name, "done", flush=True)
    pr = pd.DataFrame(per_run)
    pr["classes_present"] = pr["classes_present"].apply(lambda x: "|".join(x))
    pr.to_csv(out / "per_run.csv", index=False)
    num = [c for c in pr.columns if c not in ("model", "seed", "dataset", "classes_present")]
    seeds_only = pr[pr["seed"] != "mean_softmax"].copy()
    seeds_only[num] = seeds_only[num].apply(pd.to_numeric)
    summ = seeds_only.groupby(["dataset", "model"])[num].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ.reset_index().to_csv(out / "summary_mean_sd.csv", index=False)
    pd.concat(pair_tables).to_csv(out / "pairwise.csv", index=False)
    pd.DataFrame(ood).to_csv(out / "octdl_out_of_label_space.csv", index=False)
    write_json(out / "metrics_meta.json", {"key_hash": key_hash, "key": key})
    print(summ.reset_index()[["dataset", "model", "macro_f1_mean", "macro_f1_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
