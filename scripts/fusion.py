import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import file_sha256, load_config, obj_sha256, read_json, write_json
from octbench.fusion import (_macro_f1, apply_m2, choose_tau, features, fit_m1, group_counts, majority_vote,
                             paired_event, paired_f1, predict_m1)
from octbench.metrics import holm, run_metrics

SETS = ["kermany_val_tune", "kermany_test", "octdl"]
METHODS = ["m1", "m2"]


def load(pred_dir, models, seeds, name, classes):
    probs = []
    ids = None
    for m in models:
        ps = []
        for s in seeds:
            d = pd.read_csv(pred_dir / m / ("seed" + str(s)) / (name + ".csv"))
            if ids is None:
                ids = d["image_id"].values
                y = d["label_index"].values
            if not np.array_equal(d["image_id"].values, ids):
                raise RuntimeError("prediction files list different images: " + name)
            ps.append(d[["p_" + c for c in classes]].values)
        probs.append(np.mean(ps, 0))
    return ids, y, probs


def endpoints(classes):
    c = {n: i for i, n in enumerate(classes)}
    return [
        ("octdl", "dme_sensitivity", "primary", "higher", lambda y: y == c["DME"], lambda p: p == c["DME"]),
        ("octdl", "normal_called_dme", "safety", "lower", lambda y: y == c["NORMAL"], lambda p: p == c["DME"]),
        ("octdl", "macro_f1", "secondary", "higher", None, None),
        ("kermany_test", "cnv_called_dme", "safety", "lower", lambda y: y == c["CNV"], lambda p: p == c["DME"]),
        ("kermany_test", "macro_f1", "safety", "higher", None, None),
        ("kermany_test", "dme_sensitivity", "secondary", "higher", lambda y: y == c["DME"], lambda p: p == c["DME"]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    fc = cfg["fusion"]
    st = cfg["stats"]
    classes = cfg["classes"]
    k = len(classes)
    k_cnv = classes.index("CNV")
    k_dme = classes.index("DME")
    models = list(cfg["models"])
    seeds = cfg["seeds"]
    pred_dir = Path(a.results) / "predictions" / a.tag
    out = Path(a.results) / "fusion" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for m in models:
        for s in seeds:
            for name in SETS:
                f = pred_dir / m / ("seed" + str(s)) / (name + ".csv")
                inputs[str(f.relative_to(pred_dir))] = file_sha256(f)
    key = {"inputs": inputs, "fusion": fc, "stats": st, "split": file_sha256(Path(a.splits) / "split.csv"),
           "octdl_index": file_sha256(Path(a.splits) / "octdl_index.csv")}
    key_hash = obj_sha256(key)
    if (out / "fusion_meta.json").exists() and read_json(out / "fusion_meta.json").get("key_hash") == key_hash:
        print("skip", out)
        return
    split = pd.read_csv(Path(a.splits) / "split.csv", usecols=["image_id", "group_id"])
    octdl = pd.read_csv(Path(a.splits) / "octdl_index.csv", usecols=["image_id", "patient_id"])
    gk = dict(zip(split["image_id"], split["group_id"]))
    go = dict(zip(octdl["image_id"], octdl["patient_id"]))
    data = {}
    for name in SETS:
        ids, y, probs = load(pred_dir, models, seeds, name, classes)
        gm = go if name == "octdl" else gk
        data[name] = {"ids": ids, "y": y, "probs": probs, "groups": np.array([gm[i] for i in ids]),
                      "X": features(probs, fc["m1_prob_floor"])}
    vt = data["kermany_val_tune"]
    m1 = fit_m1(vt["X"], vt["y"], vt["groups"], fc["m1_c_grid"], fc["cv_folds"], fc["cv_seed"], k)
    grid = np.round(np.arange(fc["m2_tau_grid_start"], fc["m2_tau_grid_stop"] + 1e-9, fc["m2_tau_grid_step"]), 4)
    tau, base_rate, tau_rows = choose_tau(vt["probs"], vt["y"], grid, fc["m2_max_extra_cnv_to_dme"], k_cnv, k_dme)
    pd.DataFrame(tau_rows).to_csv(out / "m2_tau_search.csv", index=False)
    ens_vt = np.mean(vt["probs"], 0).argmax(1)
    with open(out / "m1_model.pkl", "wb") as f:
        pickle.dump(m1, f)
    fit_info = {
        "m1_c": m1["c"], "m1_cv_macro_f1": {str(c): v for c, v in m1["cv_macro_f1"].items()},
        "m1_coefficients": m1["clf"].coef_.tolist(), "m1_intercept": m1["clf"].intercept_.tolist(),
        "m1_feature_names": [m + ":log_p_" + c for m in models for c in classes] + ["sd_p_" + c for c in classes] + ["entropy_mean"],
        "m2_tau": tau, "m2_tau_none_means": "no threshold met the limit, so M2 equals the ensemble",
        "val_tune_n_images": int(len(vt["y"])), "val_tune_n_groups": int(len(np.unique(vt["groups"]))),
        "val_tune_ensemble_cnv_called_dme": base_rate,
        "val_tune_ensemble_dme_called_cnv": int(((vt["y"] == k_dme) & (ens_vt == k_cnv)).sum()),
        "val_tune_ensemble_cnv_called_dme_n": int(((vt["y"] == k_cnv) & (ens_vt == k_dme)).sum()),
        "val_tune_n_dme": int((vt["y"] == k_dme).sum()), "val_tune_n_cnv": int((vt["y"] == k_cnv).sum()),
    }
    write_json(out / "fit.json", fit_info)
    preds = {}
    probs_out = {}
    changed = []
    for name in ["kermany_test", "octdl"]:
        d = data[name]
        P1 = predict_m1(m1, d["X"])
        p2 = apply_m2(d["probs"], tau, k_cnv, k_dme)[0] if tau is not None else np.mean(d["probs"], 0).argmax(1)
        ens = np.mean(d["probs"], 0)
        pr = {"m1": P1.argmax(1), "m2": p2, "ensemble": ens.argmax(1), "majority_vote": majority_vote(d["probs"])}
        for m, P in zip(models, d["probs"]):
            pr[m] = P.argmax(1)
        preds[name] = pr
        probs_out[name] = {"m1": P1, "ensemble": ens}
        df = pd.DataFrame({"image_id": d["ids"], "label_index": d["y"], "group": d["groups"]})
        for c, P in zip(classes, P1.T):
            df["m1_p_" + c] = P
        for n, p in pr.items():
            df["pred_" + n] = p
        df.to_csv(out / (name + "_predictions.csv"), index=False)
        diff = (pr["m1"] != pr["ensemble"]) | (pr["m2"] != pr["ensemble"])
        for i in np.where(diff)[0]:
            row = {"dataset": name, "image_id": d["ids"][i], "label_index": int(d["y"][i]),
                   "ensemble": classes[pr["ensemble"][i]], "m1": classes[pr["m1"][i]], "m2": classes[pr["m2"][i]]}
            for m, P in zip(models, d["probs"]):
                row[m + "_pred"] = classes[int(P[i].argmax())]
                row[m + "_p_DME"] = float(P[i, k_dme])
            changed.append(row)
    pd.DataFrame(changed).to_csv(out / "changed_decisions.csv", index=False)
    table = []
    for name in ["kermany_test", "octdl"]:
        d = data[name]
        keep = d["y"] >= 0
        for n, p in preds[name].items():
            y = d["y"][keep]
            q = p[keep]
            row = {"dataset": name, "method": n, "n_images": int(keep.sum())}
            for c, i in [("CNV", k_cnv), ("DME", k_dme)]:
                if (y == i).any():
                    row[c + "_sensitivity"] = float((q[y == i] == i).mean())
            for c in classes:
                i = classes.index(c)
                if c != "DME" and (y == i).any():
                    row[c + "_called_DME"] = float((q[y == i] == k_dme).mean())
            if n in probs_out[name]:
                r = run_metrics(probs_out[name][n][keep], y, classes, st["ece_bins"])
                row.update({"macro_f1": r["macro_f1"], "brier": r["brier"], "ece": r["ece"]})
            else:
                row["macro_f1"] = float(_macro_f1(y, q, k))
            table.append(row)
    pd.DataFrame(table).to_csv(out / "endpoints_by_method.csv", index=False)
    rows = []
    for ds, ep, role, better, sub, ev in endpoints(classes):
        d = data[ds]
        keep = d["y"] >= 0
        mask = keep if sub is None else (keep & sub(d["y"]))
        g = d["groups"][mask]
        counts = group_counts(g, st["bootstrap_resamples"], st["bootstrap_seed"])
        for meth in METHODS:
            for comp in fc["comparators"]:
                pa = preds[ds][meth][mask]
                pb = preds[ds][comp][mask]
                if ev is None:
                    r = paired_f1(pa, pb, d["y"][mask], g, counts, k)
                else:
                    r = paired_event(ev(pa), ev(pb), g, counts)
                r.update({"dataset": ds, "endpoint": ep, "role": role, "better_is": better,
                          "method": meth, "comparator": comp, "post_hoc": comp in fc["post_hoc_comparators"]})
                rows.append(r)
    res = pd.DataFrame(rows)
    res["p_holm"] = np.nan
    for (ds, ep), idx in res.groupby(["dataset", "endpoint"]).groups.items():
        res.loc[idx, "p_holm"] = holm(res.loc[idx, "p"].values)
    sig = (res["p_holm"] < st["alpha"]) & ((res["ci_low"] > 0) | (res["ci_high"] < 0))
    up = res["diff"] > 0
    good = np.where(res["better_is"] == "higher", up, ~up)
    res["verdict"] = np.where(~sig, "not separable", np.where(good, "method better", "method worse"))
    res.to_csv(out / "paired_tests.csv", index=False)
    summary = []
    for meth in METHODS:
        for comp in fc["comparators"]:
            q = res[(res["method"] == meth) & (res["comparator"] == comp)]
            prim = q[q["role"] == "primary"]["verdict"].tolist()
            worse = q[(q["role"] == "safety") & (q["verdict"] == "method worse")]["endpoint"].tolist()
            summary.append({"method": meth, "comparator": comp, "post_hoc": comp in fc["post_hoc_comparators"],
                            "primary_verdict": prim[0] if prim else None, "safety_worse": ";".join(worse),
                            "improvement": bool(prim and prim[0] == "method better" and not worse)})
    pd.DataFrame(summary).to_csv(out / "decision.csv", index=False)
    write_json(out / "fusion_meta.json", {"key_hash": key_hash, "inputs": inputs})
    print(pd.DataFrame(table).round(4).to_string(index=False))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
