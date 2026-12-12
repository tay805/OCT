import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import file_sha256, load_config, obj_sha256, read_json, write_json
from octbench.corrupt import conditions
from octbench.fusion import _macro_f1, apply_m2, choose_tau, group_counts, paired_event
from octbench.metrics import holm


def read_probs(path, classes):
    d = pd.read_csv(path)
    return d["image_id"].values, d["label_index"].values, d[["p_" + c for c in classes]].values


def endpoint_row(pred, y, k_dme, k_cnv, k_norm, k):
    keep = y >= 0
    y, p = y[keep], pred[keep]
    r = {"macro_f1": float(_macro_f1(y, p, k)), "dme_sensitivity": float((p[y == k_dme] == k_dme).mean())}
    if (y == k_cnv).any():
        r["cnv_called_dme"] = float((p[y == k_cnv] == k_dme).mean())
    if (y == k_norm).any():
        r["normal_called_dme"] = float((p[y == k_norm] == k_dme).mean())
    return r


def compare(pa, pb, y, groups, k_dme, st):
    m = y == k_dme
    g = groups[m]
    r = paired_event(pa[m] == k_dme, pb[m] == k_dme, g, group_counts(g, st["bootstrap_resamples"], st["bootstrap_seed"]))
    return {"m2_minus_ref": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "m2_only": r["n_a_only"],
            "ref_only": r["n_b_only"], "p": r["p"]}


def add_holm(df, alpha):
    df["p_holm"] = holm(df["p"].values)
    sig = (df["p_holm"] < alpha) & ((df["ci_low"] > 0) | (df["ci_high"] < 0))
    df["verdict"] = np.where(~sig, "not separable", np.where(df["m2_minus_ref"] > 0, "M2 higher", "M2 lower"))
    return df


def line_plot(curves, xs, path, title):
    W, H, pad = 640, 400, 50
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([pad, pad, W - pad, H - pad], outline="black")
    colours = [(31, 119, 180), (214, 39, 40), (44, 160, 44)]
    x0, x1 = min(xs), max(xs)
    for n, (label, ys) in enumerate(curves.items()):
        pts = [(pad + (x - x0) / (x1 - x0) * (W - 2 * pad), H - pad - y * (H - 2 * pad)) for x, y in zip(xs, ys)]
        d.line(pts, fill=colours[n % 3], width=2)
        d.text((pad + 5, pad + 5 + 14 * n), label, fill=colours[n % 3])
    d.text((pad, 15), title, fill="black")
    d.text((pad, H - pad + 8), f"tau {x0:.2f}", fill="black")
    d.text((W - pad - 60, H - pad + 8), f"tau {x1:.2f}", fill="black")
    d.text((5, pad - 5), "1.0", fill="black")
    d.text((5, H - pad - 5), "0.0", fill="black")
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rc = cfg["robustness"]
    fc = cfg["fusion"]
    st = cfg["stats"]
    classes = cfg["classes"]
    k = len(classes)
    k_dme, k_cnv, k_norm = classes.index("DME"), classes.index("CNV"), classes.index("NORMAL")
    models = list(cfg["models"])
    seeds = cfg["seeds"]
    tau = rc["m2_tau"]
    res = Path(a.results)
    pred_dir = res / "predictions" / a.tag
    cor_dir = res / "robustness" / a.tag / "corrupt"
    out = res / "robustness" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    conds = conditions(rc)
    inputs = {}
    for m in models:
        for s in seeds:
            for n in ["kermany_val_tune", "kermany_test", "octdl"]:
                f = pred_dir / m / ("seed" + str(s)) / (n + ".csv")
                inputs[str(f.relative_to(res))] = file_sha256(f)
            for d in rc["datasets"]:
                for kind, sev, _ in conds:
                    f = cor_dir / m / ("seed" + str(s)) / f"{d}__{kind}_{sev}.csv"
                    inputs[str(f.relative_to(res))] = file_sha256(f)
    key_hash = obj_sha256({"inputs": inputs, "robustness": rc, "fusion": fc, "stats": st})
    if (out / "robustness_meta.json").exists() and read_json(out / "robustness_meta.json").get("key_hash") == key_hash:
        print("skip", out)
        return
    split = pd.read_csv(Path(a.splits) / "split.csv", usecols=["image_id", "group_id"])
    gk = dict(zip(split["image_id"], split["group_id"]))
    go = dict(zip(*pd.read_csv(Path(a.splits) / "octdl_index.csv", usecols=["image_id", "patient_id"]).values.T))
    gmap = {"kermany_val_tune": gk, "kermany_test": gk, "octdl": go}
    P = {}
    Y = {}
    G = {}
    for n in ["kermany_val_tune", "kermany_test", "octdl"]:
        P[n] = {}
        for m in models:
            for s in seeds:
                ids, y, p = read_probs(pred_dir / m / ("seed" + str(s)) / (n + ".csv"), classes)
                P[n][(m, s)] = p
        Y[n] = y
        G[n] = np.array([gmap[n][i] for i in ids])
    avg = {n: [np.mean([P[n][(m, s)] for s in seeds], 0) for m in models] for n in P}

    r1 = []
    for s in seeds:
        for n in ["kermany_test", "octdl"]:
            probs = [P[n][(m, s)] for m in models]
            ens = np.mean(probs, 0).argmax(1)
            m2 = apply_m2(probs, tau, k_cnv, k_dme)[0]
            for name, pr in [("ensemble", ens), ("m2", m2)]:
                r = endpoint_row(pr, Y[n], k_dme, k_cnv, k_norm, k)
                r.update({"seed": s, "dataset": n, "method": name})
                r1.append(r)
            if n == "octdl":
                c = compare(m2, ens, Y[n], G[n], k_dme, st)
                c.update({"seed": s, "dataset": n, "method": "m2", "reference": "ensemble_same_seed"})
                r1.append(c)
    r1 = pd.DataFrame(r1)
    r1.to_csv(out / "r1_per_seed.csv", index=False)
    cols = ["macro_f1", "dme_sensitivity", "cnv_called_dme", "normal_called_dme"]
    r1s = r1[r1["reference"].isna()].groupby(["dataset", "method"])[cols].agg(["mean", "std"])
    r1s.columns = ["_".join(c) for c in r1s.columns]
    r1s.reset_index().to_csv(out / "r1_per_seed_summary.csv", index=False)

    r2 = []
    vt = "kermany_val_tune"
    grid = np.round(np.arange(fc["m2_tau_grid_start"], fc["m2_tau_grid_stop"] + 1e-9, fc["m2_tau_grid_step"]), 4)
    for drop in [None] + models:
        keep_m = [i for i, m in enumerate(models) if m != drop]
        t_, _, _ = choose_tau([avg[vt][i] for i in keep_m], Y[vt], grid, fc["m2_max_extra_cnv_to_dme"], k_cnv, k_dme)
        for n in ["kermany_test", "octdl"]:
            probs = [avg[n][i] for i in keep_m]
            ens = np.mean(probs, 0).argmax(1)
            m2 = apply_m2(probs, t_, k_cnv, k_dme)[0] if t_ is not None else ens
            r = endpoint_row(m2, Y[n], k_dme, k_cnv, k_norm, k)
            r.update({"left_out": drop or "none", "tau": t_, "dataset": n})
            if n == "octdl":
                r.update(compare(m2, ens, Y[n], G[n], k_dme, st))
            r2.append(r)
    r2 = pd.DataFrame(r2)
    oc = r2["dataset"] == "octdl"
    r2 = pd.concat([add_holm(r2[oc].copy(), st["alpha"]), r2[~oc]])
    r2.to_csv(out / "r2_leave_one_model_out.csv", index=False)
    curve = []
    for t_ in grid:
        row = {"tau": float(t_)}
        for n in ["kermany_val_tune", "kermany_test", "octdl"]:
            m2 = apply_m2(avg[n], t_, k_cnv, k_dme)[0]
            e = endpoint_row(m2, Y[n], k_dme, k_cnv, k_norm, k)
            for kk, v in e.items():
                row[n + "_" + kk] = v
        curve.append(row)
    curve = pd.DataFrame(curve)
    curve.to_csv(out / "r2_tau_curve.csv", index=False)
    line_plot({"OCTDL DME sensitivity": curve["octdl_dme_sensitivity"].values,
               "Kermany test CNV called DME": curve["kermany_test_cnv_called_dme"].values,
               "Kermany test macro-F1": curve["kermany_test_macro_f1"].values},
              curve["tau"].values, out / "r2_tau_curve.png", "M2 across tau (fitted tau = %.2f)" % tau)

    n = "octdl"
    preds = {"ensemble": np.mean(avg[n], 0).argmax(1), "m2": apply_m2(avg[n], tau, k_cnv, k_dme)[0]}
    for m, p in zip(models, avg[n]):
        preds[m] = p.argmax(1)
    r3 = []
    pat = pd.DataFrame({"pid": G[n], "y": Y[n]})
    for rule in ["any_scan", "most_scans"]:
        for cls_name, cls in [("DME", k_dme), ("NORMAL", k_norm)]:
            sel = pat["y"] == cls
            for meth, p in preds.items():
                hit = pd.Series(p[sel] == k_dme).groupby(pat.loc[sel, "pid"].values)
                v = hit.any() if rule == "any_scan" else hit.mean() > 0.5
                r3.append({"rule": rule, "patients_of_class": cls_name, "method": meth, "n_patients": int(len(v)),
                           "share_called_dme": float(v.mean())})
    r3t = []
    for rule in ["any_scan", "most_scans"]:
        sel = pat["y"] == k_dme
        pids = pat.loc[sel, "pid"].values

        def pv(p):
            h = pd.Series(p[sel] == k_dme).groupby(pids)
            return h.any() if rule == "any_scan" else h.mean() > 0.5
        a2 = pv(preds["m2"])
        for ref in ["ensemble", "resnet50", "convnext_tiny"]:
            b = pv(preds[ref]).loc[a2.index]
            g = np.asarray(a2.index)
            c = paired_event(a2.values, b.values, g, group_counts(g, st["bootstrap_resamples"], st["bootstrap_seed"]))
            r3t.append({"rule": rule, "reference": ref, "m2_minus_ref": c["diff"], "ci_low": c["ci_low"],
                        "ci_high": c["ci_high"], "m2_only": c["n_a_only"], "ref_only": c["n_b_only"], "p": c["p"]})
    pd.DataFrame(r3).to_csv(out / "r3_patient_level.csv", index=False)
    add_holm(pd.DataFrame(r3t), st["alpha"]).to_csv(out / "r3_patient_level_tests.csv", index=False)

    r4 = []
    r4t = []
    for d in rc["datasets"]:
        for kind, sev, value in [("none", 0, 0.0)] + conds:
            if kind == "none":
                probs_all = {(m, s): P[d][(m, s)] for m in models for s in seeds}
            else:
                probs_all = {(m, s): read_probs(cor_dir / m / ("seed" + str(s)) / f"{d}__{kind}_{sev}.csv", classes)[2]
                             for m in models for s in seeds}
            av = [np.mean([probs_all[(m, s)] for s in seeds], 0) for m in models]
            pr = {"ensemble": np.mean(av, 0).argmax(1), "m2": apply_m2(av, tau, k_cnv, k_dme)[0],
                  "resnet50": av[models.index("resnet50")].argmax(1),
                  "convnext_tiny": av[models.index("convnext_tiny")].argmax(1)}
            for meth, p in pr.items():
                r = endpoint_row(p, Y[d], k_dme, k_cnv, k_norm, k)
                r.update({"dataset": d, "corruption": kind, "severity": sev, "value": value, "method": meth})
                r4.append(r)
            if d == "octdl" and kind != "none":
                for ref in ["ensemble", "convnext_tiny"]:
                    c = compare(pr["m2"], pr[ref], Y[d], G[d], k_dme, st)
                    c.update({"corruption": kind, "severity": sev, "value": value, "reference": ref})
                    r4t.append(c)
    pd.DataFrame(r4).to_csv(out / "r4_corruptions.csv", index=False)
    r4t = pd.DataFrame(r4t)
    parts = [add_holm(g.copy(), st["alpha"]) for _, g in r4t.groupby("reference")]
    pd.concat(parts).to_csv(out / "r4_corruption_tests.csv", index=False)
    write_json(out / "robustness_meta.json", {"key_hash": key_hash})
    print(r1s.round(4).to_string())
    print(r2[["left_out", "tau", "dataset", "dme_sensitivity", "macro_f1"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
