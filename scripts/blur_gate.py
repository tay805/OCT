import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.cache import open_cache
from octbench.common import file_sha256, load_config, obj_sha256, read_json, write_json
from octbench.corrupt import conditions, corrupt
from octbench.fusion import apply_m2, group_counts, paired_event
from octbench.metrics import holm

LAP = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)


@torch.no_grad()
def sharpness(images, rows, bs, kind=None, value=None, seed=0, device="cpu"):
    out = []
    lap = LAP.to(device)
    for s in range(0, len(rows), bs):
        x = torch.from_numpy(np.array(images[rows[s:s + bs]])).to(device)[:, None].float().div_(255.0)
        if kind is not None:
            x = corrupt(x, kind, value, torch.Generator().manual_seed(int(seed) + s))
            x = (x * 255.0).round_().clamp_(0, 255).div_(255.0)
        out.append(F.conv2d(x, lap).flatten(1).var(1).cpu().numpy())
    return np.concatenate(out)


def gated(probs, sharp, thr, tau, k_cnv, k_dme):
    m2 = apply_m2(probs, tau, k_cnv, k_dme)[0]
    ens = np.mean(probs, 0).argmax(1)
    return np.where(sharp < thr, ens, m2), m2, ens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--kermany_cache", required=True)
    ap.add_argument("--octdl_cache", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rc = cfg["robustness"]
    bg = cfg["blur_gate"]
    st = cfg["stats"]
    classes = cfg["classes"]
    k_dme, k_cnv, k_norm = classes.index("DME"), classes.index("CNV"), classes.index("NORMAL")
    models = list(cfg["models"])
    seeds = cfg["seeds"]
    tau = rc["m2_tau"]
    bs = cfg["inference"]["batch_size"]
    res = Path(a.results)
    out = res / "robustness" / a.tag / "blur_gate"
    out.mkdir(parents=True, exist_ok=True)
    conds = conditions(rc)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = pd.read_csv(Path(a.splits) / "split.csv")
    octdl = pd.read_csv(Path(a.splits) / "octdl_index.csv")
    sets = {"kermany_val_tune": (a.kermany_cache, split.index[split["subset"] == "val_tune"].values),
            "kermany_test": (a.kermany_cache, split.index[split["subset"] == "test"].values),
            "octdl": (a.octdl_cache, octdl.index.values)}
    key = {"split": file_sha256(Path(a.splits) / "split.csv"), "octdl": file_sha256(Path(a.splits) / "octdl_index.csv"),
           "robustness": rc, "blur_gate": bg, "batch": bs}
    sharp_path = out / "sharpness.csv"
    meta_path = out / "sharpness_meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    if meta.get("key") != key:
        meta = {"key": key, "done": []}
        if sharp_path.exists():
            sharp_path.unlink()
    frames = [pd.read_csv(sharp_path)] if sharp_path.exists() else []
    jobs = [(n, "none", 0, None) for n in sets] + [(n, k, s, v) for n in rc["datasets"] for k, s, v in conds]
    for n, kind, sev, value in jobs:
        name = f"{n}__{kind}_{sev}"
        if name in meta["done"]:
            continue
        cache_dir, rows = sets[n]
        sh = sharpness(open_cache(cache_dir), rows, bs, None if kind == "none" else kind, value, rc["noise_seed"], device)
        frames.append(pd.DataFrame({"set": n, "corruption": kind, "severity": sev, "row": rows, "sharpness": sh}))
        pd.concat(frames).to_csv(str(sharp_path) + ".tmp", index=False)
        Path(str(sharp_path) + ".tmp").replace(sharp_path)
        meta["done"].append(name)
        write_json(meta_path, meta)
        print("sharpness", name, flush=True)
    sh = pd.concat(frames)
    vt = sh[(sh["set"] == "kermany_val_tune") & (sh["corruption"] == "none")]["sharpness"].values
    thr = float(np.percentile(vt, bg["threshold_percentile_val_tune"]))
    pred_dir = res / "predictions" / a.tag
    cor_dir = res / "robustness" / a.tag / "corrupt"
    gk = dict(zip(split["image_id"], split["group_id"]))
    go = dict(zip(octdl["image_id"], octdl["patient_id"]))
    rows_out = []
    tests = []
    summary_sharp = []
    for n in rc["datasets"]:
        for kind, sev, value in [("none", 0, 0.0)] + conds:
            probs = []
            for m in models:
                ps = []
                for s in seeds:
                    f = (pred_dir / m / ("seed" + str(s)) / (n + ".csv")) if kind == "none" else \
                        (cor_dir / m / ("seed" + str(s)) / f"{n}__{kind}_{sev}.csv")
                    d = pd.read_csv(f)
                    ps.append(d[["p_" + c for c in classes]].values)
                probs.append(np.mean(ps, 0))
            y = d["label_index"].values
            ids = d["image_id"].values
            groups = np.array([(go if n == "octdl" else gk)[i] for i in ids])
            s_ = sh[(sh["set"] == n) & (sh["corruption"] == kind) & (sh["severity"] == sev)]["sharpness"].values
            if len(s_) != len(y):
                raise RuntimeError("sharpness rows differ from predictions: " + n + " " + kind)
            summary_sharp.append({"dataset": n, "corruption": kind, "severity": sev, "median_sharpness": float(np.median(s_)),
                                  "share_gated": float((s_ < thr).mean())})
            pq, m2, ens = gated(probs, s_, thr, tau, k_cnv, k_dme)
            cx = probs[models.index("convnext_tiny")].argmax(1)
            preds = {"m2_gated": pq, "m2": m2, "ensemble": ens, "convnext_tiny": cx}
            for meth, p in preds.items():
                r = {"dataset": n, "corruption": kind, "severity": sev, "method": meth}
                for cname, c in [("DME", k_dme), ("CNV", k_cnv), ("NORMAL", k_norm)]:
                    if (y == c).any():
                        r[cname + "_called_DME"] = float((p[y == c] == k_dme).mean())
                rows_out.append(r)
            ep = [("octdl", "dme_sensitivity", k_dme)] if n == "octdl" else [("kermany_test", "cnv_called_dme", k_cnv)]
            for _, epn, c in ep:
                msk = y == c
                g = groups[msk]
                counts = group_counts(g, st["bootstrap_resamples"], st["bootstrap_seed"])
                for ref in ["ensemble", "m2", "convnext_tiny"]:
                    r = paired_event(pq[msk] == k_dme, preds[ref][msk] == k_dme, g, counts)
                    tests.append({"dataset": n, "endpoint": epn, "corruption": kind, "severity": sev, "reference": ref,
                                  "gated_minus_ref": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                  "gated_only": r["n_a_only"], "ref_only": r["n_b_only"], "p": r["p"]})
    tests = pd.DataFrame(tests)
    parts = []
    for _, g in tests.groupby(["dataset", "reference"]):
        g = g.copy()
        g["p_holm"] = holm(g["p"].values)
        sig = (g["p_holm"] < st["alpha"]) & ((g["ci_low"] > 0) | (g["ci_high"] < 0))
        g["verdict"] = np.where(~sig, "not separable", np.where(g["gated_minus_ref"] > 0, "gated higher", "gated lower"))
        parts.append(g)
    pd.concat(parts).to_csv(out / "gate_tests.csv", index=False)
    pd.DataFrame(rows_out).to_csv(out / "gate_endpoints.csv", index=False)
    pd.DataFrame(summary_sharp).to_csv(out / "gate_sharpness_summary.csv", index=False)
    write_json(out / "gate_fit.json", {"threshold": thr, "percentile": bg["threshold_percentile_val_tune"],
                                       "val_tune_n": int(len(vt)), "val_tune_median": float(np.median(vt))})
    write_json(out / "gate_meta.json", {"key": key})
    print(pd.DataFrame(summary_sharp).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
