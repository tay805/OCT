from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import roc_auc_score

from octbench.common import file_sha256, obj_sha256, read_json, write_json


def ece_score(P, y, bins):
    conf = P.max(1)
    correct = (P.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def brier_per_image(P, y):
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1.0
    return ((P - Y) ** 2).sum(1)


def f1_from_confusion(cm, present):
    f1 = []
    for c in present:
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        d = 2 * tp + fp + fn
        f1.append(2 * tp / d if d > 0 else 0.0)
    return float(np.mean(f1))


def confusion(y, pred, k, w=None):
    return np.bincount(y * k + pred, weights=w, minlength=k * k).reshape(k, k)


def run_metrics(P, y, classes, bins):
    k = len(classes)
    pred = P.argmax(1)
    present = [c for c in range(k) if (y == c).any()]
    cm = confusion(y, pred, k)
    out = {"n_images": int(len(y)), "classes_present": [classes[c] for c in present],
           "macro_f1": f1_from_confusion(cm, present),
           "balanced_accuracy": float(np.mean([cm[c, c] / cm[c].sum() for c in present])),
           "accuracy": float((pred == y).mean()),
           "brier": float(brier_per_image(P, y).mean()), "ece": ece_score(P, y, bins)}
    aucs = []
    for c in range(k):
        name = classes[c]
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        out[f"sensitivity_{name}"] = float(tp / (tp + fn)) if tp + fn > 0 else None
        out[f"specificity_{name}"] = float(tn / (tn + fp)) if tn + fp > 0 else None
        d = 2 * tp + fp + fn
        out[f"f1_{name}"] = float(2 * tp / d) if c in present and d > 0 else (0.0 if c in present else None)
        pos = y == c
        if pos.any() and (~pos).any():
            a = float(roc_auc_score(pos.astype(int), P[:, c]))
            out[f"auroc_{name}"] = a
            aucs.append(a)
        else:
            out[f"auroc_{name}"] = None
    out["macro_auroc"] = float(np.mean(aucs)) if aucs else None
    out["predicted_into_absent_classes"] = int(sum(cm[:, c].sum() for c in range(k) if c not in present))
    return out


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def weighted_median(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2.0)])


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().values
    wp = r[d > 0].sum()
    wn = r[d < 0].sum()
    return float((wp - wn) / (wp + wn))


def safe_wilcoxon(d):
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)


def pairwise(probs, y, groups, classes, n_boot, seed):
    k = len(classes)
    present = [c for c in range(k) if (y == c).any()]
    gcodes, ginv = np.unique(groups, return_inverse=True)
    ng = len(gcodes)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(ng, np.full(ng, 1.0 / ng), size=n_boot)
    rows = []
    names = list(probs)
    brier = {m: brier_per_image(probs[m], y) for m in names}
    pred = {m: probs[m].argmax(1) for m in names}
    for a, b in combinations(names, 2):
        d = brier[a] - brier[b]
        dg = pd.Series(d).groupby(ginv).mean().values
        ca = pred[a] == y
        cb = pred[b] == y
        n10 = int((ca & ~cb).sum())
        n01 = int((~ca & cb).sum())
        f1_d = np.empty(n_boot)
        acc_d = np.empty(n_boot)
        mean_d = np.empty(n_boot)
        med_d = np.empty(n_boot)
        for i in range(n_boot):
            w = counts[i][ginv].astype(float)
            f1_d[i] = f1_from_confusion(confusion(y, pred[a], k, w), present) - \
                f1_from_confusion(confusion(y, pred[b], k, w), present)
            acc_d[i] = (w * (ca.astype(float) - cb.astype(float))).sum() / w.sum()
            mean_d[i] = (w * d).sum() / w.sum()
            med_d[i] = weighted_median(d, w) if w.sum() > 0 else 0.0
        f1_obs = f1_from_confusion(confusion(y, pred[a], k), present) - \
            f1_from_confusion(confusion(y, pred[b], k), present)
        p_boot = float(min(1.0, 2 * min((f1_d <= 0).mean(), (f1_d >= 0).mean())))
        rows.append({
            "model_a": a, "model_b": b, "n_images": int(len(y)), "n_groups": int(ng),
            "brier_mean_diff": float(d.mean()), "brier_median_diff": float(np.median(d)),
            "brier_mean_diff_ci_low": float(np.percentile(mean_d, 2.5)), "brier_mean_diff_ci_high": float(np.percentile(mean_d, 97.5)),
            "brier_median_diff_ci_low": float(np.percentile(med_d, 2.5)), "brier_median_diff_ci_high": float(np.percentile(med_d, 97.5)),
            "brier_wilcoxon_p": safe_wilcoxon(d), "brier_zero_differences": int((d == 0).sum()),
            "brier_rank_biserial": rank_biserial(d),
            "brier_group_wilcoxon_p": safe_wilcoxon(dg), "brier_group_rank_biserial": rank_biserial(dg),
            "n_a_correct_b_wrong": n10, "n_a_wrong_b_correct": n01,
            "mcnemar_exact_p": float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 > 0 else 1.0,
            "discordant_odds_ratio": float(n10 / n01) if n01 > 0 else None,
            "accuracy_diff": float(ca.mean() - cb.mean()),
            "accuracy_diff_ci_low": float(np.percentile(acc_d, 2.5)), "accuracy_diff_ci_high": float(np.percentile(acc_d, 97.5)),
            "macro_f1_diff": float(f1_obs),
            "macro_f1_diff_ci_low": float(np.percentile(f1_d, 2.5)), "macro_f1_diff_ci_high": float(np.percentile(f1_d, 97.5)),
            "macro_f1_bootstrap_p": p_boot,
        })
    df = pd.DataFrame(rows)
    fams = [("brier", "brier_wilcoxon_p", "brier_mean_diff_ci_low", "brier_mean_diff_ci_high"),
            ("brier_group", "brier_group_wilcoxon_p", "brier_mean_diff_ci_low", "brier_mean_diff_ci_high"),
            ("accuracy", "mcnemar_exact_p", "accuracy_diff_ci_low", "accuracy_diff_ci_high"),
            ("macro_f1", "macro_f1_bootstrap_p", "macro_f1_diff_ci_low", "macro_f1_diff_ci_high")]
    return df, fams


def verdicts(df, fams, alpha):
    for name, pcol, lo, hi in fams:
        df[name + "_p_holm"] = holm(df[pcol].values)
        excl = (df[lo] > 0) | (df[hi] < 0)
        df[name + "_significant"] = (df[name + "_p_holm"] < alpha) & excl
        diff = df["brier_mean_diff"] if name.startswith("brier") else df[pcol.replace("_bootstrap_p", "_diff").replace("mcnemar_exact_p", "accuracy_diff")]
        lower_better = name.startswith("brier")
        fav_a = (diff < 0) if lower_better else (diff > 0)
        df[name + "_verdict"] = np.where(~df[name + "_significant"], "not significant",
                                         np.where(fav_a, df["model_a"] + " better", df["model_b"] + " better"))
    return df
