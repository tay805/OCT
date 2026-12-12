import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from octbench.metrics import confusion, f1_from_confusion


def features(probs, floor):
    P = np.stack(probs, 0)
    logp = np.log(np.clip(P, floor, 1.0))
    mean = P.mean(0)
    ent = -(mean * np.log(np.clip(mean, floor, 1.0))).sum(1, keepdims=True)
    return np.concatenate([logp.transpose(1, 0, 2).reshape(P.shape[1], -1), P.std(0), ent], 1)


def _fit(X, y, c):
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    clf = LogisticRegression(C=c, max_iter=10000)
    clf.fit((X - mu) / sd, y)
    return clf, mu, sd


def _macro_f1(y, pred, k):
    present = [c for c in range(k) if (y == c).any()]
    return f1_from_confusion(confusion(y, pred, k), present)


def fit_m1(X, y, groups, c_grid, folds, seed, k):
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(cv.split(X, y, groups))
    scores = {}
    for c in c_grid:
        f1s = []
        for tr, te in splits:
            clf, mu, sd = _fit(X[tr], y[tr], c)
            f1s.append(_macro_f1(y[te], clf.predict((X[te] - mu) / sd), k))
        scores[c] = float(np.mean(f1s))
    best = max(c_grid, key=lambda c: (scores[c], -c))
    clf, mu, sd = _fit(X, y, best)
    return {"clf": clf, "mu": mu, "sd": sd, "c": best, "cv_macro_f1": scores}


def predict_m1(m, X):
    return m["clf"].predict_proba((X - m["mu"]) / m["sd"])


def apply_m2(probs, tau, k_cnv, k_dme):
    P = np.stack(probs, 0)
    ens = P.mean(0)
    pred = ens.argmax(1)
    votes = P.argmax(2) == k_dme
    pmax = P[:, :, k_dme].max(0)
    change = (pred == k_cnv) & votes.any(0) & (pmax >= tau)
    out = pred.copy()
    out[change] = k_dme
    return out, change


def choose_tau(probs, y, grid, max_extra, k_cnv, k_dme):
    ens = np.stack(probs, 0).mean(0).argmax(1)
    cnv = y == k_cnv
    base = float((ens[cnv] == k_dme).mean())
    rows = []
    chosen = None
    for t in grid:
        pred, change = apply_m2(probs, t, k_cnv, k_dme)
        rate = float((pred[cnv] == k_dme).mean())
        rows.append({"tau": float(t), "cnv_called_dme": rate, "n_changed": int(change.sum()),
                     "n_changed_true_dme": int((change & (y == k_dme)).sum()),
                     "n_changed_true_cnv": int((change & cnv).sum())})
        if chosen is None and rate <= base + max_extra + 1e-12:
            chosen = float(t)
    return chosen, base, rows


def majority_vote(probs):
    P = np.stack(probs, 0)
    votes = P.argmax(2)
    k = P.shape[2]
    counts = np.stack([(votes == c).sum(0) for c in range(k)], 1)
    ens = P.mean(0)
    top = counts.max(1, keepdims=True)
    return np.where(counts == top, ens, -1.0).argmax(1)


def paired_event(ea, eb, groups, counts):
    ginv = np.unique(groups, return_inverse=True)[1]
    n10 = int((ea & ~eb).sum())
    n01 = int((~ea & eb).sum())
    d = ea.astype(float) - eb.astype(float)
    W = counts[:, ginv].astype(float)
    s = W.sum(1)
    ok = s > 0
    boot = (W[ok] * d).sum(1) / s[ok]
    return {"rate_a": float(ea.mean()), "rate_b": float(eb.mean()), "diff": float(d.mean()),
            "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
            "n_a_only": n10, "n_b_only": n01,
            "p": float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 > 0 else 1.0,
            "test": "exact McNemar", "n_images": int(len(ea)), "n_groups": int(len(np.unique(groups)))}


def paired_f1(pa, pb, y, groups, counts, k):
    present = [c for c in range(k) if (y == c).any()]
    ginv = np.unique(groups, return_inverse=True)[1]
    boot = np.empty(len(counts))
    for i, cnt in enumerate(counts):
        w = cnt[ginv].astype(float)
        boot[i] = f1_from_confusion(confusion(y, pa, k, w), present) - f1_from_confusion(confusion(y, pb, k, w), present)
    fa = f1_from_confusion(confusion(y, pa, k), present)
    fb = f1_from_confusion(confusion(y, pb, k), present)
    return {"rate_a": float(fa), "rate_b": float(fb), "diff": float(fa - fb),
            "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
            "n_a_only": None, "n_b_only": None,
            "p": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))),
            "test": "paired group bootstrap", "n_images": int(len(y)), "n_groups": int(len(np.unique(groups)))}


def group_counts(groups, n_boot, seed):
    ng = len(np.unique(groups))
    rng = np.random.default_rng(seed)
    return rng.multinomial(ng, np.full(ng, 1.0 / ng), size=n_boot)
