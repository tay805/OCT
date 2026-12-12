import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from octbench.common import load_config

METHODS = [("ensemble", "Ensemble", "#257de0", "o", "-"),
           ("convnext_tiny", "ConvNeXt-T", "#f47230", "s", "--"),
           ("m2", "Proposed rule", "#00b894", "^", "-."),
           ("m2_gated", "Rule with sharpness check", "#f2a600", "D", ":")]
KINDS = [("noise_sd", "Gaussian noise (SD)"), ("blur_sigma_px", "Gaussian blur ($\\sigma$, px)"),
         ("contrast_factor", "Contrast (factor)"), ("width_scale", "Width resampling (scale)")]
ROWS = [("octdl", "DME_called_DME", "OCTDL DME\nsensitivity"),
        ("kermany_test", "CNV_called_DME", "Kermany CNV\ncalled DME")]
INK = "#333333"
GRID = "#dddddd"


def style():
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                         "ps.fonttype": 42})


def box(ax, x, y, w, h, text, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                linewidth=0.7, edgecolor=INK, facecolor=fill))
    ax.text(x, y, text, ha="center", va="center", color=INK, fontsize=6.5)


def arrow(ax, x0, y0, x1, y1, label=None, label_xy=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7,
                                                                   shrinkA=0, shrinkB=0))
    if label:
        ax.text(*label_xy, label, ha="center", va="center", color=INK, fontsize=6.5)


def figure_method(cfg, fit, gate, out):
    names = [cfg["figures"]["names"][m] for m in cfg["models"]]
    fig, ax = plt.subplots(figsize=(3.45, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    x, w = 0.46, 0.86
    box(ax, x, 0.94, w, 0.07, "OCT B-scan")
    box(ax, x, 0.80, w, 0.14, "Five classifiers, mean softmax over three seeds\n" + ", ".join(names[:3]) + ",\n"
        + ", ".join(names[3:]))
    box(ax, x, 0.665, w, 0.07, "Ensemble: mean softmax, arg max")
    box(ax, x, 0.50, w, 0.17, "Ensemble predicts CNV,\nat least one model predicts DME,\nmax single-model p(DME) $\\geq$ "
        + "$\\tau$ = " + format(fit["m2_tau"], "g") + "\n($\\tau$ chosen on Kermany val_tune)", "#f4f4f4")
    box(ax, x, 0.29, w, 0.13, "Sharpness (variance of Laplacian) $\\geq$ " + format(gate["threshold"], ".4g")
        + "\n(" + format(gate["percentile"], "g") + "st percentile of Kermany val_tune)", "#f4f4f4")
    box(ax, 0.24, 0.07, 0.42, 0.08, "Output DME")
    box(ax, 0.70, 0.07, 0.44, 0.08, "Output ensemble class")
    arrow(ax, x, 0.905, x, 0.87)
    arrow(ax, x, 0.73, x, 0.70)
    arrow(ax, x, 0.63, x, 0.585)
    arrow(ax, 0.24, 0.415, 0.24, 0.355, "yes", (0.29, 0.385))
    arrow(ax, 0.24, 0.225, 0.24, 0.11, "yes", (0.29, 0.168))
    arrow(ax, 0.70, 0.225, 0.70, 0.11, "no", (0.74, 0.168))
    ax.plot([0.89, 0.96, 0.96], [0.50, 0.50, 0.07], color=INK, lw=0.7)
    arrow(ax, 0.96, 0.07, 0.92, 0.07)
    ax.text(0.925, 0.525, "no", ha="center", va="center", color=INK, fontsize=6.5)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def figure_corruptions(cfg, gate_endpoints, out):
    corr = cfg["robustness"]["corruptions"]
    df = gate_endpoints.copy()
    clean = df[df["corruption"] == "none"]
    fig, axes = plt.subplots(4, 2, figsize=(3.45, 5.6), sharey="col")
    for r, (kind, xlabel) in enumerate(KINDS):
        values = corr[kind]
        for c, (dataset, col, ylabel) in enumerate(ROWS):
            ax = axes[r, c]
            for key, _, color, marker, ls in METHODS:
                base = clean[(clean["dataset"] == dataset) & (clean["method"] == key)][col]
                rows = df[(df["dataset"] == dataset) & (df["method"] == key) & (df["corruption"] == kind)]
                rows = rows.sort_values("severity")
                xs = ["clean"] + [format(values[int(v) - 1], "g") for v in rows["severity"]]
                ys = list(base.values[:1]) + list(rows[col].values)
                ax.plot(range(len(ys)), ys, color=color, marker=marker, linestyle=ls, linewidth=1.1, markersize=3.2,
                        markeredgecolor="white", markeredgewidth=0.4)
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels(xs)
            ax.grid(axis="y", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_xlabel(xlabel, labelpad=1)
            if r == 0:
                ax.set_title(ylabel.replace("\n", " "), fontsize=7.5)
    axes[0, 0].set_ylim(0.5, 1.0)
    axes[0, 1].set_ylim(0, 0.4)
    handles = [Line2D([0], [0], color=color, marker=marker, linestyle=ls, linewidth=1.1, markersize=3.2,
                      markeredgecolor="white", markeredgewidth=0.4, label=label)
               for _, label, color, marker, ls in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.035))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6, w_pad=0.8)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def figure_image(png, out, width, tiles, cols):
    img = Image.open(png).convert("RGB")
    a = np.asarray(img)
    th, tw = 224, 448
    picked = []
    for r in range(a.shape[0] // th):
        for c in range(a.shape[1] // tw):
            t = a[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            if t.std() > 1 and len(picked) < tiles:
                picked.append(t)
    rows = (len(picked) + cols - 1) // cols
    gap = 6
    grid = np.full((rows * th + (rows - 1) * gap, cols * tw + (cols - 1) * gap, 3), 255, np.uint8)
    for i, t in enumerate(picked):
        r, c = divmod(i, cols)
        grid[r * (th + gap):r * (th + gap) + th, c * (tw + gap):c * (tw + gap) + tw] = t
    h, w = grid.shape[:2]
    fig = plt.figure(figsize=(width, width * h / w))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(grid, interpolation="none")
    ax.axis("off")
    fig.savefig(out, dpi=max(300, int(w / width)))
    plt.close(fig)
    return len(picked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = Path(a.results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    fit = json.load(open(res / "fusion" / "benchmark" / "fit.json"))
    gate_dir = res / "robustness" / "benchmark" / "blur_gate"
    gate = json.load(open(gate_dir / "gate_fit.json"))
    figure_method(cfg, fit, gate, out / "fig1_method.pdf")
    figure_corruptions(cfg, pd.read_csv(gate_dir / "gate_endpoints.csv"), out / "fig2_corruptions.pdf")
    png = res / "robustness" / "benchmark" / "rescue" / "rescued_gradcam.png"
    if png.exists():
        n = figure_image(png, out / "fig3_rescued_gradcam.pdf", 3.45, cfg["figures"]["rescue_tiles"], 2)
        print("fig3 tiles", n)
    else:
        print("missing", png)
    print("figures written to", out)


if __name__ == "__main__":
    main()
