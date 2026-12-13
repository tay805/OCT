import argparse
import importlib.metadata as md
import platform
import zipfile
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import file_sha256, write_json

PACKAGES = ["torch", "torchvision", "timm", "numpy", "scipy", "pandas", "scikit-learn", "scikit-image", "pillow",
            "imagehash", "pyyaml"]
SKIP_SUFFIXES = {".pt", ".npz", ".tmp", ".u8"}
BUNDLE_FILES = {"splits/split.csv", "splits/counts.json", "splits/leakage_report.json", "splits/octdl_index.csv",
                "splits/xai_subset.csv", "splits/neardup_summary.json", "splits/source_files.json",
                "results/environment.json", "results/results_manifest.csv"}
BUNDLE_PREFIXES = ("results/metrics/", "results/fusion/", "results/compute/", "results/analysis/",
                   "results/benchmark/", "results/xai/", "results/robustness/")


def in_bundle(path):
    if Path(path).suffix in SKIP_SUFFIXES or path.endswith(".pkl"):
        return False
    if path in BUNDLE_FILES:
        return True
    if not path.startswith(BUNDLE_PREFIXES):
        return False
    if path.startswith("results/xai/") and ("part_" in path or "maps_" in path):
        return False
    if path.startswith("results/robustness/") and ("/corrupt/" in path or path.endswith("sharpness.csv")):
        return False
    return True


def write_bundle(base):
    files = sorted(p for p in (str(f.relative_to(base)) for top in ["splits", "results"]
                               for f in (base / top).rglob("*") if f.is_file()) if in_bundle(p))
    out = base / "release" / "results_bundle.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(base / p, p)
    tmp.replace(out)
    print("bundle files:", len(files), "bytes:", out.stat().st_size, "->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    a = ap.parse_args()
    base = Path(a.base)
    env = {"python": platform.python_version(), "platform": platform.platform()}
    for p in PACKAGES:
        try:
            env[p] = md.version(p)
        except md.PackageNotFoundError:
            env[p] = None
    try:
        import torch
        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    write_json(base / "results" / "environment.json", env)
    rows = []
    for top in ["splits", "results"]:
        for f in sorted((base / top).rglob("*")):
            if not f.is_file() or f.suffix in SKIP_SUFFIXES or "archive" in f.parts or "hash_cache" in f.parts \
                    or "ssim_cache" in f.parts or f.name == "results_manifest.csv":
                continue
            rows.append({"path": str(f.relative_to(base)), "bytes": f.stat().st_size, "sha256": file_sha256(f)})
    pd.DataFrame(rows).to_csv(base / "results" / "results_manifest.csv", index=False)
    print("manifest files:", len(rows))
    write_bundle(base)
    print(env)


if __name__ == "__main__":
    main()
