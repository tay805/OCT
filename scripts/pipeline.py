import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from octbench.common import load_config, read_json
from octbench.cache import build_cache
from octbench.fetch import fetch_data

LOCAL = os.environ.get("OCT_LOCAL_DATA", "/content/data")
CACHE = os.environ.get("OCT_LOCAL_CACHE", "/content/cache")


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def images_needed(base):
    cfg = load_config(ROOT / "configs" / "benchmark.yaml")
    if not os.path.exists(base + "/splits/prepare_done.json"):
        return True
    for m in cfg["models"]:
        for s in cfg["seeds"]:
            run_dir = f"{base}/results/benchmark/{m}/seed{s}"
            meta = f"{base}/results/predictions/benchmark/{m}/seed{s}/meta.json"
            if not os.path.exists(run_dir + "/run.json") or not os.path.exists(meta):
                return True
            if len(read_json(meta).get("done", [])) < 5:
                return True
    for m in cfg["models"]:
        for s in cfg["xai"]["seeds"]:
            if not os.path.exists(f"{base}/results/xai/benchmark/{m}/seed{s}/measures.csv"):
                return True
    if not os.path.exists(f"{base}/results/compute/benchmark/compute_summary.csv"):
        return True
    n_cond = len(cfg["robustness"]["datasets"]) * sum(len(v) for v in cfg["robustness"]["corruptions"].values())
    for m in cfg["models"]:
        for s in cfg["seeds"]:
            meta = f"{base}/results/robustness/benchmark/corrupt/{m}/seed{s}/meta.json"
            if not os.path.exists(meta) or len(read_json(meta).get("done", [])) < n_cond:
                return True
    if not os.path.exists(f"{base}/results/robustness/benchmark/rescue/rescue_meta.json"):
        return True
    if not os.path.exists(f"{base}/results/robustness/benchmark/blur_gate/gate_meta.json"):
        return True
    return False


def stage_data(base):
    if not images_needed(base):
        print("all training and prediction outputs exist; images not needed")
        return
    fetch_data(base, LOCAL)


def stage_prepare(base):
    run([sys.executable, str(ROOT / "scripts" / "prepare_data.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--kermany_root", LOCAL + "/kermany", "--octdl_root", LOCAL + "/octdl", "--out", base + "/splits",
         "--workers", str(os.cpu_count())])
    print(open(base + "/splits/leakage_report.json").read())
    print(open(base + "/splits/counts.json").read())


def stage_inspect(base):
    run([sys.executable, str(ROOT / "scripts" / "inspect_neardup.py"), "--splits", base + "/splits",
         "--kermany_root", LOCAL + "/kermany"])


def stage_cache(base):
    if not images_needed(base):
        print("all training and prediction outputs exist; cache not needed")
        return
    cfg = load_config(ROOT / "configs" / "benchmark.yaml")
    build_cache(base + "/splits/split.csv", LOCAL + "/kermany", CACHE + "/kermany", cfg["train"]["cache_size"],
                os.cpu_count())


def stage_train(base):
    cfg = load_config(ROOT / "configs" / "benchmark.yaml")
    run(["nvidia-smi"])
    for seed in cfg["seeds"]:
        run([sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
             "--split", base + "/splits/split.csv", "--cache_dir", CACHE + "/kermany", "--out", base + "/results",
             "--seeds", str(seed), "--tag", "benchmark"])


def stage_predict(base):
    if not images_needed(base):
        print("all prediction outputs exist")
        return
    cfg = load_config(ROOT / "configs" / "benchmark.yaml")
    build_cache(base + "/splits/octdl_index.csv", LOCAL + "/octdl", CACHE + "/octdl", cfg["train"]["cache_size"],
                os.cpu_count())
    run([sys.executable, str(ROOT / "scripts" / "predict.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--split", base + "/splits/split.csv", "--kermany_cache", CACHE + "/kermany",
         "--octdl_index", base + "/splits/octdl_index.csv", "--octdl_cache", CACHE + "/octdl",
         "--results", base + "/results"])


def stage_metrics(base):
    run([sys.executable, str(ROOT / "scripts" / "metrics.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--splits", base + "/splits", "--results", base + "/results"])


def stage_analysis(base):
    run([sys.executable, str(ROOT / "scripts" / "gap_analysis.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--splits", base + "/splits", "--results", base + "/results"])


def stage_figures(base):
    run([sys.executable, str(ROOT / "scripts" / "figures.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--results", base + "/results", "--out", base + "/figures"])


def stage_release(base):
    run([sys.executable, str(ROOT / "scripts" / "release.py"), "--base", base])


def stage_fusion(base):
    run([sys.executable, str(ROOT / "scripts" / "fusion.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--splits", base + "/splits", "--results", base + "/results"])


def stage_robustness(base):
    cfg_path = str(ROOT / "configs" / "benchmark.yaml")
    if images_needed(base):
        cfg = load_config(ROOT / "configs" / "benchmark.yaml")
        build_cache(base + "/splits/octdl_index.csv", LOCAL + "/octdl", CACHE + "/octdl", cfg["train"]["cache_size"],
                    os.cpu_count())
        run([sys.executable, str(ROOT / "scripts" / "corrupt_predict.py"), "--config", cfg_path,
             "--split", base + "/splits/split.csv", "--kermany_cache", CACHE + "/kermany",
             "--octdl_index", base + "/splits/octdl_index.csv", "--octdl_cache", CACHE + "/octdl",
             "--results", base + "/results"])
        run([sys.executable, str(ROOT / "scripts" / "rescue_explain.py"), "--config", cfg_path,
             "--splits", base + "/splits", "--octdl_cache", CACHE + "/octdl", "--results", base + "/results"])
        run([sys.executable, str(ROOT / "scripts" / "blur_gate.py"), "--config", cfg_path,
             "--splits", base + "/splits", "--kermany_cache", CACHE + "/kermany", "--octdl_cache", CACHE + "/octdl",
             "--results", base + "/results"])
    run([sys.executable, str(ROOT / "scripts" / "robustness.py"), "--config", cfg_path,
         "--splits", base + "/splits", "--results", base + "/results"])


def stage_explain(base):
    if images_needed(base):
        run([sys.executable, str(ROOT / "scripts" / "explain.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
             "--splits", base + "/splits", "--kermany_cache", CACHE + "/kermany", "--results", base + "/results"])
    run([sys.executable, str(ROOT / "scripts" / "xai_stats.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--splits", base + "/splits", "--results", base + "/results"])


def stage_compute(base):
    run([sys.executable, str(ROOT / "scripts" / "compute.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--splits", base + "/splits", "--kermany_cache", CACHE + "/kermany", "--results", base + "/results"])


STAGES = {"data": stage_data, "prepare": stage_prepare, "inspect": stage_inspect, "cache": stage_cache,
          "train": stage_train, "predict": stage_predict, "metrics": stage_metrics, "explain": stage_explain,
          "compute": stage_compute, "analysis": stage_analysis, "fusion": stage_fusion, "robustness": stage_robustness,
          "figures": stage_figures, "release": stage_release}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    a = ap.parse_args()
    stages = load_config(ROOT / "configs" / "pipeline.yaml")["stages"]
    for s in stages:
        print("== stage", s, flush=True)
        STAGES[s](a.base)
    print("== all stages finished:", ", ".join(stages))


if __name__ == "__main__":
    main()
