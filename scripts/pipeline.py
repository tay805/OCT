import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from octbench.common import load_config
from octbench.fetch import fetch_data

LOCAL = os.environ.get("OCT_LOCAL_DATA", "/content/data")


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def stage_data(base):
    fetch_data(base, LOCAL)


def stage_prepare(base):
    run([sys.executable, str(ROOT / "scripts" / "prepare_data.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--kermany_root", LOCAL + "/kermany", "--octdl_root", LOCAL + "/octdl", "--out", base + "/splits",
         "--workers", str(os.cpu_count())])
    print(open(base + "/splits/leakage_report.json").read())
    print(open(base + "/splits/counts.json").read())


def stage_timing(base):
    run(["nvidia-smi"])
    run([sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(ROOT / "configs" / "benchmark.yaml"),
         "--split", base + "/splits/split.csv", "--data_root", LOCAL + "/kermany", "--out", base + "/results",
         "--models", "resnet50", "vit_small", "--seeds", "0", "--max_epochs", "1", "--tag", "timing"])
    for m in ["resnet50", "vit_small"]:
        print(open(f"{base}/results/timing/{m}/seed0/run.json").read())


STAGES = {"data": stage_data, "prepare": stage_prepare, "timing": stage_timing}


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
