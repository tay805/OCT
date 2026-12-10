import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import load_config
from octbench.train import run_training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--max_epochs", type=int, default=None)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for m in a.models or list(cfg["models"]):
        for s in a.seeds if a.seeds is not None else cfg["seeds"]:
            run_training(cfg, m, s, a.split, a.cache_dir, a.out, a.max_epochs, a.tag)


if __name__ == "__main__":
    main()
