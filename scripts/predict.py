import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import load_config
from octbench.predict import predict_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--kermany_cache", required=True)
    ap.add_argument("--octdl_index", required=True)
    ap.add_argument("--octdl_cache", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for s in a.seeds if a.seeds is not None else cfg["seeds"]:
        for m in a.models or list(cfg["models"]):
            predict_run(cfg, m, s, a.split, a.kermany_cache, a.octdl_index, a.octdl_cache, a.results, a.tag)


if __name__ == "__main__":
    main()
