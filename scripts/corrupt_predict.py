import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import load_config
from octbench.corrupt import corrupt_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--kermany_cache", required=True)
    ap.add_argument("--octdl_index", required=True)
    ap.add_argument("--octdl_cache", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    for s in cfg["seeds"]:
        for m in cfg["models"]:
            corrupt_run(cfg, m, s, a.split, a.kermany_cache, a.octdl_index, a.octdl_cache, a.results)


if __name__ == "__main__":
    main()
