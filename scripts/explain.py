import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import load_config
from octbench.xai import explain_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--kermany_cache", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--tag", default="benchmark")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for s in cfg["xai"]["seeds"]:
        for m in a.models or list(cfg["models"]):
            explain_run(cfg, m, s, Path(a.splits) / "split.csv", Path(a.splits) / "xai_subset.csv", a.kermany_cache,
                        a.results, a.tag)


if __name__ == "__main__":
    main()
