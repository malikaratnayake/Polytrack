#!/usr/bin/env python
"""Flower count and size per video, in time order.

    python tools/flower_phenology.py --runs <folder holding many video output folders> --out phenology.csv

Needs runs made with ``flower_tracking.track`` enabled. See
polytrack/phenology.py.
"""
import argparse
from pathlib import Path

from polytrack.phenology import build_phenology, write_csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="phenology.csv")
    args = ap.parse_args()
    rows = build_phenology(Path(args.runs))
    write_csv(rows, Path(args.out))
    print(f"{len(rows)} videos -> {args.out}")


if __name__ == "__main__":
    main()
