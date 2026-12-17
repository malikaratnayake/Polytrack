#!/usr/bin/env python
"""Compare two runs of the same video, for example with two different configs.

    python tools/compare_runs.py <run dir A> <run dir B> [--names A B] [--distance 15]

Prints track counts, verified counts, DL calls per 1,000 frames and how
closely the two runs' paths agree. Agreement is not accuracy: it shows
where the runs differ, not which is right. Each run dir is a per-video
output folder (the one holding the track CSVs and
``*_verification_Info.csv``).
"""
import argparse

from polytrack.validation.compare import compare_runs, format_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--distance", type=float, default=15.0)
    args = ap.parse_args()
    print(format_report(compare_runs(args.run_a, args.run_b, args.distance), *args.names))


if __name__ == "__main__":
    main()
