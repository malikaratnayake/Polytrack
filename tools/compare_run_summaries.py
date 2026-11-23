#!/usr/bin/env python
"""
Compare whole runs by their run_summary.json files.

    python tools/compare_run_summaries.py <run root A> <run root B> [...] [--names v6.0 v6.1]

Each run root is a folder of per-video output folders (the folder holding
OptiPoll-..._2026.../run_summary.json). Prints summed counters (wind mode
frames, detector calls, how new tracks were born, suppressed or lost to the
busy-scene bar), derived rates, and which tracking settings differ between
the runs, plus a provenance section (code versions, git commits and settings seen, and a
warning when a run mixes code or settings or ran on uncommitted code; point it at one run root
to check a batch). Needs no labels; it shows how behaviour changed, not whether it is
right. For accuracy use tools/evaluate_annotations.py against labelled tracks.
"""
import argparse

from polytrack.validation.summary_compare import compare_roots


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--names", nargs="+")
    args = ap.parse_args()
    if args.names and len(args.names) != len(args.roots):
        ap.error("--names needs one name per run root")
    print(compare_roots(args.roots, args.names))


if __name__ == "__main__":
    main()
