#!/usr/bin/env python
"""
Score runs against labels made on another run of the same videos.

    python tools/transfer_labels.py --labelled <labelled run root> --runs <run root A> [<run root B> ...]
        [--names v6.0 v6.1] [--annotations labels.csv] [--distance 30] [--coverage 0.3]
        [--per-video] [--queue review.csv]

Each root is a folder of per-video output folders (track CSVs, an unverified/
subfolder, *_verification_Info.csv). The labelled run holds the annotations CSV
written by the Validation screen (default <root>/<root name>-annotations.csv).
Labels cannot be reused across runs by file name, so each labelled track is
matched to a run's tracks by trajectory: same frame, centres within --distance
px, covering at least --coverage of the labelled track's detected frames.

Prints, per run: labelled insects found (any track / verified), not_insects wrongly
verified, precision of the verified tracks on the labelled part, tracks per insect,
start delay, and how many verified tracks no label covers (hot-spot cells that recur
across videos listed separately). With two or more runs it also prints insects gained
and lost against the first. --queue writes the first run's unlabelled verified tracks
(hot spots first) as a review list.

Recall is of KNOWN insects: insects every run missed are invisible here. Use random
clips counted by hand to estimate those.
"""
import argparse
from pathlib import Path

from polytrack.validation import transfer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labelled", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--annotations")
    ap.add_argument("--distance", type=float, default=30.0)
    ap.add_argument("--coverage", type=float, default=0.3)
    ap.add_argument("--per-video", action="store_true")
    ap.add_argument("--queue", help="write the first run's unlabelled verified tracks to this CSV")
    args = ap.parse_args()
    if args.names and len(args.names) != len(args.runs):
        ap.error("--names needs one name per run")
    names = args.names or [Path(r).name for r in args.runs]
    if len(set(names)) != len(names):
        ap.error("run names must be distinct; pass --names")

    labels = transfer.load_labels(transfer.find_annotations(args.labelled, args.annotations))
    labelled = transfer.load_run(args.labelled)
    results = {}
    for name, root in zip(names, args.runs):
        results[name] = transfer.score_run(labelled, labels, transfer.load_run(root), args.distance, args.coverage)
    print(transfer.format_report(results, names, args.per_video))
    if args.queue:
        rows = transfer.review_queue(results[names[0]], names[0])
        transfer.write_queue(rows, args.queue)
        print(f"\nWrote {len(rows)} unlabelled verified tracks to {args.queue}")


if __name__ == "__main__":
    main()
