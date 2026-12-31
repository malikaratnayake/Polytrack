#!/usr/bin/env python
"""Train a track verifier on your labelled tracks and score every track.

    python tools/train_verifier.py --tracks <run dir> [--labels labels.csv] \
        [--min-precision 0.95] [--max-reject-rate 0.02] [--model verifier.json] [--score scores.csv]

Labels come from the Validation screen (default: the labels file in the
tracks folder). Reported performance is cross-validated: the model never
scores a track it was trained on. Each track is put in an accept, review or
reject band. Set ``insect_tracking.verifier_model`` to the saved
``--model`` file to use it during tracking. See
polytrack/validation/verifier.py.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from polytrack.validation import verifier
from polytrack.validation.discovery import default_labels_path, discover_verification_rows, join_labels, labels_for_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--labels")
    ap.add_argument("--min-precision", type=float, default=0.95)
    ap.add_argument("--max-reject-rate", type=float, default=0.02)
    ap.add_argument("--model", default="verifier.json")
    ap.add_argument("--score", help="write a per-track CSV of probability and band")
    ap.add_argument("--queue", type=int, default=0,
                    help="also write the N unlabelled tracks most worth labelling next to review_queue.csv")
    ap.add_argument("--queue-per-video", type=int, default=None, help="cap on queued tracks per video folder")
    args = ap.parse_args()

    tracks_dir = Path(args.tracks)
    rows = discover_verification_rows(tracks_dir)
    labels = labels_for_rows(rows, Path(args.labels) if args.labels else default_labels_path(tracks_dir))
    joined = join_labels(rows, labels)
    print(f"{len(rows)} tracks, {len(joined)} labelled "
          f"({sum(r['human_positive'] for r in joined)} insect)")

    oof = verifier.cross_validated_probabilities(joined)
    y = [r["human_positive"] for r in joined]
    bands = verifier.choose_bands(y, oof, args.min_precision, args.max_reject_rate)
    print("bands:", bands)
    for name, info in verifier.summarise_bands(y, oof, bands).items():
        print(f"  {name}: {info}")

    model = verifier.fit(joined)
    verifier.save(model, bands, args.model)
    print(f"saved {args.model}")

    if args.queue:
        labelled = {r["file"] for r in joined}
        queue = verifier.review_queue(model, [r for r in rows if r["file"] not in labelled],
                                      args.queue, args.queue_per_video)
        with open("review_queue.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "probability"])
            for r in queue:
                w.writerow([r["file"], f"{r['probability']:.4f}"])
        print(f"wrote review_queue.csv ({len(queue)} tracks)")

    if args.score:
        probs = verifier.predict(model, rows)
        with open(args.score, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "probability", "band"])
            for r, p in zip(rows, probs):
                w.writerow([r["file"], f"{p:.4f}", verifier.band(float(p), bands)])


if __name__ == "__main__":
    main()
