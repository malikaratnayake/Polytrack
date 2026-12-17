#!/usr/bin/env python
"""Score a Polytrack run against frame-level ground truth.

    python tools/evaluate_tracking.py --gt gt.txt --tracks <video output dir> [--distance 15] [--json out.json]

``--gt`` is MOTChallenge text (frame,id,left,top,w,h,...) or frame,id,x,y
rows. Reports recall, precision, ID switches, fragmentations, MOTA, IDF1
and mostly-tracked; see polytrack/validation/mot.py for definitions.
"""
import argparse
import json

from polytrack.validation.mot import evaluate_tracking, load_mot_challenge, load_polytrack_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--tracks", required=True, help="Polytrack output directory for one video")
    ap.add_argument("--distance", type=float, default=15.0, help="match distance in pixels")
    ap.add_argument("--json", help="also write the result here")
    args = ap.parse_args()

    result = evaluate_tracking(load_mot_challenge(args.gt), load_polytrack_dir(args.tracks), args.distance)
    for key, value in result.items():
        print(f"{key:>16}: {value:.4f}" if isinstance(value, float) else f"{key:>16}: {value}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
