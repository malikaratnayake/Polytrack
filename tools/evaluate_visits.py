#!/usr/bin/env python
"""Score predicted flower visits against event-level ground truth.

    python tools/evaluate_visits.py --truth truth.csv --pred pred.csv [--min-iou 0.3] [--json out.json]

Both files need the columns flower, start, end (in the same time unit).
``tools/export_run.py`` writes a suitable ``visits.csv`` for the
predictions. See polytrack/validation/visits.py for definitions.
"""
import argparse
import json

from polytrack.validation.visits import evaluate_visits, load_visits_csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--min-iou", type=float, default=0.3)
    ap.add_argument("--json")
    args = ap.parse_args()

    result = evaluate_visits(load_visits_csv(args.truth), load_visits_csv(args.pred), args.min_iou)
    for key, value in result.items():
        if key != "per_flower":
            print(f"{key:>20}: {value}")
    print("per flower (true / predicted / matched):")
    for fl, v in result["per_flower"].items():
        print(f"{fl:>20}: {v['true']} / {v['predicted']} / {v['matched']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
