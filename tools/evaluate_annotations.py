#!/usr/bin/env python3
"""
evaluate_annotations.py
========================
CLI wrapper around src/polytrack/validation/{discovery,evaluate,scoring}.py: turns
human labels produced by the Validation step (or, historically,
Polytrack_Annotator) into real precision/recall numbers for Polytrack's
track-level false-positive signals, and can print the confidence-ranked
review queue those same modules drive in the UI.

analyze_run.py's docstring notes that Polytrack has no labelled field data
to compute precision/recall against, so it can only report proxies (track
length, verification ratio, etc). This script closes that gap: it joins
the labels CSV (file, label columns, label in {"insect", "not_insect"})
against the *_verification_Info.csv files Polytrack already writes, and
reports how well each track-level signal Polytrack records - the
"verified" (DL-confirmation) flag, dl_confirmed_ratio, and TRAIT's
trait_score/trait_label if enabled - actually separates the two classes.

Usage
-----
    python tools/evaluate_annotations.py TRACKS_DIR
    python tools/evaluate_annotations.py TRACKS_DIR --annotations PATH
    python tools/evaluate_annotations.py TRACKS_DIR --min-recall 0.99
    python tools/evaluate_annotations.py TRACKS_DIR --rank 20

TRACKS_DIR is the directory (or tree of per-video output directories) you
pointed the Validation step's "Tracks" field at. --annotations defaults to
"<TRACKS_DIR>/<TRACKS_DIR.name>-annotations.csv", matching the Validation
screen's own default label file location. --rank prints the top N tracks
by combined_confidence (highest first) without requiring any labels - the
same ranking the Validation queue's default sort uses - so the formula
can be sanity-checked against real data before a single line of UI runs
it.

This script only reads files Polytrack and the Validation step have
already written; it never opens a video or calls into the tracking or
labelling pipeline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polytrack.validation.discovery import (  # noqa: E402  - re-exported for callers/tests written against this module
    discover_verification_rows,
    join_labels,
    load_annotations,
    norm_path as _norm_path,
)
from polytrack.validation.evaluate import (  # noqa: E402
    DEFAULT_MIN_RECALL,
    _confusion,
    best_threshold_for_min_recall,
    evaluate,
    evaluate_verified_flag,
    threshold_sweep,
)
from polytrack.validation.scoring import combined_confidence, rank_key  # noqa: E402


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _print_confusion(label: str, metrics: dict) -> None:
    print(f"    {label:<28} n={_fmt(metrics['n'])}  precision={_fmt(metrics['precision'])}  "
          f"recall={_fmt(metrics['recall'])}  f1={_fmt(metrics['f1'])}  "
          f"(tp={metrics['tp']} fp={metrics['fp']} tn={metrics['tn']} fn={metrics['fn']})")


def print_report(result: dict, min_recall: float) -> None:
    print(f"Annotation evaluation: {result['tracks_dir']}")
    print(f"  Annotations file:  {result['annotations_path']}")
    print(f"  Total tracks:      {result['total_tracks']}")
    print(f"  Labelled tracks:   {result['labeled_tracks']} "
          f"({_fmt(result['coverage'])} coverage) "
          f"[{result.get('labeled_insect', '-')} insect / {result.get('labeled_not_insect', '-')} not_insect]")
    if "error" in result:
        print(f"  {result['error']}")
        return
    print()
    print("  Predictor performance against human labels")
    _print_confusion("verified (DL-confirmed) flag", result["verified_flag"])

    for score_key, out_key, display in (
        ("trait_score", "trait_score_sweep", "trait_score >= threshold"),
        ("dl_confirmed_ratio", "dl_confirmed_ratio_sweep", "dl_confirmed_ratio >= threshold"),
    ):
        sweep = result.get(out_key)
        if not sweep:
            print(f"    {display:<28} unavailable (no tracks have this feature)")
            continue
        best = result.get(f"{out_key}_best_at_min_recall")
        if best is None:
            print(f"    {display:<28} no threshold reaches recall >= {min_recall:.2f} in this data")
        else:
            print(f"    {display:<28} best threshold={_fmt(best['threshold'])} at recall >= {min_recall:.2f}:")
            _print_confusion("  ->", best)


def print_ranked(tracks_dir: Path, top_n: int) -> None:
    rows = discover_verification_rows(tracks_dir)
    if not rows:
        print(f"No *_verification_Info.csv rows found under {tracks_dir}")
        return
    ranked = sorted(rows, key=rank_key)
    print(f"Top {min(top_n, len(ranked))} of {len(ranked)} tracks by combined_confidence (highest first):")
    for row in ranked[:top_n]:
        print(
            f"    {combined_confidence(row):.3f}  "
            f"trait={_fmt(row.get('trait_score'))}  "
            f"dl_mean={_fmt(row.get('confidence_mean'))}  "
            f"dl_ratio={_fmt(row.get('dl_confirmed_ratio'))}  "
            f"{row['filename']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tracks_dir", type=str, help="Directory passed to the Validation step as 'Tracks'")
    parser.add_argument("--annotations", type=str, default=None,
                         help="Path to the annotations CSV (default: <tracks_dir>/<tracks_dir name>-annotations.csv)")
    parser.add_argument("--min-recall", type=float, default=DEFAULT_MIN_RECALL,
                         help=f"Minimum recall to hold when picking a threshold (default: {DEFAULT_MIN_RECALL})")
    parser.add_argument("--rank", type=int, default=None, metavar="N",
                         help="Print the top N tracks by combined_confidence instead of evaluating against labels")
    args = parser.parse_args()

    tracks_dir = Path(args.tracks_dir)
    if not tracks_dir.exists():
        print(f"ERROR: tracks_dir does not exist: {tracks_dir}", file=sys.stderr)
        return 1

    if args.rank is not None:
        print_ranked(tracks_dir, args.rank)
        return 0

    annotations_path = Path(args.annotations) if args.annotations else None
    result = evaluate(tracks_dir, annotations_path, args.min_recall)
    print_report(result, args.min_recall)
    return 0


if __name__ == "__main__":
    sys.exit(main())
