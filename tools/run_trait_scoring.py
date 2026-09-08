#!/usr/bin/env python3
"""
run_trait_scoring.py
=====================
Runs the TRAIT classifier (src/polytrack/trait_classifier.py) over every track CSV
under a tracks directory - independent of whether the original Polytrack
run had insect_config.trait.enabled set - and writes the results to a new
CSV. Useful for scoring a dataset retroactively, without re-running
tracking.

Track files are discovered the same way tools/evaluate_annotations.py
does (via *_verification_Info.csv), so the "file" column here lines up
exactly with the "file" column in a Validation-style annotations CSV.

Usage
-----
    python tools/run_trait_scoring.py TRACKS_DIR [--out PATH] [--fps 30]
                                       [--annotations PATH]

--out defaults to <TRACKS_DIR>/<TRACKS_DIR.name>-trait_scores.csv
--annotations defaults to <TRACKS_DIR>/<TRACKS_DIR.name>-annotations.csv
  and, if present, is used to print a TRAIT-vs-human-label agreement
  summary after scoring.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polytrack.validation.discovery import (  # noqa: E402
    default_labels_path,
    discover_verification_rows,
    load_annotations,
    norm_path,
)

DEFAULT_MODEL_PATH = str(Path(__file__).resolve().parent.parent / "models" / "trait" / "xgboost_prauc.ubj")


def _to_float_or_none(value: str) -> float | None:
    if value is None:
        return None
    value = value.strip()
    if value == "" or value == "None":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_insect_track(track_csv_path: Path) -> list:
    """Rebuild the [nframe, x, y, ...] record list Recorder accumulated
    for this track, straight from the CSV it wrote - the same shape
    TraitClassifier.score_track expects (see trait_classifier.py)."""
    track = []
    with open(track_csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = {name.strip(): name for name in (reader.fieldnames or [])}
        for raw in reader:
            row = {k.strip(): v for k, v in raw.items() if k is not None}
            nframe = int(float(row["nframe"]))
            x = _to_float_or_none(row.get("x", ""))
            y = _to_float_or_none(row.get("y", ""))
            track.append([nframe, x, y])
    return track


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tracks_dir", type=str, help="Directory (tree of per-video output directories) to score")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Path to the bundled TRAIT xgboost model")
    parser.add_argument("--threshold", type=float, default=0.53, help="insect/not_insect decision threshold")
    parser.add_argument("--fps", type=float, default=30.0, help="Video framerate (confirmed 30 for this dataset's logs)")
    parser.add_argument("--out", type=str, default=None, help="Output CSV path")
    parser.add_argument("--annotations", type=str, default=None, help="Annotations CSV to compare against")
    args = parser.parse_args()

    tracks_dir = Path(args.tracks_dir)
    if not tracks_dir.exists():
        print(f"ERROR: tracks_dir does not exist: {tracks_dir}", file=sys.stderr)
        return 1

    out_path = Path(args.out) if args.out else tracks_dir / f"{tracks_dir.name}-trait_scores.csv"
    annotations_path = Path(args.annotations) if args.annotations else default_labels_path(tracks_dir)

    from polytrack.trait_classifier import TraitClassifier  # local import: needs xgboost, deferred until args validated

    classifier = TraitClassifier(args.model, threshold=args.threshold)

    rows = discover_verification_rows(tracks_dir)
    print(f"Found {len(rows)} tracks under {tracks_dir}")

    labels = load_annotations(annotations_path)
    print(f"Loaded {len(labels)} human labels from {annotations_path}")

    out_rows = []
    n_scored = 0
    n_too_short = 0
    n_missing = 0
    for i, row in enumerate(rows, 1):
        track_csv_path = Path(row["file"])
        try:
            insect_track = load_insect_track(track_csv_path)
        except OSError:
            n_missing += 1
            continue

        probability, label = classifier.score_track(insect_track, fps=args.fps)
        if probability is None:
            n_too_short += 1
        else:
            n_scored += 1

        human_label = labels.get(norm_path(str(track_csv_path)))
        out_rows.append({
            "file": row["file"],
            "station": row["station"],
            "filename": row["filename"],
            "verified": row["verified"],
            "track_length": row.get("track_length"),
            "detected_frames": row.get("detected_frames"),
            "trait_score": probability,
            "trait_label": label,
            "human_label": human_label,
        })

        if i % 500 == 0:
            print(f"  scored {i}/{len(rows)}...")

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "file", "station", "filename", "verified", "track_length", "detected_frames",
            "trait_score", "trait_label", "human_label",
        ])
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)

    print(f"\nScored {n_scored} tracks ({n_too_short} too short for TRAIT, {n_missing} missing track files)")
    print(f"Wrote {out_path}")

    labeled = [r for r in out_rows if r["human_label"] in ("insect", "not_insect") and r["trait_label"] is not None]
    if labeled:
        agree = sum(1 for r in labeled if r["trait_label"] == r["human_label"])
        disagree = len(labeled) - agree
        fp = sum(1 for r in labeled if r["trait_label"] == "insect" and r["human_label"] == "not_insect")
        fn = sum(1 for r in labeled if r["trait_label"] == "not_insect" and r["human_label"] == "insect")
        print(f"\nAgainst {len(labeled)} human-labelled tracks (threshold={args.threshold}):")
        print(f"  Agree:    {agree} ({agree / len(labeled):.1%})")
        print(f"  Disagree: {disagree} ({disagree / len(labeled):.1%})")
        print(f"    TRAIT said insect, human said not_insect (false positive): {fp}")
        print(f"    TRAIT said not_insect, human said insect (false negative): {fn}")
    else:
        print("\nNo overlap between scored tracks and human labels - nothing to compare.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
