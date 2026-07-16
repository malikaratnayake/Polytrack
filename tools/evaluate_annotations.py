#!/usr/bin/env python3
"""
evaluate_annotations.py
========================
Turns human labels produced by Polytrack_Annotator into real precision/
recall numbers for Polytrack's track-level false-positive signals.

analyze_run.py's docstring notes that Polytrack has no labelled field data
to compute precision/recall against, so it can only report proxies (track
length, verification ratio, etc). This script closes that gap: it joins
Polytrack_Annotator's <tracks_dir>-annotations.csv (file, label columns,
label in {"insect", "not_insect"}) against the *_verification_Info.csv
files Polytrack already writes, and reports how well each track-level
signal Polytrack records - the "verified" (DL-confirmation) flag,
dl_confirmed_ratio, and TRAIT's trait_score/trait_label if enabled -
actually separates the two classes.

Track discovery deliberately mirrors Polytrack_Annotator's own
_discover_tracks_from_verification (same rglob, same filename-to-path
resolution) so a row here joins against the annotations file by the exact
same absolute path the annotator wrote labels under.

Usage
-----
    python tools/evaluate_annotations.py TRACKS_DIR
    python tools/evaluate_annotations.py TRACKS_DIR --annotations PATH
    python tools/evaluate_annotations.py TRACKS_DIR --min-recall 0.99

TRACKS_DIR is the directory (or tree of per-video output directories) you
pointed Polytrack_Annotator's "Tracks" field at. --annotations defaults to
"<TRACKS_DIR>/<TRACKS_DIR.name>-annotations.csv", matching the annotator's
own default label file location.

This script only reads files Polytrack and Polytrack_Annotator have
already written; it never opens a video or calls into the tracking or
labelling pipeline.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

DEFAULT_MIN_RECALL = 0.99
DEFAULT_THRESHOLD_STEPS = 41  # 0.00, 0.025, ..., 1.00


def _norm_path(p: str) -> str:
    """Matches Polytrack_Annotator's own _norm_path exactly, so a track's
    resolved CSV path here lines up with the path annotations were saved
    under, regardless of symlinks/relative components."""
    try:
        return str(Path(p).expanduser().resolve(strict=False))
    except Exception:
        return str(Path(p).expanduser().absolute())


def _to_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value) -> int | None:
    f = _to_float(value)
    return int(f) if f is not None else None


def discover_verification_rows(tracks_dir: Path) -> list[dict]:
    """
    Every row of every *_verification_Info.csv under tracks_dir, keyed by
    the same normalized absolute track-CSV path Polytrack_Annotator uses
    as its join key.
    """
    rows = []
    for info_path in sorted(tracks_dir.rglob("*_verification_Info.csv")):
        with open(info_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items()}
                filename = row.get("filename")
                if not filename:
                    continue
                candidate_path = Path(filename)
                if not candidate_path.is_absolute():
                    candidate_path = info_path.parent / filename
                trait_label = row.get("trait_label") or None
                rows.append(
                    {
                        "file": _norm_path(str(candidate_path)),
                        "info_path": str(info_path),
                        "filename": filename,
                        "verified": row.get("verification") == "True",
                        "confidence": _to_float(row.get("confidence")),
                        "track_length": _to_int(row.get("track_length")),
                        "detected_frames": _to_int(row.get("detected_frames")),
                        "distance": _to_float(row.get("distance")),
                        "displacement": _to_float(row.get("displacement")),
                        "dl_confirmed_ratio": _to_float(row.get("dl_confirmed_ratio")),
                        "trait_score": _to_float(row.get("trait_score")),
                        "trait_label": trait_label,
                    }
                )
    return rows


def load_annotations(path: Path) -> dict[str, str]:
    """file (normalized absolute path) -> label ("insect" / "not_insect")."""
    if not path.exists():
        return {}
    labels = {}
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_value = row.get("file")
            label_value = row.get("label")
            if not file_value or not label_value:
                continue
            labels[_norm_path(file_value)] = label_value.strip()
    return labels


def join_labels(verification_rows: list[dict], labels: dict[str, str]) -> list[dict]:
    """
    Attach human_label to every verification row that has one. Rows
    without a label (not yet annotated) are dropped - they carry no
    ground truth to evaluate against.
    """
    joined = []
    for row in verification_rows:
        label = labels.get(row["file"])
        if label not in ("insect", "not_insect"):
            continue
        enriched = dict(row)
        enriched["human_label"] = label
        enriched["human_positive"] = label == "insect"
        joined.append(enriched)
    return joined


def _confusion(predicted_positive: list[bool], actual_positive: list[bool]) -> dict:
    tp = sum(1 for p, a in zip(predicted_positive, actual_positive) if p and a)
    fp = sum(1 for p, a in zip(predicted_positive, actual_positive) if p and not a)
    tn = sum(1 for p, a in zip(predicted_positive, actual_positive) if not p and not a)
    fn = sum(1 for p, a in zip(predicted_positive, actual_positive) if not p and a)
    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall and (precision + recall) else None
    accuracy = (tp + tn) / n if n else None
    return {
        "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
    }


def evaluate_verified_flag(joined_rows: list[dict]) -> dict:
    """
    Precision/recall of Polytrack's existing "verification" (DL-confirmed)
    flag against human ground truth. This is the baseline every other
    signal here should be compared against - it's what a user sees in the
    output today with zero extra tooling.
    """
    predicted = [r["verified"] for r in joined_rows]
    actual = [r["human_positive"] for r in joined_rows]
    return _confusion(predicted, actual)


def threshold_sweep(joined_rows: list[dict], score_key: str, steps: int = DEFAULT_THRESHOLD_STEPS) -> list[dict]:
    """
    Precision/recall/F1 of "score_key >= threshold" as a predictor of
    human_positive, at `steps` evenly spaced thresholds in [0, 1]. Rows
    where score_key is None (feature unavailable, e.g. TRAIT disabled)
    are excluded from every threshold in the sweep.
    """
    scored_rows = [r for r in joined_rows if r.get(score_key) is not None]
    if not scored_rows:
        return []
    actual = [r["human_positive"] for r in scored_rows]
    sweep = []
    for i in range(steps):
        threshold = i / (steps - 1)
        predicted = [r[score_key] >= threshold for r in scored_rows]
        metrics = _confusion(predicted, actual)
        metrics["threshold"] = threshold
        sweep.append(metrics)
    return sweep


def best_threshold_for_min_recall(sweep: list[dict], min_recall: float) -> dict | None:
    """
    Among thresholds achieving recall >= min_recall, the one with the
    highest precision - i.e. the most false positives you can filter out
    without exceeding the caller's false-negative budget. None if no
    threshold in the sweep reaches min_recall at all (the feature doesn't
    separate the classes well enough in this dataset).
    """
    candidates = [m for m in sweep if m["recall"] is not None and m["recall"] >= min_recall]
    if not candidates:
        return None
    return max(candidates, key=lambda m: (m["precision"] if m["precision"] is not None else -1.0))


def evaluate(tracks_dir: Path, annotations_path: Path | None, min_recall: float) -> dict:
    if annotations_path is None:
        annotations_path = tracks_dir / f"{tracks_dir.name}-annotations.csv"

    verification_rows = discover_verification_rows(tracks_dir)
    labels = load_annotations(annotations_path)
    joined = join_labels(verification_rows, labels)

    result = {
        "tracks_dir": str(tracks_dir),
        "annotations_path": str(annotations_path),
        "total_tracks": len(verification_rows),
        "labeled_tracks": len(joined),
        "labeled_insect": sum(1 for r in joined if r["human_positive"]),
        "labeled_not_insect": sum(1 for r in joined if not r["human_positive"]),
        "coverage": (len(joined) / len(verification_rows)) if verification_rows else None,
    }

    if not joined:
        result["error"] = "No labelled tracks joined - label some tracks in Polytrack_Annotator first."
        return result

    result["verified_flag"] = evaluate_verified_flag(joined)

    for score_key, out_key in (("trait_score", "trait_score_sweep"), ("dl_confirmed_ratio", "dl_confirmed_ratio_sweep")):
        sweep = threshold_sweep(joined, score_key)
        result[out_key] = sweep
        result[f"{out_key}_best_at_min_recall"] = best_threshold_for_min_recall(sweep, min_recall)

    return result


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tracks_dir", type=str, help="Directory passed to Polytrack_Annotator as 'Tracks'")
    parser.add_argument("--annotations", type=str, default=None,
                         help="Path to the annotations CSV (default: <tracks_dir>/<tracks_dir name>-annotations.csv)")
    parser.add_argument("--min-recall", type=float, default=DEFAULT_MIN_RECALL,
                         help=f"Minimum recall to hold when picking a threshold (default: {DEFAULT_MIN_RECALL})")
    args = parser.parse_args()

    tracks_dir = Path(args.tracks_dir)
    if not tracks_dir.exists():
        print(f"ERROR: tracks_dir does not exist: {tracks_dir}", file=sys.stderr)
        return 1

    annotations_path = Path(args.annotations) if args.annotations else None
    result = evaluate(tracks_dir, annotations_path, args.min_recall)
    print_report(result, args.min_recall)
    return 0


if __name__ == "__main__":
    sys.exit(main())
