"""
evaluate.py
===========
Turns human labels (from the Validation queue, or historically from
Polytrack_Annotator) into real precision/recall numbers for Polytrack's
track-level false-positive signals: the "verified" (DL-confirmation)
flag, dl_confirmed_ratio, and TRAIT's trait_score, if enabled. Also
surfaces the raw FGBG blob-area facts (evaluate_blob_area) that
feedback.propose_config_changes turns into a min_blob_area/max_blob_area
proposal.

Moved here from tools/evaluate_annotations.py, which becomes a thin
argparse/print wrapper around this module (see that file for the CLI).
stdlib-only, like discovery.py, so it stays importable from a machine
with no pandas/Qt install.
"""

from __future__ import annotations

import csv
from pathlib import Path

from polytrack.validation.stats import wilson_interval
from polytrack.validation.discovery import default_labels_path, discover_verification_rows, join_labels, load_annotations

DEFAULT_MIN_RECALL = 0.99
# 0.000, 0.005, ..., 1.000. The old 0.025 step could not resolve the
# verified_confidence_ratio_threshold values that fit real labels (~0.006-0.03).
DEFAULT_THRESHOLD_STEPS = 201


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
        # 95% Wilson intervals (report item 15): "precision 1.00" on twelve
        # tracks is not the same claim as on twelve hundred.
        "precision_ci": wilson_interval(tp, tp + fp),
        "recall_ci": wilson_interval(tp, tp + fn),
    }


def evaluate_verified_flag(joined_rows: list[dict]) -> dict:
    """
    Precision/recall of Polytrack's existing "verified" (DL-confirmed)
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


def _track_fgbg_areas(track_csv_path: str) -> list[float]:
    """insect_area of every FGBG-sourced detection in one track's own
    per-frame CSV (the file `row["file"]` points at - not the
    *_verification_Info.csv summary, which never carried per-detection
    area). Only "fgbg" rows matter: insect_tracking.min_blob_area/
    max_blob_area gate Polytrack's classical blob detector alone, never
    the DL detector, so a "dl" row's area is irrelevant to this
    particular tuning question."""
    areas: list[float] = []
    try:
        with open(track_csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items() if k is not None}
                if row.get("detection_method") != "fgbg":
                    continue
                try:
                    areas.append(float(row.get("insect_area")))
                except (TypeError, ValueError):
                    continue
    except OSError:
        pass
    return areas


def evaluate_blob_area(joined_rows: list[dict]) -> dict:
    """
    Raw FGBG blob-area facts for the currently labelled tracks, split by
    human label. Deliberately just facts, not a proposal - it doesn't
    know insect_tracking.min_blob_area/max_blob_area's current values
    (evaluate() takes no config; see EvaluateDialog's docstring for why),
    so feedback.propose_config_changes is what turns this into an actual
    min/max change against whatever config is currently open.
    """
    insect_areas: list[float] = []
    noise_areas: list[float] = []
    for row in joined_rows:
        areas = _track_fgbg_areas(row["file"])
        (insect_areas if row["human_positive"] else noise_areas).extend(areas)
    return {"insect_areas": sorted(insect_areas), "noise_areas": sorted(noise_areas)}


def evaluate(tracks_dir: Path, annotations_path: Path | None, min_recall: float) -> dict:
    tracks_dir = Path(tracks_dir)
    if annotations_path is None:
        annotations_path = default_labels_path(tracks_dir)
    else:
        annotations_path = Path(annotations_path)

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
        result["error"] = "No labelled tracks joined - label some tracks in Validation first."
        return result

    result["verified_flag"] = evaluate_verified_flag(joined)

    for score_key, out_key in (("trait_score", "trait_score_sweep"), ("dl_confirmed_ratio", "dl_confirmed_ratio_sweep")):
        sweep = threshold_sweep(joined, score_key)
        result[out_key] = sweep
        result[f"{out_key}_best_at_min_recall"] = best_threshold_for_min_recall(sweep, min_recall)

    result["blob_area"] = evaluate_blob_area(joined)

    return result
