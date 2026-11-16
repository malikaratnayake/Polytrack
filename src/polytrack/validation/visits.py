"""
visits.py
=========
Visit-level evaluation (report item 9, tuning-plan item 1): the numbers a
pollination study reports, computed against event-level ground truth.

A visit is (flower_id, start, end) in any consistent time unit (frames or
seconds). Predicted and true visits on the same flower are matched one to one
by temporal IoU (Hungarian), keeping pairs at or above `min_iou`.

Reported:
  precision / recall / f1   - over matched visits
  duration_bias             - mean(predicted - true duration) over matched pairs
  limits_of_agreement       - bias +/- 1.96 SD (Bland-Altman)
  per_flower                - true count, predicted count, error
  count_mae                 - mean absolute per-flower count error
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

Visit = tuple[str, float, float]


def load_visits_csv(path: str | Path, flower_col: str = "flower", start_col: str = "start",
                    end_col: str = "end") -> list[Visit]:
    with open(path, newline="") as f:
        return [(str(r[flower_col]).strip(), float(r[start_col]), float(r[end_col]))
                for r in csv.DictReader(f, skipinitialspace=True)]


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_visits(truth: list[Visit], predicted: list[Visit], min_iou: float = 0.3) -> dict:
    by_flower_t: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_flower_p: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for fl, s, e in truth:
        by_flower_t[fl].append((s, e))
    for fl, s, e in predicted:
        by_flower_p[fl].append((s, e))

    tp = 0
    diffs: list[float] = []
    per_flower = {}
    for fl in sorted(set(by_flower_t) | set(by_flower_p)):
        t, p = by_flower_t.get(fl, []), by_flower_p.get(fl, [])
        matched = 0
        if t and p:
            iou = np.array([[temporal_iou(a, b) for b in p] for a in t])
            rows, cols = linear_sum_assignment(-iou)
            for i, j in zip(rows, cols):
                if iou[i, j] >= min_iou:
                    matched += 1
                    diffs.append((p[j][1] - p[j][0]) - (t[i][1] - t[i][0]))
        tp += matched
        per_flower[fl] = {"true": len(t), "predicted": len(p), "error": len(p) - len(t), "matched": matched}

    n_t, n_p = len(truth), len(predicted)
    precision = tp / n_p if n_p else None
    recall = tp / n_t if n_t else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if n_t and n_p else None)
    bias = float(np.mean(diffs)) if diffs else None
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None
    return {
        "true_visits": n_t, "predicted_visits": n_p, "matched": tp,
        "precision": precision, "recall": recall, "f1": f1,
        "duration_bias": bias,
        "limits_of_agreement": (bias - 1.96 * sd, bias + 1.96 * sd) if bias is not None and sd is not None else None,
        "per_flower": per_flower,
        "count_mae": float(np.mean([abs(v["error"]) for v in per_flower.values()])) if per_flower else None,
        "min_iou": min_iou,
    }
