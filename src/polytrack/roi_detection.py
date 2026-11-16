"""
roi_detection.py
================
Native-resolution detection on crops (report item 11).

The DL detector resizes the whole frame to its input size (1024 px by
default), so on a 1080p or 4K frame a distant insect that is 12 px across in
the original is 5 px or less when the model sees it. Cropping a window at
native resolution around where an insect is likely - motion candidates and
the predicted position of tracks already being followed - keeps those pixels.

Pure geometry and merging; the model call itself stays in InsectTracker.
Boxes are rows [x1, y1, x2, y2, class, confidence].
"""

from __future__ import annotations

import numpy as np


def plan_crops(points, frame_shape: tuple, crop_size: int, max_crops: int) -> list[tuple[int, int, int, int]]:
    """Windows (x0, y0, x1, y1) of at most crop_size, centred on `points`
    (x, y pairs) and clamped inside the frame. A point already well inside
    an earlier window (further than a quarter of the crop from its edge)
    does not get its own; at most max_crops windows are returned, in the
    order the points were given."""
    frame_h, frame_w = frame_shape[:2]
    size_x, size_y = min(crop_size, frame_w), min(crop_size, frame_h)
    margin = crop_size / 4.0
    crops: list[tuple[int, int, int, int]] = []
    for x, y in points:
        if len(crops) >= max_crops:
            break
        if any(c[0] + margin <= x <= c[2] - margin and c[1] + margin <= y <= c[3] - margin for c in crops):
            continue
        x0 = int(min(max(0, round(x - size_x / 2)), frame_w - size_x))
        y0 = int(min(max(0, round(y - size_y / 2)), frame_h - size_y))
        crops.append((x0, y0, x0 + size_x, y0 + size_y))
    return crops


def offset_boxes(boxes: np.ndarray, x0: int, y0: int) -> np.ndarray:
    out = np.asarray(boxes, dtype=float).reshape(-1, 6).copy()
    out[:, [0, 2]] += x0
    out[:, [1, 3]] += y0
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_detections(boxes: np.ndarray, iou_threshold: float = 0.3) -> np.ndarray:
    """Greedy non-maximum suppression across full-frame and crop results:
    the same insect seen by the full-frame pass and by a crop is kept once,
    at the higher confidence. Different classes never suppress each other."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 6)
    if len(boxes) <= 1:
        return boxes
    order = np.argsort(-boxes[:, 5], kind="stable")
    kept: list[np.ndarray] = []
    for idx in order:
        candidate = boxes[idx]
        if all(k[4] != candidate[4] or _iou(k, candidate) < iou_threshold for k in kept):
            kept.append(candidate)
    return np.array(kept)
