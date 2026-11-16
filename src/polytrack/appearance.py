"""
appearance.py
=============
A cheap appearance signature per track, for the stitcher (feature N4).

The stitcher has long accepted an appearance cost but nothing supplied one.
This module does: while a track is followed, a small colour histogram of the
patch around it is taken every few frames and averaged; two track segments
whose averages are far apart (a dark bee and a pale fly, a green leaf blob
and a yellow bee) are less likely to be the same insect.

An HSV histogram is a deliberately modest start. It separates species,
sizes of colour pattern, and insect-from-leaf; it will not tell two
honeybees apart. A learned embedding can replace descriptor() without
changing anything else here.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

BINS = (8, 4, 4)           # hue, saturation, value
FILENAME = "appearance.npz"


def descriptor(frame: np.ndarray, x: float, y: float, half: int = 16) -> np.ndarray | None:
    """L1-normalised HSV histogram of the (2*half)-square patch at (x, y);
    None if the patch is too small (at the frame edge)."""
    h, w = frame.shape[:2]
    x0, x1 = int(max(0, x - half)), int(min(w, x + half))
    y0, y1 = int(max(0, y - half)), int(min(h, y + half))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    patch = frame[y0:y1, x0:x1]
    if patch.ndim == 2:
        patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(BINS), [0, 180, 0, 256, 0, 256]).ravel()
    total = hist.sum()
    return (hist / total).astype(np.float32) if total > 0 else None


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya distance between two normalised histograms, 0 (same)
    to 1 (disjoint)."""
    bc = float(np.sum(np.sqrt(a * b)))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


class AppearanceAccumulator:
    def __init__(self, every: int = 5) -> None:
        self.every = every
        self._sum: dict[int, np.ndarray] = {}
        self._n: dict[int, int] = {}

    def observe(self, nframe: int, frame: np.ndarray, track_id: int, x: float, y: float) -> None:
        if nframe % self.every:
            return
        d = descriptor(frame, x, y)
        if d is None:
            return
        self._sum[track_id] = self._sum.get(track_id, 0) + d
        self._n[track_id] = self._n.get(track_id, 0) + 1

    def mean(self, track_id: int) -> np.ndarray | None:
        n = self._n.get(track_id, 0)
        return (self._sum[track_id] / n).astype(np.float32) if n else None

    def forget(self, track_id: int) -> None:
        self._sum.pop(track_id, None)
        self._n.pop(track_id, None)


def save(path, by_name: dict[str, np.ndarray]) -> None:
    if by_name:
        np.savez_compressed(path, **by_name)


def load_appearance_fn(tracks_dir):
    """appearance_fn(a, b) for generate_candidate_links, or None if the run
    has no appearance.npz. Cost is the histogram distance between the
    earlier tracklet's and the later one's signatures; None when either has
    none (the stitcher then adds nothing for that pair)."""
    path = Path(tracks_dir) / FILENAME
    if not path.exists():
        return None
    with np.load(path) as data:
        vectors = {k: data[k] for k in data.files}

    def fn(a, b):
        va, vb = vectors.get(Path(a.key).stem), vectors.get(Path(b.key).stem)
        return None if va is None or vb is None else distance(va, vb)
    return fn
