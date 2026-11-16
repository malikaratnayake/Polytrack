"""
patch_flow.py
=============
Follow an insect through a missed detection by tracking the pixels inside
its last box (feature N5).

When both detectors miss for a frame or two, the insect is usually still
visible. Pyramidal Lucas-Kanade follows corner features inside the last
box into the next frame; the median shift of the points that survive a
forward-backward check moves the track. The result is a position estimate,
not a detection: callers must label such rows with their own
detection_method (e.g. "flow"), cap consecutive flow-only frames, and not
count them as verification evidence.

On a swaying flower the flow follows the flower. That is right for an
insect that stayed and wrong for one that left, which is why flow rows
must never verify a track.
"""

from __future__ import annotations

import cv2
import numpy as np


def flow_step(prev_gray: np.ndarray, gray: np.ndarray, centre: tuple[float, float], half_size: float,
              min_points: int = 4, max_fb_error: float = 1.0, max_shift: float | None = None):
    """Move `centre` from prev_gray to gray. Returns (new_centre, n_points)
    or None when too few features survive, or the median shift exceeds
    max_shift (an implausible jump is rejected rather than followed)."""
    h, w = prev_gray.shape[:2]
    x0, x1 = int(max(0, centre[0] - half_size)), int(min(w, centre[0] + half_size))
    y0, y1 = int(max(0, centre[1] - half_size)), int(min(h, centre[1] + half_size))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    mask = np.zeros_like(prev_gray)
    mask[y0:y1, x0:x1] = 255
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=30, qualityLevel=0.05, minDistance=2, mask=mask)
    if pts is None or len(pts) < min_points:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(15, 15), maxLevel=2)
    back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt, None, winSize=(15, 15), maxLevel=2)
    fb_error = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
    good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb_error <= max_fb_error)
    if good.sum() < min_points:
        return None
    shift = np.median((nxt - pts).reshape(-1, 2)[good], axis=0)
    if max_shift is not None and float(np.hypot(*shift)) > max_shift:
        return None
    return (float(centre[0] + shift[0]), float(centre[1] + shift[1])), int(good.sum())
