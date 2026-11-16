"""
mask_geometry.py
================
Body area, length, width and orientation from a segmentation mask
(feature N2, the measurement half).

A mask gives what a box cannot: true body area, true length (the scale item
10's body-length units want) and the axis angle. This module turns one
binary mask into those numbers. Producing the masks - a segmentation model,
bootstrapped by prompting a general segmenter such as SAM 2 with the
existing boxes and correcting a sample by hand - needs model weights and
labels this repository does not contain, so it is not done here; the
detector backends still return boxes only.
"""

from __future__ import annotations

import cv2
import numpy as np


def mask_geometry(mask: np.ndarray) -> dict | None:
    """area_px, length_px (major axis), width_px (minor axis), angle_deg
    (axis direction from the +x axis, 0-180, y pointing down) and centroid.
    Uses the largest connected blob; None for an empty or tiny mask."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    # Pixel count of the blob, not the contour polygon's area: the polygon
    # runs through boundary-pixel centres and undercounts a small body by
    # several percent.
    blob = np.zeros_like(m)
    cv2.drawContours(blob, [contour], -1, 1, -1)
    area = float(np.count_nonzero(blob))
    if area < 3 or len(contour) < 5:
        return None
    (cx, cy), (d1, d2), angle = cv2.fitEllipse(contour)
    major, minor = max(d1, d2), min(d1, d2)
    # fitEllipse's angle is that of the first axis (d1); convert to the major axis
    axis_angle = angle if d1 >= d2 else angle + 90.0
    return {
        "area_px": area,
        "length_px": float(major),
        "width_px": float(minor),
        "angle_deg": float(axis_angle % 180.0),
        "centroid": (float(cx), float(cy)),
    }
