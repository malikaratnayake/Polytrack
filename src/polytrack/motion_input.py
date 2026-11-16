"""
motion_input.py
===============
A three-channel detector input that carries motion (feature N1).

A detector that sees one frame at a time cannot tell a small dark insect
from a leaf spot. Giving it the last two frame differences lets a model
learn what the FGBG stage and the wind rules try to hand-code. The input
stays three channels, so the same YOLO or RF-DETR architecture and its
pretrained weights load unchanged:

    channel 0: current grey frame
    channel 1: |current - previous|        (amplified, so faint movement shows)
    channel 2: |previous - the one before| (amplified)

A model trained on these frames must be fed the same construction at
inference (dl_detection.motion_input), or its output is meaningless. Still
insects produce no difference signal: keep landed insects in the training
set so the model does not learn to rely on motion alone. Camera shake makes
the whole frame "move"; enable fgbg_detection.stabilise first.
"""

from __future__ import annotations

import cv2
import numpy as np

GAIN = 4.0


def compose(current: np.ndarray, previous: np.ndarray | None, before_previous: np.ndarray | None) -> np.ndarray:
    """BGR-shaped uint8 image (H, W, 3) from three grey frames of equal
    size. Missing history (the first frames of a video) counts as no
    motion rather than an error."""
    cur = current
    prev = cur if previous is None else previous
    older = prev if before_previous is None else before_previous
    d1 = cv2.convertScaleAbs(cv2.absdiff(cur, prev), alpha=GAIN)
    d2 = cv2.convertScaleAbs(cv2.absdiff(prev, older), alpha=GAIN)
    return np.dstack([cur, d1, d2])


class MotionInputBuilder:
    """Keeps the last two grey frames and turns each new BGR frame into the
    motion input."""

    def __init__(self) -> None:
        self._prev: np.ndarray | None = None
        self._older: np.ndarray | None = None

    def build(self, frame_bgr: np.ndarray) -> np.ndarray:
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        image = compose(gray, self._prev, self._older)
        self._older, self._prev = self._prev, gray
        return image
