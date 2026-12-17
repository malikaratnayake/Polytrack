"""Three-channel motion-aware detector input.

A detector that sees one frame at a time struggles to tell a small dark
insect from a leaf spot. This input packs recent motion into the usual
three channels, so the same YOLO or RF-DETR architecture and pretrained
weights still load:

    channel 0: current grey frame
    channel 1: |current - previous|        (amplified)
    channel 2: |previous - the one before| (amplified)

A model trained on these images must be run with the same input
(``dl_detection.motion_input: true``); ``tools/export_motion_dataset.py``
builds the training images. Still insects produce no difference signal, so
keep landed insects in the training set. Camera shake makes the whole frame
appear to move; enable ``fgbg_detection.stabilise`` as well.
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
