"""
scene_compensation.py
=====================
Remove camera shake and exposure steps before motion detection (report
items 16 and 17).

Both are global effects: the whole frame moves or brightens at once. Left
alone they make every textured pixel look like movement, which the wind
rules then have to explain away. Compensating first removes the cause
instead of filtering the symptom.

  StabiliseGlobalMotion   phase-correlates each frame against a reference
                          and shifts it back. Handles translation only;
                          rotation and zoom are out of scope.
  IlluminationNormaliser  scales brightness so the frame median matches a
                          slowly tracked reference, and counts abrupt
                          steps as lighting events. Slow daylight drift is
                          left to the background model.

Both work on single-channel uint8 frames and are no-ops on a frame they
cannot judge (low correlation, implausible shift), so a bad estimate never
makes things worse than doing nothing.
"""

from __future__ import annotations

import cv2
import numpy as np


class StabiliseGlobalMotion:
    def __init__(self, max_shift_fraction: float = 0.05, min_response: float = 0.1,
                 estimate_side: int = 480, refresh_after_still_frames: int = 300) -> None:
        self.max_shift_fraction = max_shift_fraction
        self.min_response = min_response
        self.estimate_side = estimate_side
        self.refresh_after = refresh_after_still_frames
        self._reference: np.ndarray | None = None
        self._window: np.ndarray | None = None
        self._still = 0
        self.last_shift = (0.0, 0.0)
        self.frames_corrected = 0

    def _small(self, gray: np.ndarray) -> tuple[np.ndarray, float]:
        scale = min(1.0, self.estimate_side / max(gray.shape[:2]))
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return gray.astype(np.float32), scale

    def estimate(self, gray: np.ndarray) -> tuple[float, float, float]:
        """(dx, dy, response) of `gray` relative to the reference, in
        full-resolution pixels. The first frame becomes the reference."""
        small, scale = self._small(gray)
        if self._reference is None:
            self._reference = small
            self._window = cv2.createHanningWindow(small.shape[::-1], cv2.CV_32F)
            return 0.0, 0.0, 1.0
        # Copies: phaseCorrelate applies the window to its inputs in place, so
        # passing the stored reference would dim it a little more every frame.
        (dx, dy), response = cv2.phaseCorrelate(self._reference.copy(), small.copy(), self._window)
        # phaseCorrelate reports how far `small` moved relative to the
        # reference; undoing it means shifting by the negative.
        return -dx / scale, -dy / scale, float(response)

    def apply(self, gray: np.ndarray) -> np.ndarray:
        dx, dy, response = self.estimate(gray)
        h, w = gray.shape[:2]
        limit = self.max_shift_fraction * max(h, w)
        usable = response >= self.min_response and np.hypot(dx, dy) <= limit
        if usable and np.hypot(dx, dy) < 1.0:
            self._still += 1
            if self._still >= self.refresh_after:     # long calm spell: re-anchor
                self._reference, _ = self._small(gray)
                self._still = 0
        elif usable:
            self._still = 0
        if not usable or np.hypot(dx, dy) < 0.3:
            self.last_shift = (0.0, 0.0)
            return gray
        # Whole-pixel shift: a fractional one resamples the image and blurs
        # it by a different amount every frame, which the background model
        # reads as texture change. Half a pixel of residual error is the
        # cheaper trade.
        dx, dy = float(round(dx)), float(round(dy))
        if dx == 0.0 and dy == 0.0:
            self.last_shift = (0.0, 0.0)
            return gray
        self.last_shift = (dx, dy)
        self.frames_corrected += 1
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)


class IlluminationNormaliser:
    def __init__(self, alpha: float = 0.01, gain_limits: tuple[float, float] = (0.6, 1.6),
                 event_fraction: float = 0.08) -> None:
        self.alpha = alpha
        self.gain_limits = gain_limits
        self.event_fraction = event_fraction
        self._reference: float | None = None
        self._previous_median: float | None = None
        self.lighting_events = 0
        self.last_gain = 1.0

    def apply(self, gray: np.ndarray) -> np.ndarray:
        # A subsampled median is plenty to read global exposure.
        median = float(np.median(gray[::8, ::8]))
        if median < 1.0:
            return gray
        if self._reference is None:
            self._reference = median
        if self._previous_median is not None and abs(median - self._previous_median) / self._previous_median >= self.event_fraction:
            self.lighting_events += 1
        self._previous_median = median

        gain = float(np.clip(self._reference / median, *self.gain_limits))
        # Follow slow drift (clouds drifting, sun angle) so the reference
        # does not pin the picture to the first frame's exposure forever.
        self._reference += self.alpha * (median * gain - self._reference)
        self.last_gain = gain
        if abs(gain - 1.0) < 0.01:
            return gray
        return cv2.convertScaleAbs(gray, alpha=gain)
