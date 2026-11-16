"""
scene_log.py
============
Per-video scene index and camera health (report features N15 and N16).

Every processed frame contributes one observation: how many motion blobs,
the activity scale, whether wind mode was on, the brightness correction,
the camera-shake correction, plus three cheap image-quality readings
(sharpness, brightness, change since the previous frame). Observations are
averaged into bins of `bin_frames` frames, so a day of video costs a few
thousand rows, not millions.

Two outputs:
  scene_index.csv   one row per bin - a measured wind/lighting/shake record
                    that can be joined to weather data or used to exclude
                    unusable stretches from an analysis.
  health_flags()    plain-language warnings about the camera itself: gone
                    blurry, too dark, blown out, or frozen.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

COLUMNS = ("frame_start", "frames", "blobs_mean", "activity_scale_max", "wind_fraction",
           "illumination_gain_mean", "shake_px_mean", "dl_fraction",
           "sharpness_mean", "brightness_mean", "frame_change_mean")


def image_quality(frame: np.ndarray, previous_small: np.ndarray | None, width: int = 160):
    """(sharpness, brightness, change, small_gray). Computed on a 160 px wide
    grey copy: about 0.1 ms, and plenty to read blur, exposure and freeze."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = width / gray.shape[1]
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    sharpness = float(cv2.Laplacian(small, cv2.CV_32F).var())
    brightness = float(small.mean())
    change = float(np.abs(small.astype(np.int16) - previous_small.astype(np.int16)).mean()) \
        if previous_small is not None and previous_small.shape == small.shape else 0.0
    return sharpness, brightness, change, small


class SceneLog:
    def __init__(self, bin_frames: int = 30) -> None:
        self.bin_frames = bin_frames
        self.rows: list[tuple] = []
        self._acc: list[tuple] = []
        self._start = 0
        self._previous_small: np.ndarray | None = None

    def observe(self, nframe: int, frame: np.ndarray, blobs: int, activity_scale: float,
                wind: bool, gain: float, shake_px: float, dl_ran: bool) -> None:
        sharp, bright, change, self._previous_small = image_quality(frame, self._previous_small)
        if not self._acc:
            self._start = nframe
        self._acc.append((blobs, activity_scale, float(wind), gain, shake_px, float(dl_ran), sharp, bright, change))
        if len(self._acc) >= self.bin_frames:
            self._flush()

    def _flush(self) -> None:
        if not self._acc:
            return
        a = np.array(self._acc, dtype=float)
        self.rows.append((self._start, len(a), a[:, 0].mean(), a[:, 1].max(), a[:, 2].mean(), a[:, 3].mean(),
                          a[:, 4].mean(), a[:, 5].mean(), a[:, 6].mean(), a[:, 7].mean(), a[:, 8].mean()))
        self._acc = []

    def write_csv(self, path) -> Path:
        self._flush()
        path = Path(path)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for row in self.rows:
                w.writerow([row[0], row[1]] + [round(v, 4) for v in row[2:]])
        return path


def health_flags(rows: list[tuple]) -> list[str]:
    """Warnings from the binned rows. Thresholds are deliberately blunt:
    they catch a camera that is plainly wrong, not a marginal one."""
    if not rows:
        return []
    r = np.array(rows, dtype=float)
    frames = r[:, 1]
    weight = frames / frames.sum()
    flags = []
    sharp = r[:, 8]
    head = sharp[: max(1, len(sharp) // 10)]
    if len(sharp) >= 10 and np.median(head) > 0 and np.median(sharp[-max(1, len(sharp) // 10):]) < 0.5 * np.median(head):
        flags.append("image sharpness fell by more than half during the video (focus drift, lens fogging or dirt)")
    bright = r[:, 9]
    if float((weight * (bright < 25)).sum()) > 0.3:
        flags.append("the picture was very dark (mean brightness under 25) for over 30% of the video")
    if float((weight * (bright > 235)).sum()) > 0.3:
        flags.append("the picture was blown out (mean brightness over 235) for over 30% of the video")
    if float((weight * (r[:, 10] < 0.02)).sum()) > 0.5:
        flags.append("the picture barely changed between frames for over half the video (frozen feed?)")
    return flags
