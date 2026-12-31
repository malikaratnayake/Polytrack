"""Analysis-ready tables derived from finished track CSVs.

Pure functions over a track DataFrame with Polytrack's columns (nframe, x,
y, flower, ...), so they apply equally to a raw or a stitched run:

  parse_start_time        absolute video start from a file name or override
  to_real_units           pixels to mm and mm/s, or body lengths and BL/s
  visit_events            continuous stays on one flower as a visit table
  behaviour_segments      stationary / slow / fast stretches with hysteresis
  to_motchallenge         frame,id,x,y rows for standard MOT tooling

``tools/export_run.py`` is the command-line front end.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

_TIME_PATTERNS = (
    (re.compile(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})[T_ -]+(\d{2})[-_:]?(\d{2})[-_:]?(\d{2})"), 6),
)


def parse_start_time(name: str, override: str | None = None) -> datetime | None:
    """Start time from `override` (ISO) or a stamp in `name` such as
    GOPR_20260512_091530.mp4 or 2026-05-12_09-15-30.avi; None if neither."""
    if override:
        return datetime.fromisoformat(override)
    for pattern, _ in _TIME_PATTERNS:
        m = pattern.search(name)
        if m:
            try:
                return datetime(*[int(g) for g in m.groups()])
            except ValueError:
                continue
    return None


def add_absolute_time(df: pd.DataFrame, start: datetime, fps: float, first_frame_index: int = 1) -> pd.DataFrame:
    out = df.copy()
    out["time"] = [(start + timedelta(seconds=(n - first_frame_index) / fps)).isoformat(timespec="milliseconds")
                   for n in out["nframe"]]
    return out


def to_real_units(df: pd.DataFrame, fps: float, mm_per_px: float | None = None,
                  body_length_px: float | None = None) -> pd.DataFrame:
    """Adds x_mm, y_mm, speed_mm_s (needs mm_per_px) and/or speed_bl_s
    (needs body_length_px). Speed is distance between consecutive detected
    rows divided by their real time gap, so dropouts do not inflate it."""
    out = df.dropna(subset=["x", "y"]).copy()
    dt = out["nframe"].diff() / fps
    step = np.hypot(out["x"].diff(), out["y"].diff())
    px_per_s = step / dt
    if mm_per_px:
        out["x_mm"], out["y_mm"] = out["x"] * mm_per_px, out["y"] * mm_per_px
        out["speed_mm_s"] = px_per_s * mm_per_px
    if body_length_px:
        out["speed_bl_s"] = px_per_s / body_length_px
    return out


def visit_events(df: pd.DataFrame, fps: float, max_gap_frames: int = 10, min_frames: int = 3,
                 track_id: str = "") -> list[dict]:
    """One row per stay on a flower. A stay is a run of rows with the same
    flower id; a gap of up to max_gap_frames (missing detections) does not
    end it, a different flower or a longer gap does."""
    if "flower" not in df.columns:
        return []
    d = df.dropna(subset=["x", "y"])
    # An id read next to empty cells becomes 1.0; write it as 1.
    flowers = d["flower"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).replace({"None": "", "nan": ""})
    events, current = [], None
    for frame, flower in zip(d["nframe"], flowers):
        if current and flower == current["flower"] and frame - current["end"] <= max_gap_frames + 1:
            current["end"] = int(frame)
            current["frames"] += 1
            continue
        if current and current["flower"]:
            events.append(current)
        current = {"track": track_id, "flower": flower, "start": int(frame), "end": int(frame), "frames": 1}
    if current and current["flower"]:
        events.append(current)
    kept = [e for e in events if e["frames"] >= min_frames]
    for e in kept:
        e["duration_s"] = round((e["end"] - e["start"] + 1) / fps, 3)
    return kept


def behaviour_segments(df: pd.DataFrame, fps: float, body_length_px: float,
                       still_bl_s: float = 0.3, fast_bl_s: float = 3.0, hysteresis: float = 0.25,
                       smooth: int = 5) -> list[dict]:
    """Stationary / slow / fast stretches from speed in body lengths per
    second. Thresholds apply with hysteresis (a state is left only when the
    speed crosses its threshold by `hysteresis` x the threshold) so a speed
    hovering at a boundary does not flicker. Speed is a centred median over
    `smooth` detected rows."""
    d = df.dropna(subset=["x", "y"]).reset_index(drop=True)
    if len(d) < 2:
        return []
    dt = d["nframe"].diff().fillna(1) / fps
    speed = (np.hypot(d["x"].diff().fillna(0), d["y"].diff().fillna(0)) / dt / body_length_px)
    speed = speed.rolling(smooth, center=True, min_periods=1).median().to_numpy()

    def classify(v, state):
        lo, hi = still_bl_s, fast_bl_s
        if state == "stationary":
            lo *= 1 + hysteresis
        elif state == "slow":
            lo *= 1 - hysteresis
            hi *= 1 + hysteresis
        elif state == "fast":
            hi *= 1 - hysteresis
        return "stationary" if v < lo else ("slow" if v < hi else "fast")

    state = classify(speed[0], None)
    segments, start = [], 0
    for i in range(1, len(d)):
        new = classify(speed[i], state)
        if new != state:
            segments.append({"state": state, "start": int(d["nframe"][start]), "end": int(d["nframe"][i - 1])})
            state, start = new, i
    segments.append({"state": state, "start": int(d["nframe"][start]), "end": int(d["nframe"][len(d) - 1])})
    return segments


def to_motchallenge(df: pd.DataFrame, track_numeric_id: int, box: float = 20.0) -> list[list[float]]:
    """frame,id,left,top,w,h,conf,-1,-1,-1 rows (MOTChallenge text format).
    Polytrack records points, so the box is a fixed square of side `box`
    px centred on the point unless a real box is recorded."""
    rows = []
    d = df.dropna(subset=["x", "y"])
    has_box = {"yolo_x", "yolo_y", "yolo_w", "yolo_h"}.issubset(d.columns)
    for r in d.itertuples(index=False):
        if has_box and not pd.isna(r.yolo_w):
            left, top, w, h = r.yolo_x, r.yolo_y, r.yolo_w, r.yolo_h
        else:
            left, top, w, h = r.x - box / 2, r.y - box / 2, box, box
        rows.append([int(r.nframe), track_numeric_id, left, top, w, h, 1, -1, -1, -1])
    return rows
