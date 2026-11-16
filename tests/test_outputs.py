from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from polytrack import outputs


def test_start_time_from_filenames_and_override():
    assert outputs.parse_start_time("GOPR_20260512_091530.mp4") == datetime(2026, 5, 12, 9, 15, 30)
    assert outputs.parse_start_time("cam1_2026-05-12_09-15-30.avi") == datetime(2026, 5, 12, 9, 15, 30)
    assert outputs.parse_start_time("clip.mp4") is None
    assert outputs.parse_start_time("clip.mp4", "2026-01-02T03:04:05") == datetime(2026, 1, 2, 3, 4, 5)


def test_absolute_time_uses_frame_offsets():
    df = pd.DataFrame({"nframe": [1, 31]})
    out = outputs.add_absolute_time(df, datetime(2026, 5, 12, 9, 0, 0), fps=30.0)
    assert out["time"].tolist() == ["2026-05-12T09:00:00.000", "2026-05-12T09:00:01.000"]


def test_units_speed_ignores_dropouts():
    df = pd.DataFrame({"nframe": [1, 2, 3, 13], "x": [0.0, 10.0, 20.0, 120.0], "y": 0.0})
    u = outputs.to_real_units(df, fps=10.0, mm_per_px=0.5, body_length_px=20.0)
    # 10 px per 0.1 s = 100 px/s = 50 mm/s = 5 BL/s; the 100 px over 1 s gap is the same speed
    assert u["speed_mm_s"].dropna().tolist() == pytest.approx([50.0, 50.0, 50.0])
    assert u["speed_bl_s"].dropna().tolist() == pytest.approx([5.0, 5.0, 5.0])
    assert u["x_mm"].iloc[1] == 5.0


def test_visits_bridge_short_gaps_and_split_on_flower_change():
    frames = list(range(1, 11)) + list(range(14, 20)) + list(range(20, 26))
    flower = ["F1"] * 10 + ["F1"] * 6 + ["F2"] * 6
    df = pd.DataFrame({"nframe": frames, "x": 1.0, "y": 1.0, "flower": flower})
    ev = outputs.visit_events(df, fps=10.0, max_gap_frames=5, min_frames=3, track_id="t")
    assert [(e["flower"], e["start"], e["end"]) for e in ev] == [("F1", 1, 19), ("F2", 20, 25)]
    assert ev[0]["duration_s"] == 1.9
    # a longer gap splits the stay
    assert len(outputs.visit_events(df, fps=10.0, max_gap_frames=2, min_frames=3)) == 3


def test_not_on_a_flower_is_not_a_visit():
    df = pd.DataFrame({"nframe": range(1, 8), "x": 1.0, "y": 1.0, "flower": ["None"] * 7})
    assert outputs.visit_events(df, fps=10.0) == []


def test_behaviour_segments_follow_speed_with_hysteresis():
    fps, bl = 10.0, 10.0
    speeds_bl = [0.0] * 20 + [1.0] * 20 + [6.0] * 20                  # BL/s
    x = np.cumsum([s * bl / fps for s in speeds_bl])
    df = pd.DataFrame({"nframe": range(1, 61), "x": x, "y": 0.0})
    seg = outputs.behaviour_segments(df, fps, bl)
    assert [s["state"] for s in seg] == ["stationary", "slow", "fast"]
    assert seg[0]["end"] <= 21 and seg[1]["start"] >= 19


def test_motchallenge_rows_use_boxes_when_recorded():
    df = pd.DataFrame({"nframe": [1, 2], "x": [50.0, 60.0], "y": [40.0, 40.0]})
    rows = outputs.to_motchallenge(df, 7, box=20)
    assert rows[0][:6] == [1, 7, 40.0, 30.0, 20.0, 20.0]
