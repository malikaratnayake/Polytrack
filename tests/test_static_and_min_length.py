"""min_track_length counts detections, not weak-box fills; a track that never
leaves a few pixels is not verified."""
import csv
from pathlib import Path

import pytest

from test_new_track_persistence_gate import _make_recorder


def _track(r, rows, track_id=1):
    r.insect_tracks.append([track_id, 1, "bee", rows])
    r.track_index[track_id] = len(r.insect_tracks) - 1


def _info(r):
    files = sorted(Path(r.output_directory).glob("*_verification_Info.csv"))
    if not files:
        return []
    with open(files[0], newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _saved_csvs(r):
    return sorted(Path(r.output_directory).rglob("*_bee_*.csv"))


def _moving(n, method="dl", conf=0.9, start=1, x0=10):
    return [[start + i, x0 + 8 * i, 20, None, 100, method, conf if method in ("dl", "dl_low") else None]
            for i in range(n)]


# ---- minimum length counts real detections ---------------------------------------

def test_weak_box_fills_do_not_count_towards_the_minimum_length(tmp_path):
    r = _make_recorder(tmp_path)
    r.min_track_length = 10
    _track(r, _moving(6) + _moving(6, method="dl_low", conf=0.15, start=7, x0=60))
    r.save_track(0, _force=True)
    assert not _saved_csvs(r) and _info(r) == []
    assert r.track_stats["dropped_short_without_fills"] == 1


def test_a_track_with_enough_real_detections_keeps_its_fill_rows(tmp_path):
    r = _make_recorder(tmp_path)
    r.min_track_length = 10
    _track(r, _moving(10) + _moving(5, method="dl_low", conf=0.15, start=11, x0=90))
    r.save_track(0, _force=True)
    (csv_file,) = _saved_csvs(r)
    assert len(csv_file.read_text(encoding="utf-8").splitlines()) - 1 == 15        # the fills are still written
    assert r.track_stats["dropped_short_without_fills"] == 0


def test_a_short_track_without_fills_is_dropped_as_before_and_not_counted(tmp_path):
    r = _make_recorder(tmp_path)
    r.min_track_length = 10
    _track(r, _moving(9))
    r.save_track(0, _force=True)
    assert not _saved_csvs(r)
    assert r.track_stats["dropped_short_without_fills"] == 0


def test_flow_rows_still_count(tmp_path):
    """Only dl_low is excluded: flow rows were not measured and flow is off by default."""
    r = _make_recorder(tmp_path)
    r.min_track_length = 10
    _track(r, _moving(5, method="fgbg") + _moving(5, method="flow", start=6, x0=50))
    r.save_track(0, _force=True)
    assert len(_saved_csvs(r)) == 1


# ---- static tracks are not verified --------------------------------------------

def _static(n=12):
    """A spent flower: boxed on half its frames, never more than 2 px from (50, 50)."""
    return [[1 + i, 50 + (i % 3) - 1, 50 + (i % 2), None, 100,
             "dl" if i % 2 == 0 else "fgbg", 0.8 if i % 2 == 0 else None] for i in range(n)]


def test_a_static_track_is_saved_but_not_verified_when_the_spread_rule_is_on(tmp_path):
    r = _make_recorder(tmp_path)
    r.stationary_verified_min_spread = 5.0
    _track(r, _static())
    r.save_track(0, _force=True)
    (row,) = _info(r)
    assert float(row["dl_confirmed_ratio"]) == pytest.approx(0.5)      # the ratio rule alone would verify it
    assert row["verification"] == "False" and row["filename"].startswith("unverified/")
    assert 0 < float(row["spread"]) < 2.0
    assert r.track_stats["verified_blocked_static"] == 1


def test_the_spread_rule_is_off_by_default(tmp_path):
    r = _make_recorder(tmp_path)
    assert r.stationary_verified_min_spread == 0.0
    _track(r, _static())
    r.save_track(0, _force=True)
    (row,) = _info(r)
    assert row["verification"] == "True"
    assert row["spread"] != ""                                          # recorded anyway, for re-tuning later
    assert r.track_stats["verified_blocked_static"] == 0


def test_a_moving_track_stays_verified_with_the_rule_on(tmp_path):
    r = _make_recorder(tmp_path)
    r.stationary_verified_min_spread = 5.0
    _track(r, _moving(12))
    r.save_track(0, _force=True)
    (row,) = _info(r)
    assert row["verification"] == "True" and float(row["spread"]) > 20
    assert r.track_stats["verified_blocked_static"] == 0


def test_the_run_summary_snapshot_names_the_verification_settings(tmp_path):
    r = _make_recorder(tmp_path)
    r.stationary_verified_min_spread = 5.0
    snap = r.settings_snapshot()
    assert snap["stationary_verified_min_spread"] == 5.0
    assert {"min_track_length", "verified_confidence_ratio_threshold",
            "stationary_verified_max_displacement"} <= set(snap)


# ---- windowed spread -----------------------------------------------------------

def _sits_then_leaves(still=900, move=40):
    """A bee on one flower for `still` frames, then 40 frames of flight."""
    rows = [[1 + i, 50 + (i % 3) - 1, 50 + (i % 2), None, 100,
             "dl" if i % 2 == 0 else "fgbg", 0.8 if i % 2 == 0 else None] for i in range(still)]
    rows += [[1 + still + i, 50 + 8 * (i + 1), 50, None, 100, "dl", 0.8] for i in range(move)]
    return rows


def test_the_window_is_off_by_default_and_uses_the_whole_track(tmp_path):
    r = _make_recorder(tmp_path)
    assert r.stationary_verified_spread_window == 0
    r.stationary_verified_min_spread = 12.0
    _track(r, _sits_then_leaves())
    r.save_track(0, _force=True)
    (row,) = _info(r)
    assert row["verification"] == "False"                     # whole-track spread is small
    assert float(row["spread_windowed"]) >= 12                # but a window holds the flight: the column shows it


def test_a_windowed_rule_keeps_a_track_that_sits_and_then_leaves(tmp_path):
    r = _make_recorder(tmp_path)
    r.stationary_verified_min_spread = 12.0
    r.stationary_verified_spread_window = 250
    _track(r, _sits_then_leaves())
    r.save_track(0, _force=True)
    (row,) = _info(r)
    assert row["verification"] == "True"
    assert r.track_stats["verified_blocked_static"] == 0


def test_a_windowed_rule_still_blocks_a_static_track(tmp_path):
    r = _make_recorder(tmp_path)
    r.stationary_verified_min_spread = 12.0
    r.stationary_verified_spread_window = 250
    _track(r, _static(400))
    r.save_track(0, _force=True)
    (row,) = _info(r)
    assert row["verification"] == "False" and float(row["spread_windowed"]) < 3
    assert r.track_stats["verified_blocked_static"] == 1


def test_the_window_is_in_the_run_summary_snapshot(tmp_path):
    r = _make_recorder(tmp_path)
    r.stationary_verified_spread_window = 250
    assert r.settings_snapshot()["stationary_verified_spread_window"] == 250
