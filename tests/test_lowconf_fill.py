"""Weak detector boxes fill coasting rows ("dl_low"); empty trailing rows are trimmed."""
import numpy as np
import pytest

from polytrack.insect_tracker import InsectTracker
from test_new_track_persistence_gate import _make_recorder


def _tracker(**kw):
    t = InsectTracker.__new__(InsectTracker)
    t.track_velocities = {}
    t.consecutive_missing = {}
    t.gate_speed_multiplier = 2.0
    t.gate_missing_growth_px = 5.0
    t.gate_missing_growth_cap_frames = 10
    t.gate_max_multiplier = 3.0
    t.associated_columns = 8
    t.max_interframe_travel = [50, 50]
    t.assignment_method = "HungarianMethod"
    t.lowconf_fill = True
    t.lowconf_fill_gate_scale = 0.6
    t.lowconf_fill_max_frames = 3
    t.predictions = np.array([[1, 100.0, 100.0]])
    t._frame_low_conf = np.zeros((0, 7))
    for k, v in kw.items():
        setattr(t, k, v)
    return t


def _low(x, y, area=400, conf=0.15):
    return np.array([[x, y, area, 0, conf, 20.0, 20.0]])


def test_a_weak_box_near_the_expected_position_fills_the_gap():
    t = _tracker(_frame_low_conf=_low(110, 100))
    missing, rows = t._apply_lowconf_fill([1], [], [])
    assert missing == [] and t.lowconf_ids == {1}
    assert rows[0][0] == 1 and (rows[0][1], rows[0][2]) == (110, 100) and rows[0][5] == pytest.approx(0.15)
    assert t.run_stats["lowconf_fills"] == 1


def test_a_weak_box_outside_the_tight_gate_is_ignored():
    t = _tracker(_frame_low_conf=_low(100 + 40, 100))        # gate is 0.6 x 50 = 30
    missing, rows = t._apply_lowconf_fill([1], [], [])
    assert missing == [1] and t.lowconf_ids == set() and len(rows) == 0


def test_a_weak_box_on_an_insect_already_associated_is_not_used_twice():
    t = _tracker(_frame_low_conf=_low(110, 100), predictions=np.array([[1, 100.0, 100.0], [2, 112.0, 100.0]]))
    confident = np.array([[2, 111.0, 100.0, 400, 0, 0.9, 20.0, 20.0]])
    missing, rows = t._apply_lowconf_fill([1], [], confident)
    assert missing == [1] and t.lowconf_ids == set()


def test_off_by_default_does_nothing():
    t = _tracker(lowconf_fill=False, _frame_low_conf=_low(110, 100))
    missing, rows = t._apply_lowconf_fill([1], [], [])
    assert missing == [1] and t.lowconf_ids == set()


def test_fills_stop_after_the_consecutive_limit_and_reset_on_a_real_detection():
    t = _tracker(_frame_low_conf=_low(105, 100))
    for _ in range(3):
        missing, _rows = t._apply_lowconf_fill([1], [], [])
        assert missing == []
    missing, _rows = t._apply_lowconf_fill([1], [], [])             # fourth in a row: capped
    assert missing == [1]
    assert t.run_stats["lowconf_fill_capped"] == 1
    t._apply_lowconf_fill([], np.array([[1, 100.0, 100.0, 400, 0, 0.0, 0.0, 0.0]]), [])   # real detection resets
    missing, _rows = t._apply_lowconf_fill([1], [], [])
    assert missing == []


def test_one_box_cannot_fill_two_tracks():
    t = _tracker(_frame_low_conf=_low(110, 100), predictions=np.array([[1, 100.0, 100.0], [2, 120.0, 100.0]]))
    missing, rows = t._apply_lowconf_fill([1, 2], [], [])
    assert len(rows) == 1 and len(missing) == 1


# ---- recorder: row method, counting, trimming ----------------------------------

def _track(r, track_id=1, rows=None):
    r.insect_tracks.append([track_id, 1, "bee", rows])
    r.track_index[track_id] = len(r.insect_tracks) - 1


def test_a_filled_row_is_written_as_dl_low_with_its_confidence(tmp_path):
    r = _make_recorder(tmp_path)
    _track(r, rows=[[1, 100, 100, None, 400, "dl", 0.9]])
    r.lowconf_track_ids = {1}
    r.record_FGBG_detections(2, np.array([[1, 105, 100, 400, 0, 0.15, 20.0, 20.0]]))
    last = r.insect_tracks[0][3][-1]
    assert last[5] == "dl_low" and last[6] == pytest.approx(0.15)
    assert r.missing_counts[1] == 0


def test_dl_low_rows_are_positions_not_verification_evidence(tmp_path):
    r = _make_recorder(tmp_path)
    rows = [[1, 10, 10, None, 100, "fgbg", None], [2, 11, 10, None, 100, "dl_low", 0.15],
            [3, 12, 10, None, 100, "fgbg", None], [4, 13, 10, None, 100, "dl", 0.9]]
    assert r._dl_confirmed_ratio(rows) == pytest.approx(1 / 4)        # dl_low dilutes, never adds
    assert r._dl_confidence_values(rows) == [0.9]                    # dl_low is not a confirmed detection


def test_low_confidence_hit_for_a_filled_track_is_not_counted_twice(tmp_path):
    r = _make_recorder(tmp_path)
    r.lowconf_track_ids = {1}
    r.record_low_confidence_detections(np.array([[1, 105, 100, 400, 0, 0.15, 20.0, 20.0]]))
    assert r.low_confidence_hits.get(1) is None
    r.lowconf_track_ids = set()
    r.record_low_confidence_detections(np.array([[1, 105, 100, 400, 0, 0.15, 20.0, 20.0]]))
    assert r.low_confidence_hits[1] == [pytest.approx(0.15)]


def _saved_rows(tmp_path):
    f = next(p for p in tmp_path.rglob("*_bee_*.csv"))
    return f.read_text(encoding="utf-8").splitlines()[1:]


def test_trailing_empty_rows_are_trimmed_when_enabled(tmp_path):
    r = _make_recorder(tmp_path, trim_trailing_missing=True)
    rows = [[n, 10 + n, 10, None, 100, "dl", 0.9] for n in range(1, 6)] + [[n, None, None, None, None, None, None] for n in range(6, 66)]
    _track(r, rows=rows)
    r.save_track(0, _force=True)
    assert len(_saved_rows(tmp_path)) == 5
    assert r.track_stats["trailing_rows_trimmed"] == 60


def test_trailing_rows_are_kept_when_trimming_is_off(tmp_path):
    r = _make_recorder(tmp_path)
    rows = [[n, 10 + n, 10, None, 100, "dl", 0.9] for n in range(1, 6)] + [[n, None, None, None, None, None, None] for n in range(6, 66)]
    _track(r, rows=rows)
    r.save_track(0, _force=True)
    assert len(_saved_rows(tmp_path)) == 65
