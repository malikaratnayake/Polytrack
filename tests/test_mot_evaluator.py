"""Each metric is checked against a case small enough to count by hand."""
import pytest

from polytrack.validation.mot import evaluate_tracking


def _line(tid, frames, x0=0.0, y=0.0, vx=5.0):
    return {f: {tid: (x0 + vx * i, y)} for i, f in enumerate(frames)}


def _merge(*parts):
    out = {}
    for part in parts:
        for f, d in part.items():
            out.setdefault(f, {}).update(d)
    return out


def test_perfect_tracking():
    gt = _line("g", range(10))
    r = evaluate_tracking(gt, _line("p", range(10)))
    assert (r["tp"], r["fp"], r["fn"], r["id_switches"], r["fragmentations"]) == (10, 0, 0, 0, 0)
    assert r["mota"] == 1.0 and r["idf1"] == 1.0 and r["mostly_tracked"] == 1


def test_one_gap_is_one_fragmentation_and_two_misses():
    gt = _line("g", range(10))
    pred = {f: v for f, v in _line("p", range(10)).items() if f not in (4, 5)}
    r = evaluate_tracking(gt, pred)
    assert (r["tp"], r["fn"], r["fp"], r["fragmentations"], r["id_switches"]) == (8, 2, 0, 1, 0)
    assert r["recall"] == 0.8 and r["precision"] == 1.0


def test_identity_change_mid_track_is_one_switch():
    gt = _line("g", range(10))
    pred = _merge(_line("a", range(5)), _line("b", range(5, 10), x0=25.0))
    r = evaluate_tracking(gt, pred)
    assert r["id_switches"] == 1 and r["tp"] == 10
    assert r["mota"] == pytest.approx(0.9)
    assert r["idf1"] == pytest.approx(2 * 5 / 20)        # best id covers 5 of 10 frames


def test_false_positive_track_and_far_point_not_matched():
    gt = _line("g", range(5))
    pred = _merge(_line("p", range(5)), _line("ghost", range(5), y=200.0))
    r = evaluate_tracking(gt, pred, match_distance=15.0)
    assert (r["tp"], r["fp"], r["fn"]) == (5, 5, 0)
    assert r["precision"] == 0.5


def test_empty_prediction():
    r = evaluate_tracking(_line("g", range(4)), {})
    assert r["recall"] == 0.0 and r["fn"] == 4 and r["precision"] is None
