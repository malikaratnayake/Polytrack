import pytest

from polytrack.validation.visits import evaluate_visits, temporal_iou


def test_temporal_iou():
    assert temporal_iou((0, 10), (5, 15)) == pytest.approx(5 / 15)
    assert temporal_iou((0, 1), (2, 3)) == 0.0


def test_matching_bias_and_counts():
    truth = [("A", 0, 10), ("A", 20, 30), ("B", 0, 5)]
    pred = [("A", 1, 12), ("A", 50, 60), ("B", 0, 5), ("C", 0, 3)]
    r = evaluate_visits(truth, pred, min_iou=0.3)
    assert r["matched"] == 2                       # A(0-10)~A(1-12), B~B
    assert r["precision"] == 0.5 and r["recall"] == pytest.approx(2 / 3)
    assert r["duration_bias"] == pytest.approx((1 + 0) / 2)   # 11 vs 10, 5 vs 5
    assert r["per_flower"]["A"]["error"] == 0
    assert r["per_flower"]["C"]["error"] == 1
    assert r["count_mae"] == pytest.approx((0 + 0 + 1) / 3)


def test_visit_on_other_flower_never_matches():
    r = evaluate_visits([("A", 0, 10)], [("B", 0, 10)])
    assert r["matched"] == 0 and r["f1"] == 0.0
