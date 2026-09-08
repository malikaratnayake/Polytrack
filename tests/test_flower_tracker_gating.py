from types import SimpleNamespace

import numpy as np
import pytest

from polytrack.flower_tracker import FlowerTracker


def _make_flower_tracker(**config_overrides) -> FlowerTracker:
    """
    position_source="annotation" makes DL_Flower_Detector.__init__ skip
    loading a YOLO model entirely (same escape hatch already used in
    test_flower_annotation_parsing.py), so this constructs a fully real
    FlowerTracker - no __new__ bypass needed.
    """
    config = SimpleNamespace(
        prediction_method=["ConstantVelocity"],
        detector_properties=SimpleNamespace(
            model="", iou_threshold=0.95, detection_confidence=0.1, image_size=None, use_fp16=False,
        ),
        classes=[0],
        position_source="annotation",
        **config_overrides,
    )
    return FlowerTracker(config=config, device="cpu", annotation_file=None)


def test_gate_falls_back_to_match_distance_for_a_flower_with_no_radius_yet():
    ft = _make_flower_tracker(match_distance=40.0, match_radius_scale=2.0)
    predictions = np.array([[5, 100.0, 100.0, 100.0, 100.0]])

    gates = ft._build_flower_gate_vector(predictions)

    assert gates[0] == pytest.approx(40.0)


def test_gate_scales_with_last_known_radius():
    ft = _make_flower_tracker(match_distance=40.0, match_radius_scale=2.0)
    ft.last_known_radius[5] = 50.0
    predictions = np.array([[5, 100.0, 100.0, 100.0, 100.0]])

    gates = ft._build_flower_gate_vector(predictions)

    assert gates[0] == pytest.approx(100.0)  # 2.0 * 50.0 dominates the 40px floor


def test_gate_never_narrower_than_match_distance_floor():
    ft = _make_flower_tracker(match_distance=40.0, match_radius_scale=2.0)
    ft.last_known_radius[5] = 5.0  # tiny flower - radius term (10) is below the floor
    predictions = np.array([[5, 100.0, 100.0, 100.0, 100.0]])

    gates = ft._build_flower_gate_vector(predictions)

    assert gates[0] == pytest.approx(40.0)


def test_flower_drifted_beyond_old_fixed_10px_still_associates():
    """
    The association distance used to be a hardcoded 10px module constant.
    A flower that drifted 25px since its last detection (plausible after a
    long detection_interval, or a wind gust) would have been treated as a
    brand new flower under the old code - silently doubling the flower
    count and splitting one flower's visits across two ids. With the
    adaptive, radius-scaled gate it should still associate correctly.
    """
    ft = _make_flower_tracker(match_distance=40.0, match_radius_scale=2.0)
    ft.last_known_radius[3] = 15.0
    predictions = np.array([[3, 100.0, 100.0, 100.0, 100.0]])
    detections = np.array([[125.0, 100.0, 15.0, 0, 0.9]])  # 25px away

    associated, missing, new = ft.process_flower_detections(detections, predictions)

    assert len(associated) == 1
    assert int(associated[0][0]) == 3
    assert missing == []
    assert len(new) == 0


def test_last_known_radius_updates_after_association():
    ft = _make_flower_tracker(match_distance=40.0, match_radius_scale=2.0)
    ft.last_known_radius[3] = 15.0
    predictions = np.array([[3, 100.0, 100.0, 100.0, 100.0]])
    detections = np.array([[105.0, 100.0, 22.0, 0, 0.9]])  # flower has grown

    ft.process_flower_detections(detections, predictions)

    assert ft.last_known_radius[3] == pytest.approx(22.0)


def test_detection_far_outside_gate_becomes_a_new_flower_not_a_match():
    ft = _make_flower_tracker(match_distance=40.0, match_radius_scale=2.0)
    ft.last_known_radius[3] = 15.0  # gate = max(40, 2*15) = 40
    predictions = np.array([[3, 100.0, 100.0, 100.0, 100.0]])
    detections = np.array([[500.0, 100.0, 15.0, 0, 0.9]])  # 400px away - genuinely a different flower

    associated, missing, new = ft.process_flower_detections(detections, predictions)

    assert len(associated) == 0
    assert missing == [3.0]


# ---------------------------------------------------------------------------
# Regression: predictions arrives as a plain Python list, not an ndarray.
#
# TrackingMethods.predict_next() always returns a plain list (see
# tracking_methods.py), and main.py seeds flower_predictions as [] before
# the first flower-detection cycle - so process_flower_detections() is
# ALWAYS called with a list in real runs, never a pre-converted ndarray.
# The old Hungarian_method() tolerated this via chained predictions[p][1]
# indexing; _build_flower_gate_vector's predictions[i, 0] tuple indexing
# does not, unless predictions is normalized to an ndarray first.
# ---------------------------------------------------------------------------

def test_gate_vector_accepts_plain_list_predictions():
    ft = _make_flower_tracker(match_distance=40.0, match_radius_scale=2.0)
    ft.last_known_radius[3] = 50.0
    predictions = [[3, 100.0, 100.0, 100.0, 100.0]]  # plain list, as predict_next() actually returns

    gates = ft._build_flower_gate_vector(predictions)

    assert gates[0] == pytest.approx(100.0)


def test_process_flower_detections_accepts_plain_list_predictions():
    ft = _make_flower_tracker(match_distance=40.0, match_radius_scale=2.0)
    ft.last_known_radius[3] = 15.0
    predictions = [[3, 100.0, 100.0, 100.0, 100.0]]  # plain list, as predict_next() actually returns
    detections = np.array([[105.0, 100.0, 15.0, 0, 0.9]])

    associated, missing, new = ft.process_flower_detections(detections, predictions)

    assert len(associated) == 1
    assert int(associated[0][0]) == 3


def test_process_flower_detections_accepts_empty_list_predictions():
    # main.py's initial state before the first flower-detection cycle.
    ft = _make_flower_tracker(match_distance=40.0, match_radius_scale=2.0)
    detections = np.array([[105.0, 100.0, 15.0, 0, 0.9]])

    associated, missing, new = ft.process_flower_detections(detections, [])

    assert len(associated) == 0
    assert missing == []
    assert len(new) == 1
    assert len(new) == 1
