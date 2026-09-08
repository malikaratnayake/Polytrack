import numpy as np
import pytest

from polytrack.insect_tracker import InsectTracker


def _bare_tracker(**overrides) -> InsectTracker:
    """
    _build_gate_vector only touches a handful of instance attributes; the
    real InsectTracker.__init__ loads YOLO models and isn't something a
    unit test should pay for. __new__ constructs an instance without
    running __init__, and we set exactly the attributes the method under
    test reads.
    """
    tracker = InsectTracker.__new__(InsectTracker)
    tracker.track_velocities = {}
    tracker.consecutive_missing = {}
    tracker.gate_speed_multiplier = 2.0
    tracker.gate_missing_growth_px = 5.0
    tracker.gate_missing_growth_cap_frames = 10
    tracker.gate_max_multiplier = 3.0
    for key, value in overrides.items():
        setattr(tracker, key, value)
    return tracker


def test_gate_equals_base_for_stationary_never_missing_track():
    tracker = _bare_tracker()
    predictions = np.array([[1, 0.0, 0.0]])

    gates = tracker._build_gate_vector(predictions, base_gate=50.0)

    assert gates[0] == pytest.approx(50.0)


def test_gate_widens_with_recent_speed():
    tracker = _bare_tracker()
    tracker.track_velocities = {1: (15.0, 0.0)}  # speed = 15 px/frame

    gates = tracker._build_gate_vector(np.array([[1, 0.0, 0.0]]), base_gate=50.0)

    assert gates[0] == pytest.approx(50.0 + 2.0 * 15.0)  # 80.0


def test_gate_widens_with_consecutive_missing_frames_up_to_cap():
    tracker = _bare_tracker()
    tracker.consecutive_missing = {1: 4, 2: 999}  # 999 should clamp to the cap (10)

    gates = tracker._build_gate_vector(np.array([[1, 0.0, 0.0], [2, 0.0, 0.0]]), base_gate=50.0)

    assert gates[0] == pytest.approx(50.0 + 5.0 * 4)    # 70.0
    assert gates[1] == pytest.approx(50.0 + 5.0 * 10)   # 100.0, not 5.0*999


def test_gate_is_capped_at_max_multiplier_of_base():
    tracker = _bare_tracker(gate_max_multiplier=1.5)
    tracker.track_velocities = {1: (1000.0, 0.0)}  # would otherwise blow past any sane gate

    gates = tracker._build_gate_vector(np.array([[1, 0.0, 0.0]]), base_gate=50.0)

    assert gates[0] == pytest.approx(75.0)  # 50 * 1.5, not 50 + 2*1000


def test_gate_is_per_prediction_row_independent():
    tracker = _bare_tracker()
    tracker.track_velocities = {1: (20.0, 0.0), 2: (0.0, 0.0)}
    tracker.consecutive_missing = {2: 3}

    gates = tracker._build_gate_vector(
        np.array([[1, 0.0, 0.0], [2, 500.0, 500.0]]), base_gate=50.0
    )

    assert gates[0] == pytest.approx(50.0 + 2.0 * 20.0)  # fast, never missing
    assert gates[1] == pytest.approx(50.0 + 5.0 * 3)     # stationary, missing 3 frames


def test_gate_vector_empty_predictions_returns_empty_array():
    tracker = _bare_tracker()

    gates = tracker._build_gate_vector(np.zeros((0, 3)), base_gate=50.0)

    assert len(gates) == 0


# ---------------------------------------------------------------------------
# process_detections: the actual integration point where the per-prediction
# gate vector feeds the Hungarian assignment. Exercises the full path
# (gate build -> assignment -> associated/missing split) without needing a
# real YOLO model.
# ---------------------------------------------------------------------------

def _bare_tracker_for_process_detections(**overrides) -> InsectTracker:
    tracker = _bare_tracker(**overrides)
    tracker.max_interframe_travel = [50, 50]
    tracker.assignment_method = "HungarianMethod"
    tracker.missing_jump_scale = getattr(tracker, "missing_jump_scale", 1.5)
    tracker.missing_jump_scale_by_class = getattr(tracker, "missing_jump_scale_by_class", None)
    tracker.associated_columns = 8
    tracker.dl_detector = False  # skip the DL-only IoU dedup tail, irrelevant here
    tracker.dl_rescue_require_species_match = True
    return tracker


def test_process_detections_speed_adaptive_gate_recovers_fast_track():
    tracker = _bare_tracker_for_process_detections()
    tracker.track_velocities = {1: (30.0, 0.0)}  # adaptive gate = 50 + 2*30 = 110

    predictions = [[1, 0.0, 0.0]]
    # 90px away: outside the fixed 50px base gate, inside the adaptive one.
    detections = np.array([[90.0, 0.0, 100.0, 0.0, 0.9]])

    associated, missing, unassociated = tracker.process_detections(
        fg_detections=None, dl_detections=detections, predictions=predictions
    )

    assert len(associated) == 1
    assert int(associated[0][0]) == 1
    assert missing == []


def test_process_detections_respects_tight_gate_for_stationary_track():
    tracker = _bare_tracker_for_process_detections()
    # No velocity/missing history recorded -> gate stays at base_gate (50).

    predictions = [[1, 0.0, 0.0]]
    detections = np.array([[90.0, 0.0, 100.0, 0.0, 0.9]])  # 90px away, exceeds base_gate

    associated, missing, unassociated = tracker.process_detections(
        fg_detections=None, dl_detections=detections, predictions=predictions
    )

    assert len(associated) == 0
    assert missing == [1]


def test_wide_dl_rescue_does_not_cross_species():
    tracker = _bare_tracker_for_process_detections(missing_jump_scale=4.0)

    predictions = [[200001000547, 0.0, 0.0]]  # species digit 2 -> class index 1 (moth)
    honeybee_detection = np.array([[90.0, 0.0, 100.0, 0.0, 0.9]])

    associated, missing, unassociated = tracker.process_detections(
        fg_detections=None, dl_detections=honeybee_detection, predictions=predictions
    )

    assert len(associated) == 0
    assert missing == [200001000547]
    assert len(unassociated) == 1

    moth_detection = np.array([[90.0, 0.0, 100.0, 1.0, 0.9]])
    associated, missing, unassociated = tracker.process_detections(
        fg_detections=None, dl_detections=moth_detection, predictions=predictions
    )

    assert len(associated) == 1
    assert int(associated[0][0]) == 200001000547
    assert missing == []


def test_class_specific_rescue_scale_keeps_moth_wide_without_honeybee_jump():
    tracker = _bare_tracker_for_process_detections(
        missing_jump_scale=1.5,
        missing_jump_scale_by_class=[1.5, 4.0, 1.5],
    )

    detections = np.array([
        [180.0, 0.0, 100.0, 0.0, 0.9],
        [180.0, 500.0, 100.0, 1.0, 0.9],
    ])
    predictions = np.array([
        [100001000547, 0.0, 0.0],      # honeybee: 50 * 1.5 = 75px rescue limit
        [200001000548, 0.0, 500.0],    # moth: 50 * 4.0 = 200px rescue limit
    ])

    associated, missing, unassociated = tracker.process_detections(
        fg_detections=None, dl_detections=detections, predictions=predictions
    )

    assert [int(row[0]) for row in associated] == [200001000548]
    assert missing == [100001000547]
    assert len(unassociated) == 1
    assert unassociated[0][3] == pytest.approx(0.0)
