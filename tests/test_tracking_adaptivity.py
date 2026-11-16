import numpy as np
import pytest

from polytrack.tracking_methods import TrackingMethods


def _tm(method="ConstantVelocity"):
    return TrackingMethods(prediction_method=[method])


# ---------------------------------------------------------------------------
# Stateful Kalman filter: velocity must keep propagating through occlusion
# instead of freezing at the last-known position (the bug: predict_next used
# to rebuild a fresh filter from scratch every call, seeded from only the
# last two positions - a missing row has x0==x1, so velocity always
# recomputed to zero and the "prediction" was just the frozen last position).
# ---------------------------------------------------------------------------

def test_kalman_prediction_keeps_extrapolating_through_occlusion():
    tm = _tm("Kalman")

    # Two genuine detections establish steady rightward motion (~10 px/frame).
    tm.predict_next([[1, 10.0, 0.0, 0.0, 0.0, 0]])
    predicted = tm.predict_next([[1, 20.0, 0.0, 10.0, 0.0, 0]])
    assert predicted[0][1] == pytest.approx(30.0, abs=1.0)

    # The track goes missing: Recorder freezes x0/y0 at the last real
    # detection (20, 0) and marks is_missing=1. A stateless filter would
    # recompute velocity as (20-20)=0 and predict the same frozen position
    # forever; the persistent filter should keep advancing using the
    # velocity it already estimated.
    last_predicted_x = None
    for _ in range(3):
        predicted = tm.predict_next([[1, 20.0, 0.0, 20.0, 0.0, 1]])
        last_predicted_x = predicted[0][1]

    assert last_predicted_x > 20.0, "prediction froze at the last detected position during occlusion"


def test_kalman_filter_state_is_pruned_when_track_disappears():
    tm = _tm("Kalman")
    tm.predict_next([[1, 10.0, 0.0, 0.0, 0.0, 0]])
    assert 1 in tm.track_filters
    assert 1 in tm.track_velocities

    # Track 1 no longer appears (Recorder stopped including it - saved/evicted).
    tm.predict_next([[2, 5.0, 5.0, 0.0, 0.0, 0]])
    assert 1 not in tm.track_filters
    assert 1 not in tm.track_velocities


def test_constant_velocity_prediction_extrapolates_through_missing_rows():
    tm = _tm("ConstantVelocity")

    predicted = tm.predict_next([[1, 20.0, 0.0, 10.0, 0.0, 0]])
    assert predicted[0][1:] == pytest.approx([30.0, 0.0])

    # Report B3: while missing, the frozen last position keeps moving along
    # the stored velocity (10 px/frame), damped by 0.9 per missed frame.
    predicted = tm.predict_next([[1, 20.0, 0.0, 20.0, 0.0, 1]])
    assert predicted[0][1:] == pytest.approx([29.0, 0.0])
    predicted = tm.predict_next([[1, 20.0, 0.0, 20.0, 0.0, 1]])
    assert predicted[0][1:] == pytest.approx([20.0 + 10 * (0.9 + 0.81), 0.0])


# ---------------------------------------------------------------------------
# Per-prediction (vector) association thresholds
# ---------------------------------------------------------------------------

def test_hungarian_assignment_scalar_threshold_is_backward_compatible():
    tm = _tm()
    detections = np.array([[10.0, 0.0]])
    predictions = np.array([[1, 0.0, 0.0]])

    assert tm.hungarian_assignment(detections, predictions, cost_threshold=5.0) == []
    assert tm.hungarian_assignment(detections, predictions, cost_threshold=20.0) == [(0, 0)]


def test_hungarian_assignment_per_prediction_vector_threshold():
    tm = _tm()
    # P1 and P2 are far apart, each with one nearby detection, so the
    # globally optimal Hungarian pairing is unambiguous (D0->P0, D1->P1).
    predictions = np.array([[1, 0.0, 0.0], [2, 1000.0, 0.0]])
    detections = np.array([[30.0, 0.0], [1080.0, 0.0]])  # 30px from P0, 80px from P1

    # P0's own gate (20) is tighter than its match distance (30) -> rejected.
    # P1's own gate (100) is wider than its match distance (80) -> accepted.
    assignments = tm.hungarian_assignment(detections, predictions, cost_threshold=np.array([20.0, 100.0]))

    assert assignments == [(1, 1)]


def test_assign_by_proximity_per_prediction_vector_does_not_stop_early():
    """
    With a single scalar threshold, the old implementation could safely
    `break` as soon as the globally-smallest remaining cost exceeded the
    threshold (nothing costlier could possibly pass either). With
    per-prediction thresholds that reasoning breaks: the smallest cost can
    fail its own prediction's narrow gate while a costlier pair elsewhere
    is within a different, wider gate. This reproduces exactly that case.
    """
    tm = _tm()
    predictions = np.array([[1, 0.0, 0.0], [2, 1000.0, 0.0]])
    # D0 is very close to P0 (cost 5 - the global minimum), but P0's own
    # gate is only 2px. D1 is farther from P1 in absolute terms (cost 80)
    # but comfortably within P1's generous 100px gate.
    detections = np.array([[5.0, 0.0], [1080.0, 0.0]])

    assignments = tm.assign_by_proximity(detections, predictions, cost_threshold=np.array([2.0, 100.0]))

    assert assignments == [(1, 1)]


def test_assign_by_proximity_scalar_threshold_is_backward_compatible():
    tm = _tm()
    detections = np.array([[10.0, 0.0]])
    predictions = np.array([[1, 0.0, 0.0]])

    assert tm.assign_by_proximity(detections, predictions, cost_threshold=5.0) == []
    assert tm.assign_by_proximity(detections, predictions, cost_threshold=20.0) == [(0, 0)]


def test_hungarian_gating_never_loses_matches_and_sometimes_gains_them():
    """Report item 13: gate before solving. Over random scenes the gated
    solver returns at least as many in-gate matches as solve-then-filter,
    and more in at least one of them."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    tm = _tm()
    rng = np.random.default_rng(7)
    gained = 0
    for _ in range(300):
        n = rng.integers(2, 6)
        det = rng.uniform(0, 60, (n, 2))
        pred = np.c_[np.arange(n), rng.uniform(0, 60, (n, 2))]
        gates = rng.uniform(3, 25, n)
        pairs = tm.hungarian_assignment(det, pred, cost_threshold=gates)
        cost = cdist(det, pred[:, 1:3])
        assert all(cost[d, p] <= gates[p] for d, p in pairs)            # never returns an out-of-gate pair
        r, c = linear_sum_assignment(cost)
        old = sum(1 for d, p in zip(r, c) if cost[d, p] <= gates[p])    # solve, then filter
        assert len(pairs) >= old
        gained += len(pairs) > old
    assert gained > 0


def test_prediction_steps_by_the_real_frame_gap():
    """Report item 13: on compressed video the next processed frame is dt
    real frames away, and every predictor must advance by dt."""
    for method in ("ConstantVelocity", "Kalman", "ExtendedKalman"):
        tm = _tm(method)
        row = [[1, 20.0, 0.0, 10.0, 0.0, 0]]
        one = tm.predict_next(row, dt=1.0)[0][1]
        tm2 = _tm(method)
        three = tm2.predict_next(row, dt=3.0)[0][1]
        assert three > one, method                       # moves further when more frames elapse
    cv = _tm("ConstantVelocity").predict_next([[1, 20.0, 0.0, 10.0, 0.0, 0]], dt=3.0)[0][1]
    assert cv == pytest.approx(50.0)


@pytest.mark.parametrize("spelling,expected", [
    ("KalmanFilter", "Kalman"), ("Kalman", "Kalman"),
    ("ExtendedKalmanFilter", "ExtendedKalman"), ("EKF", "ExtendedKalman"),
    ("ConstantVelocity", "ConstantVelocity"),
])
def test_every_documented_spelling_of_the_prediction_method_activates_the_filter(spelling, expected):
    """B17: the UI/schema spelling used to fall through to ConstantVelocity."""
    from polytrack.tracking_methods import TrackingMethods
    tm = TrackingMethods([spelling])
    assert tm.prediction_method == expected
    tm.predict_next([[1, 20.0, 0.0, 10.0, 0.0, 0]])
    assert (len(tm.track_filters) == 1) == (expected != "ConstantVelocity")


def _noisy_errors(method, sigma, seeds=20):
    """Insect flies 10 px/frame for 30 frames, sits 40 frames, takes off;
    detections carry `sigma` px of noise. Error is against the true path."""
    true = [10.0 * i for i in range(30)] + [290.0] * 40 + [290.0 + 10.0 * i for i in range(1, 31)]
    runs = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        obs = [x + rng.normal(0, sigma) for x in true]
        tm = _tm(method)
        runs.append([abs(tm.predict_next([[1, obs[k], 0.0, obs[k - 1], 0.0, 0]])[0][1] - true[k + 1])
                     for k in range(1, len(obs) - 1)])
    return np.mean(runs, axis=0)


def test_switching_model_predicts_a_resting_insect_better_under_detection_noise():
    """Feature N6. Measured over 20 noisy runs: while the insect sits, the
    constant-velocity guess jitters with the noise (it reads noise as
    motion); the switching model learns it is hovering. Flight is about the
    same, a few percent worse."""
    cv, sw = _noisy_errors("ConstantVelocity", 1.5), _noisy_errors("Switching", 1.5)
    assert sw[35:65].mean() < 0.7 * cv[35:65].mean()          # resting: >30% better
    assert sw[3:28].mean() < 1.2 * cv[3:28].mean()            # flying: at most 20% worse
    assert sw.mean() < cv.mean()                               # overall better
