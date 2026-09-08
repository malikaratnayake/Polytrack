import numpy as np
import pytest

from polytrack.insect_tracker import FGBG_Detector


def _bare_fgbg(**overrides) -> FGBG_Detector:
    """
    _update_activity_estimate / _thin_excess_candidates only touch a
    handful of instance attributes; the real FGBG_Detector.__init__ builds
    an MOG2 model and reads compression sidecar files that aren't relevant
    here. __new__ constructs an instance without running __init__.
    """
    fgbg = FGBG_Detector.__new__(FGBG_Detector)
    fgbg.activity_ema = None
    fgbg.activity_ema_alpha = 0.1
    fgbg.activity_gain = 40.0
    fgbg.activity_scale_cap = 4.0
    fgbg.activity_scale = 1.0
    fgbg.last_activity_ratio = 0.0
    fgbg.max_fgbg_candidates = 3
    fgbg._candidate_thin_growth = 1.5
    fgbg._candidate_thin_max_steps = 5
    for key, value in overrides.items():
        setattr(fgbg, key, value)
    return fgbg


def _mask(fraction: float, size=(100, 100)) -> np.ndarray:
    total = size[0] * size[1]
    on = int(round(total * fraction))
    flat = np.zeros(total, dtype=np.uint8)
    flat[:on] = 255
    return flat.reshape(size)


def _detections_with_areas(areas) -> np.ndarray:
    return np.array([[i, i, a, 0, 0.0, 1.0, 1.0] for i, a in enumerate(areas)], dtype=float)


# ---------------------------------------------------------------------------
# Scene-activity estimate
# ---------------------------------------------------------------------------

def test_first_call_seeds_baseline_without_escalating():
    fgbg = _bare_fgbg()
    scale = fgbg._update_activity_estimate(_mask(0.02))
    assert scale == 1.0
    assert fgbg.activity_ema == pytest.approx(0.02)


def test_activity_at_baseline_does_not_escalate():
    fgbg = _bare_fgbg()
    fgbg._update_activity_estimate(_mask(0.02))
    scale = fgbg._update_activity_estimate(_mask(0.02))
    assert scale == pytest.approx(1.0)


def test_sudden_spike_above_baseline_escalates_scale():
    fgbg = _bare_fgbg()
    fgbg._update_activity_estimate(_mask(0.01))   # calm baseline
    scale = fgbg._update_activity_estimate(_mask(0.05))  # gust: +0.04 excess
    assert scale > 1.0
    assert scale == pytest.approx(1.0 + 0.04 * fgbg.activity_gain)


def test_scale_is_capped():
    fgbg = _bare_fgbg(activity_scale_cap=2.0)
    fgbg._update_activity_estimate(_mask(0.0))
    scale = fgbg._update_activity_estimate(_mask(1.0))  # whole frame flagged foreground
    assert scale == pytest.approx(2.0)


def test_sustained_activity_raises_baseline_so_scale_relaxes():
    fgbg = _bare_fgbg(activity_ema_alpha=0.3)
    fgbg._update_activity_estimate(_mask(0.01))
    first_gust_scale = fgbg._update_activity_estimate(_mask(0.05))

    # Feed the same "windy" ratio repeatedly - the EMA baseline should climb
    # toward it, so an identical frame later reads as decreasingly
    # anomalous instead of permanently maxing out the scale.
    scale = first_gust_scale
    for _ in range(20):
        scale = fgbg._update_activity_estimate(_mask(0.05))

    assert scale < first_gust_scale
    assert fgbg.activity_ema == pytest.approx(0.05, abs=0.01)


# ---------------------------------------------------------------------------
# Graceful candidate thinning (replaces the old all-or-nothing guard)
# ---------------------------------------------------------------------------

def test_thin_returns_input_unchanged_when_under_cap():
    fgbg = _bare_fgbg()
    detections = _detections_with_areas([10, 20])

    result = fgbg._thin_excess_candidates(detections)

    assert len(result) == 2


def test_thin_never_returns_empty_for_nonempty_input():
    fgbg = _bare_fgbg()
    detections = _detections_with_areas([5, 6, 7, 8, 9, 10, 11, 12])

    result = fgbg._thin_excess_candidates(detections)

    assert 0 < len(result) <= fgbg.max_fgbg_candidates


def test_thin_prefers_larger_area_candidates():
    fgbg = _bare_fgbg()
    # Three tiny "noise" blobs, three large "real insect" blobs.
    detections = _detections_with_areas([5, 6, 7, 100, 200, 300])

    result = fgbg._thin_excess_candidates(detections)

    assert sorted(result[:, 2].tolist()) == [100.0, 200.0, 300.0]


def test_thin_falls_back_to_largest_n_when_escalation_overshoots_to_empty():
    """
    A tightly clustered set of candidate areas can overshoot past every
    remaining candidate in a single growth step (e.g. growth=1.5 applied to
    a min area of 100 jumps straight past a 100-119 cluster). This must not
    return an empty array - it should fall back to keeping the largest N.
    """
    fgbg = _bare_fgbg()
    detections = _detections_with_areas(list(range(100, 120)))  # 20 candidates, areas 100..119

    result = fgbg._thin_excess_candidates(detections)

    assert len(result) == fgbg.max_fgbg_candidates
    assert sorted(result[:, 2].tolist()) == [117.0, 118.0, 119.0]
