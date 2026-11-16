import numpy as np

from polytrack.calibrate import as_yaml_block, nearest_displacements, propose_settings


def test_nearest_displacements_ignores_arrivals():
    prev = np.array([[0.0, 0.0], [100.0, 100.0]])
    now = np.array([[3.0, 4.0], [500.0, 500.0]])
    assert nearest_displacements(prev, now, max_distance=50) == [5.0]
    assert nearest_displacements(np.zeros((0, 2)), now, 50) == []


def test_proposal_brackets_the_observed_sizes():
    rng = np.random.default_rng(1)
    w = rng.uniform(20, 40, 200)
    h = rng.uniform(20, 40, 200)
    d = rng.uniform(0, 30, 200)
    p = propose_settings(w, h, d, frame_width=1920)
    areas = w * h
    assert p["ok"] and p["reference_width"] == 1920
    assert p["min_blob_area"] < areas.min() and p["max_blob_area"] > areas.max()
    assert 20 <= p["body_length_px"] <= 40
    assert p["jump_distance"][0] >= np.percentile(d, 95)
    assert "reference_width: 1920" in as_yaml_block(p)


def test_too_few_samples_is_refused_not_guessed():
    p = propose_settings([30] * 5, [30] * 5, [], 1920)
    assert not p["ok"] and "only 5" in p["reason"]
    assert as_yaml_block(p).startswith("# calibration failed")
