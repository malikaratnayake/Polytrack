import numpy as np
import pytest

from polytrack.validation import verifier
from polytrack.validation.stats import stratified_sample, weighted_rate, wilson_interval


def _rows(n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        real = rng.random() < 0.5
        length = rng.integers(25, 200) if real else rng.integers(10, 60)
        rows.append({
            "human_positive": bool(real),
            "dl_confirmed_ratio": float(np.clip(rng.normal(0.6 if real else 0.15, 0.2), 0, 1)),
            "dl_attempts": int(length), "dl_hits": int(length * np.clip(rng.normal(0.6 if real else 0.1, 0.15), 0, 1)),
            "track_length": int(length), "detected_frames": int(length * 0.9),
            "distance": float(length * (4 if real else 1)), "displacement": float(length * (3 if real else 0.3)),
            "confidence_mean": float(np.clip(rng.normal(0.7 if real else 0.3, 0.15), 0, 1)),
            "dl_detection_count": int(length * 0.5),
        })
    return rows


def test_wilson_interval_known_values_and_small_n_honesty():
    lo, hi = wilson_interval(10, 10)
    assert lo == pytest.approx(0.722, abs=0.002) and hi == 1.0
    assert wilson_interval(0, 0) is None
    lo_big, _ = wilson_interval(1200, 1200)
    assert lo_big > 0.99


def test_verifier_separates_classes_on_held_out_folds():
    rows = _rows()
    p = verifier.cross_validated_probabilities(rows)
    y = np.array([r["human_positive"] for r in rows])
    assert p[y].mean() > 0.8 and p[~y].mean() < 0.2
    assert ((p >= 0.5) == y).mean() > 0.93


def test_bands_meet_their_targets_and_leave_a_review_zone():
    rows = _rows(600, seed=1)
    p = verifier.cross_validated_probabilities(rows)
    y = [r["human_positive"] for r in rows]
    bands = verifier.choose_bands(y, p, min_accept_precision=0.95, max_reject_positive_rate=0.05)
    assert bands["accept_at_or_above"] is not None and bands["reject_below"] is not None
    summary = verifier.summarise_bands(y, p, bands)
    assert summary["accept"]["insect_rate_ci"][0] >= 0.95
    assert summary["reject"]["insect_rate_ci"][1] <= 0.05
    assert 0.0 <= summary["review_fraction"] < 0.5


def test_no_band_is_offered_when_the_data_cannot_justify_it():
    y = [True, False] * 15
    p = np.full(30, 0.5)
    bands = verifier.choose_bands(y, p)
    assert bands == {"accept_at_or_above": None, "reject_below": None}
    assert verifier.band(0.9, bands) == "review"


def test_model_round_trips_through_json(tmp_path):
    rows = _rows(80)
    model = verifier.fit(rows)
    verifier.save(model, {"accept_at_or_above": 0.9, "reject_below": 0.1}, tmp_path / "v.json")
    m2, b2 = verifier.load(tmp_path / "v.json")
    assert np.allclose(verifier.predict(model, rows), verifier.predict(m2, rows))
    assert b2["accept_at_or_above"] == 0.9


def test_training_refuses_tiny_or_one_class_data():
    with pytest.raises(ValueError):
        verifier.fit(_rows(5))
    with pytest.raises(ValueError):
        verifier.fit([dict(r, human_positive=True) for r in _rows(30)])


def test_stratified_sample_covers_rare_strata_and_weights_recover_the_population():
    rows = [{"k": "common"}] * 950 + [{"k": "rare"}] * 50
    sample = stratified_sample(rows, n=40, strata_key=lambda r: r["k"])
    assert {r["stratum"] for r in sample} == {"common", "rare"}
    assert sum(r["sample_weight"] for r in sample) == pytest.approx(1000)
    assert weighted_rate([r["k"] == "rare" for r in sample], [r["sample_weight"] for r in sample]) == pytest.approx(0.05)


def test_review_queue_puts_the_most_uncertain_tracks_first_and_respects_the_cap():
    rows = _rows(200)
    model = verifier.fit(rows)
    pool = []
    for i, r in enumerate(_rows(60, seed=9)):
        pool.append(dict(r, file=f"/runs/{'a' if i % 2 else 'b'}/t{i}.csv"))
    queue = verifier.review_queue(model, pool, n=10)
    gaps = [abs(q["probability"] - 0.5) for q in queue]
    assert gaps == sorted(gaps) and len(queue) == 10
    capped = verifier.review_queue(model, pool, n=10, per_video_cap=3)
    assert len(capped) == 6                              # two folders x 3
