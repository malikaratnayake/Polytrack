import math
import random

import pytest

from polytrack.validation.scoring import (
    DEFAULT_WEIGHTS,
    NO_EVIDENCE_SCORE,
    ScoringWeights,
    SortMode,
    combined_confidence,
    evidence,
    rank_key,
    sort_rows,
    uncertainty,
)


def test_combined_confidence_trait_only():
    row = {"trait_score": 0.8, "confidence_mean": None, "dl_confirmed_ratio": None}
    assert combined_confidence(row) == 0.8


def test_combined_confidence_dl_only_no_ratio():
    row = {"trait_score": None, "confidence_mean": 0.6, "dl_confirmed_ratio": None}
    assert combined_confidence(row) == 0.6


def test_combined_confidence_dl_only_with_ratio_modulation():
    row = {"trait_score": None, "confidence_mean": 0.8, "dl_confirmed_ratio": 0.2}
    # 0.8 * (0.5 + 0.5*0.2) = 0.8 * 0.6 = 0.48
    assert combined_confidence(row) == 0.48


def test_combined_confidence_both_is_weighted_mean():
    row = {"trait_score": 0.8, "confidence_mean": 0.4, "dl_confirmed_ratio": 1.0}
    # dl evidence = 0.4 * (0.5 + 0.5*1.0) = 0.4; mean of 0.8 and 0.4 = 0.6
    assert combined_confidence(row) == pytest.approx(0.6)


def test_combined_confidence_no_evidence_is_total_not_none_or_nan():
    row = {"trait_score": None, "confidence_mean": None, "dl_confirmed_ratio": None}
    score = combined_confidence(row)
    assert score is not None
    assert not math.isnan(score)
    assert score == NO_EVIDENCE_SCORE


def test_combined_confidence_never_none_or_nan_over_all_missing_combinations():
    for trait in (None, 0.0, 0.5, 1.0):
        for mean in (None, 0.0, 0.5, 1.0):
            for ratio in (None, 0.0, 0.5, 1.0):
                row = {"trait_score": trait, "confidence_mean": mean, "dl_confirmed_ratio": ratio}
                score = combined_confidence(row)
                assert score is not None
                assert not math.isnan(score)
                assert 0.0 <= score <= 1.0


def test_rank_key_sorts_no_evidence_rows_last():
    rows = [
        {"file": "c", "trait_score": None, "confidence_mean": None, "dl_confirmed_ratio": None},
        {"file": "a", "trait_score": 0.9, "confidence_mean": None, "dl_confirmed_ratio": None},
        {"file": "b", "trait_score": 0.5, "confidence_mean": None, "dl_confirmed_ratio": None},
    ]
    ranked = sorted(rows, key=rank_key)
    assert [r["file"] for r in ranked] == ["a", "b", "c"]


def test_rank_key_prefers_more_evidenced_row_on_tied_score():
    tied_score = 0.8
    single_evidence = {"file": "single", "trait_score": tied_score, "confidence_mean": None, "dl_confirmed_ratio": None}
    both_evidence = {"file": "both", "trait_score": tied_score, "confidence_mean": tied_score, "dl_confirmed_ratio": 1.0}
    ranked = sorted([single_evidence, both_evidence], key=rank_key)
    assert ranked[0]["file"] == "both"


def test_rank_key_deterministic_regardless_of_input_order():
    rows = [
        {"file": f"track_{i}", "trait_score": (i % 7) / 7, "confidence_mean": None, "dl_confirmed_ratio": None}
        for i in range(30)
    ]
    expected = sorted(rows, key=rank_key)
    shuffled = list(rows)
    random.Random(1234).shuffle(shuffled)
    actual = sorted(shuffled, key=rank_key)
    assert [r["file"] for r in actual] == [r["file"] for r in expected]


def test_combined_confidence_monotonic_in_dl_mean():
    low = combined_confidence({"trait_score": None, "confidence_mean": 0.2, "dl_confirmed_ratio": 1.0})
    high = combined_confidence({"trait_score": None, "confidence_mean": 0.8, "dl_confirmed_ratio": 1.0})
    assert high > low


def test_uncertainty_is_distance_from_threshold():
    assert uncertainty({"trait_score": 0.53}, threshold=0.53) == 0.0
    assert uncertainty({"trait_score": 0.9}, threshold=0.53) == abs(0.9 - 0.53)


def test_uncertainty_is_inf_not_nan_when_trait_score_missing():
    value = uncertainty({"trait_score": None}, threshold=0.53)
    assert value == math.inf
    assert not math.isnan(value)


def test_sort_rows_confidence_mode_is_default_descending():
    rows = [
        {"file": "low", "trait_score": 0.2, "confidence_mean": None, "dl_confirmed_ratio": None},
        {"file": "high", "trait_score": 0.9, "confidence_mean": None, "dl_confirmed_ratio": None},
    ]
    ranked = sort_rows(rows, SortMode.CONFIDENCE)
    assert [r["file"] for r in ranked] == ["high", "low"]


def test_sort_rows_uncertain_mode_orders_by_distance_from_threshold():
    rows = [
        {"file": "far", "trait_score": 0.99, "confidence_mean": None, "dl_confirmed_ratio": None},
        {"file": "near", "trait_score": 0.55, "confidence_mean": None, "dl_confirmed_ratio": None},
    ]
    ranked = sort_rows(rows, SortMode.UNCERTAIN, uncertainty_threshold=0.53)
    assert [r["file"] for r in ranked] == ["near", "far"]


def test_sort_rows_random_mode_is_seed_reproducible():
    rows = [{"file": f"t{i}"} for i in range(20)]
    a = sort_rows(rows, SortMode.RANDOM, random_seed=42)
    b = sort_rows(rows, SortMode.RANDOM, random_seed=42)
    assert [r["file"] for r in a] == [r["file"] for r in b]


def test_sort_rows_random_mode_does_not_mutate_input():
    rows = [{"file": f"t{i}"} for i in range(10)]
    original_order = [r["file"] for r in rows]
    sort_rows(rows, SortMode.RANDOM, random_seed=1)
    assert [r["file"] for r in rows] == original_order


def test_custom_weights_are_honoured():
    weights = ScoringWeights(trait_weight=1.0, dl_weight=0.0, dl_ratio_floor=0.5)
    row = {"trait_score": 0.2, "confidence_mean": 0.9, "dl_confirmed_ratio": 1.0}
    assert combined_confidence(row, weights) == 0.2


def test_evidence_omits_missing_features_rather_than_imputing_zero():
    row = {"trait_score": None, "confidence_mean": 0.7, "dl_confirmed_ratio": None}
    parts = evidence(row)
    assert len(parts) == 1
    assert parts[0] == (DEFAULT_WEIGHTS.dl_weight, 0.7)
