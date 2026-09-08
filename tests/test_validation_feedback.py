import copy

from polytrack.validation.feedback import TRAIT_ENABLED_PATH, TRAIT_THRESHOLD_PATH, propose_config_changes


def _base_config():
    return {"insect_tracking": {"trait": {"enabled": True, "threshold": 0.53}}}


def test_no_changes_when_result_has_error():
    result = {"error": "No labelled tracks joined - label some tracks in Validation first."}
    assert propose_config_changes(result, _base_config(), min_recall=0.99) == []


def test_no_changes_when_no_threshold_reaches_min_recall():
    result = {"trait_score_sweep_best_at_min_recall": None}
    assert propose_config_changes(result, _base_config(), min_recall=0.99) == []


def test_proposes_threshold_change_when_different_from_current():
    result = {
        "trait_score_sweep_best_at_min_recall": {"threshold": 0.62, "precision": 0.9, "recall": 0.99, "f1": 0.94},
        "verified_flag": {"precision": 0.7, "f1": 0.8},
    }
    changes = propose_config_changes(result, _base_config(), min_recall=0.99)
    threshold_changes = [c for c in changes if c.path == TRAIT_THRESHOLD_PATH]
    assert len(threshold_changes) == 1
    change = threshold_changes[0]
    assert change.current == 0.53
    assert change.proposed == 0.62
    assert "0.99" in change.rationale


def test_no_threshold_change_when_proposed_equals_current():
    result = {
        "trait_score_sweep_best_at_min_recall": {"threshold": 0.53, "precision": 0.9, "recall": 0.99, "f1": 0.9},
        "verified_flag": {"precision": 0.7, "f1": 0.9},
    }
    changes = propose_config_changes(result, _base_config(), min_recall=0.99)
    assert not any(c.path == TRAIT_THRESHOLD_PATH for c in changes)


def test_proposes_enabling_trait_when_it_beats_verified_flag_and_currently_disabled():
    config = {"insect_tracking": {"trait": {"enabled": False, "threshold": 0.53}}}
    result = {
        "trait_score_sweep_best_at_min_recall": {"threshold": 0.53, "precision": 0.9, "recall": 0.99, "f1": 0.95},
        "verified_flag": {"precision": 0.6, "f1": 0.5},
    }
    changes = propose_config_changes(result, config, min_recall=0.99)
    enable_changes = [c for c in changes if c.path == TRAIT_ENABLED_PATH]
    assert len(enable_changes) == 1
    assert enable_changes[0].proposed is True


def test_does_not_propose_enabling_trait_when_already_enabled():
    result = {
        "trait_score_sweep_best_at_min_recall": {"threshold": 0.53, "precision": 0.9, "recall": 0.99, "f1": 0.95},
        "verified_flag": {"precision": 0.6, "f1": 0.5},
    }
    changes = propose_config_changes(result, _base_config(), min_recall=0.99)
    assert not any(c.path == TRAIT_ENABLED_PATH for c in changes)


def test_does_not_propose_enabling_trait_when_it_does_not_beat_verified_flag():
    config = {"insect_tracking": {"trait": {"enabled": False, "threshold": 0.53}}}
    result = {
        "trait_score_sweep_best_at_min_recall": {"threshold": 0.53, "precision": 0.6, "recall": 0.99, "f1": 0.5},
        "verified_flag": {"precision": 0.9, "f1": 0.9},
    }
    changes = propose_config_changes(result, config, min_recall=0.99)
    assert not any(c.path == TRAIT_ENABLED_PATH for c in changes)


def test_propose_config_changes_never_mutates_input_config():
    config = _base_config()
    snapshot = copy.deepcopy(config)
    result = {
        "trait_score_sweep_best_at_min_recall": {"threshold": 0.62, "precision": 0.9, "recall": 0.99, "f1": 0.94},
        "verified_flag": {"precision": 0.7, "f1": 0.8},
    }
    propose_config_changes(result, config, min_recall=0.99)
    assert config == snapshot
