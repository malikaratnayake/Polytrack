"""
feedback.py
===========
Turns an evaluate.evaluate() result into concrete, reviewable config
changes - closing the loop tools/evaluate_annotations.py used to leave
open: it computed a recommended TRAIT threshold but nothing wrote it back
anywhere, and no code read a tuned threshold back in.

propose_config_changes() never mutates its `config` argument - it only
reads via configpath.get_path and returns proposals. The caller (the
Validation screen's "Evaluate & tune" panel) shows each change as
current -> proposed with its rationale behind a checkbox; only an
explicit Apply click writes it into the in-memory config, which the user
then reviews and saves through Setup like any other config change (see
PolytrackApp._apply_config_changes / SetupScreen.apply_changes in
polytrack_ui.py).
"""

from __future__ import annotations

from dataclasses import dataclass

from polytrack.validation.configpath import get_path

# insect_tracking.trait.threshold / .enabled - see config/default.yaml.
# These are the only config keys evaluate.evaluate()'s output maps onto
# directly:
#   - trait_score_sweep_best_at_min_recall -> a track-level TRAIT decision
#     threshold, which is exactly what insect_tracking.trait.threshold is.
#   - dl_confirmed_ratio_sweep_best_at_min_recall has no corresponding
#     config key today (nothing in the pipeline reads a
#     "min dl_confirmed_ratio" threshold), so it is deliberately not
#     proposed here - offering to apply a key nothing consumes would be
#     worse than not offering it.
#   - the DL detector's own confidence gate
#     (insect_tracking.detector_properties.dl_detection.detection_confidence)
#     is a frame-level gate; the sweep measures a track-level score. Mapping
#     one onto the other is a category error, not a tuning suggestion.
TRAIT_THRESHOLD_PATH = ["insect_tracking", "trait", "threshold"]
TRAIT_ENABLED_PATH = ["insect_tracking", "trait", "enabled"]

# insect_tracking.min_blob_area / .max_blob_area - the classical FGBG blob
# detector's area gate (see insect_tracker.py's process_foreground_blobs).
# evaluate.evaluate_blob_area() only ever hands back FGBG-detection areas
# that already passed the *current* min/max, so a proposal here can only
# ever tighten the range, never loosen it - see _propose_blob_area_changes.
MIN_BLOB_AREA_PATH = ["insect_tracking", "min_blob_area"]
MAX_BLOB_AREA_PATH = ["insect_tracking", "max_blob_area"]
# Headroom below/above the smallest/largest confirmed-insect blob area, so
# a bound isn't fit exactly to what's been labelled so far and doesn't
# clip the next real insect that's only slightly smaller/larger.
BLOB_AREA_MARGIN = 0.10


@dataclass(frozen=True)
class ConfigChange:
    path: list
    label: str
    current: object
    proposed: object
    rationale: str


def _round(value, digits: int = 3):
    return round(value, digits) if isinstance(value, float) else value


def _propose_trait_changes(result: dict, config: dict, min_recall: float) -> list[ConfigChange]:
    trait_best = result.get("trait_score_sweep_best_at_min_recall")
    if trait_best is None:
        return []

    verified_flag = result.get("verified_flag") or {}
    changes: list[ConfigChange] = []

    current_threshold = get_path(config, TRAIT_THRESHOLD_PATH)
    proposed_threshold = _round(trait_best["threshold"])
    if current_threshold != proposed_threshold:
        changes.append(ConfigChange(
            path=TRAIT_THRESHOLD_PATH,
            label="TRAIT decision threshold",
            current=current_threshold,
            proposed=proposed_threshold,
            rationale=(
                f"recall>={min_recall:.2f} at threshold={proposed_threshold} -> "
                f"precision={_round(trait_best['precision'])} "
                f"(vs {_round(verified_flag.get('precision'))} for the current verified flag)"
            ),
        ))

    current_enabled = get_path(config, TRAIT_ENABLED_PATH)
    verified_f1 = verified_flag.get("f1")
    trait_f1 = trait_best.get("f1")
    should_enable = trait_f1 is not None and (verified_f1 is None or trait_f1 > verified_f1)
    if should_enable and current_enabled is not True:
        changes.append(ConfigChange(
            path=TRAIT_ENABLED_PATH,
            label="Enable TRAIT scoring",
            current=current_enabled,
            proposed=True,
            rationale=(
                f"TRAIT separates this dataset better than the verified flag "
                f"(f1={_round(trait_f1)} vs {_round(verified_f1)})"
            ),
        ))

    return changes


def _propose_blob_area_changes(result: dict, config: dict) -> list[ConfigChange]:
    blob = result.get("blob_area") or {}
    insect_areas = blob.get("insect_areas") or []
    if not insect_areas:
        return []
    noise_areas = blob.get("noise_areas") or []

    current_min = get_path(config, MIN_BLOB_AREA_PATH)
    current_max = get_path(config, MAX_BLOB_AREA_PATH)
    insect_min, insect_max = insect_areas[0], insect_areas[-1]
    changes: list[ConfigChange] = []

    if current_min is not None:
        # max(...) is the "never loosen" clamp: candidate_min can undershoot
        # current_min once the margin is applied, but nothing here can prove
        # a blob below current_min is safe to admit - it was never recorded.
        proposed_min = round(max(current_min, insect_min * (1 - BLOB_AREA_MARGIN)))
        excluded = sum(1 for a in noise_areas if a < proposed_min)
        if proposed_min > current_min and excluded > 0:
            changes.append(ConfigChange(
                path=MIN_BLOB_AREA_PATH,
                label="Min blob area",
                current=current_min,
                proposed=proposed_min,
                rationale=(
                    f"smallest confirmed-insect FGBG blob is {round(insect_min)}px² "
                    f"(n={len(insect_areas)}); raising the floor to {proposed_min}px² keeps "
                    f"all of those while dropping {excluded}/{len(noise_areas)} "
                    f"not-insect FGBG blobs before tracking even starts"
                ),
            ))

    if current_max is not None:
        proposed_max = round(min(current_max, insect_max * (1 + BLOB_AREA_MARGIN)))
        excluded = sum(1 for a in noise_areas if a > proposed_max)
        if proposed_max < current_max and excluded > 0:
            changes.append(ConfigChange(
                path=MAX_BLOB_AREA_PATH,
                label="Max blob area",
                current=current_max,
                proposed=proposed_max,
                rationale=(
                    f"largest confirmed-insect FGBG blob is {round(insect_max)}px² "
                    f"(n={len(insect_areas)}); lowering the ceiling to {proposed_max}px² keeps "
                    f"all of those while dropping {excluded}/{len(noise_areas)} "
                    f"not-insect FGBG blobs before tracking even starts"
                ),
            ))

    return changes


def propose_config_changes(result: dict, config: dict, min_recall: float) -> list[ConfigChange]:
    """
    result: the dict returned by evaluate.evaluate() for the tracks/labels
    currently loaded in Validation.
    config: the config dict changes would be applied to (read-only here -
    this function never mutates it). Not necessarily the config the
    evaluated run used: a user can validate an old run's output against
    whatever config is currently open in Setup.

    Each proposal category (TRAIT, blob area, ...) is independent - one
    having nothing to propose (e.g. TRAIT disabled for this dataset)
    must never suppress another that does.
    """
    if "error" in result:
        return []

    return _propose_trait_changes(result, config, min_recall) + _propose_blob_area_changes(result, config)
