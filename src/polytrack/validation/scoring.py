"""
scoring.py
==========
Combines TRAIT's trajectory-shape score and Polytrack's DL detection
confidence into one track-level ranking score for the Validation queue.

The DL confidence Polytrack records per track used to be a single max
figure (insect_recorder.py's old _max_dl_confidence) - a single
high-confidence false-positive detection could inflate an otherwise weak
track's ranking. Since confidence_mean/confidence_median/
dl_detection_count were added alongside it (save_track in
insect_recorder.py), this module derives the ranking score from those
aggregates - and does so here, downstream of tracking, so the formula can
be retuned without re-running the tracker.

Design constraint: combined_confidence() and uncertainty() are total
functions - they never return None or NaN for a well-formed row. The
annotator this module supersedes (Polytrack_Annotator's app_v3.py)
computed uncertainty as `(trait_score - threshold).abs()` directly on a
pandas column, which is NaN whenever trait_score is missing; pandas'
sort_values() then puts NaN rows *last* regardless of `ascending` - a
silent trap for a "most uncertain first" sort. Every unscored/no-evidence
row here sorts to an explicit, documented place instead.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class ScoringWeights:
    """Overridable from config (validation.ranking.* - see feedback.py's
    writable-keys table) without re-running tracking, since every value
    combined_confidence needs is already on disk in *_verification_Info.csv."""
    trait_weight: float = 0.5
    dl_weight: float = 0.5
    dl_ratio_floor: float = 0.5


DEFAULT_WEIGHTS = ScoringWeights()
NO_EVIDENCE_SCORE = 0.0


def _dl_evidence(row: dict, weights: ScoringWeights) -> float | None:
    """DL's opinion of this track in [0, 1], or None if DL never
    associated a detection with it (a pure-FGBG track)."""
    mean = row.get("confidence_mean")
    if mean is None:
        return None
    ratio = row.get("dl_confirmed_ratio")
    if ratio is None:
        return mean
    # A single 0.95 hit across 200 frames is weaker evidence than 0.95
    # across 190/200 - the ratio modulates the mean but never zeroes it, so
    # a short, genuinely-DL track is never buried below an FGBG blob that
    # happens to have no ratio penalty at all.
    floor = weights.dl_ratio_floor
    return mean * (floor + (1.0 - floor) * ratio)


def evidence(row: dict, weights: ScoringWeights = DEFAULT_WEIGHTS) -> list[tuple[float, float]]:
    """The (weight, value) pairs actually available for this row. A
    missing feature is omitted, not imputed: imputing 0 for a track too
    short for TRAIT (<5 detected positions - see trait_classifier.py) or
    for TRAIT-disabled runs would rank it below an otherwise-identical
    track for a reason that has nothing to do with insect-likelihood."""
    parts = []
    trait = row.get("trait_score")
    if trait is not None:
        parts.append((weights.trait_weight, trait))
    dl = _dl_evidence(row, weights)
    if dl is not None:
        parts.append((weights.dl_weight, dl))
    return parts


def combined_confidence(row: dict, weights: ScoringWeights = DEFAULT_WEIGHTS) -> float:
    """Weight-renormalised mean of available evidence. Always a float in
    [0, 1]; NO_EVIDENCE_SCORE (0.0) when neither TRAIT nor DL has an
    opinion on this track - which sorts it last under the default
    descending-confidence order, deliberately: it is the least-evidenced
    track in the run."""
    parts = evidence(row, weights)
    if not parts:
        return NO_EVIDENCE_SCORE
    total_weight = sum(w for w, _ in parts)
    return sum(w * v for w, v in parts) / total_weight


def rank_key(row: dict, weights: ScoringWeights = DEFAULT_WEIGHTS) -> tuple:
    """Sort key for confident-first ordering: highest combined_confidence
    first; ties broken by more-evidenced-first (a track with both a trait
    and a DL opinion outranks one with a tying score from a single
    feature); final tiebreak on file path so the order is total and
    deterministic - the same input in any order produces the same queue,
    which matters because a track can be labelled in one session and
    revisited in the next."""
    return (-combined_confidence(row, weights), -len(evidence(row, weights)), row.get("file", ""))


def uncertainty(row: dict, threshold: float) -> float:
    """Distance from TRAIT's insect/not_insect decision threshold - low
    values are the tracks a human label improves most (active-learning
    ordering). math.inf, not NaN, when trait_score is unavailable, so
    these rows sort *last* under ascending-uncertainty order explicitly,
    not by sort-implementation accident (see module docstring)."""
    trait = row.get("trait_score")
    if trait is None:
        return math.inf
    return abs(trait - threshold)


class SortMode(str, Enum):
    CONFIDENCE = "confidence"   # default: highest combined_confidence first
    UNCERTAIN = "uncertain"     # lowest |trait_score - threshold| first
    RANDOM = "random"           # unbiased sample - the only mode giving an
                                 # unbiased accuracy estimate if review stops early


def sort_rows(
    rows: list[dict],
    mode: SortMode,
    *,
    weights: ScoringWeights = DEFAULT_WEIGHTS,
    uncertainty_threshold: float = 0.53,
    random_seed: int | None = None,
) -> list[dict]:
    """Order verification rows (as returned by
    discovery.discover_verification_rows / join_labels) for the Validation
    queue. random_seed should be persisted by the caller (e.g. in
    QSettings) - reseeding on every reload would reshuffle an
    in-progress review."""
    if mode is SortMode.CONFIDENCE:
        return sorted(rows, key=lambda r: rank_key(r, weights))
    if mode is SortMode.UNCERTAIN:
        return sorted(rows, key=lambda r: (uncertainty(r, uncertainty_threshold), r.get("file", "")))
    if mode is SortMode.RANDOM:
        shuffled = list(rows)
        random.Random(random_seed).shuffle(shuffled)
        return shuffled
    raise ValueError(f"Unknown sort mode: {mode!r}")
