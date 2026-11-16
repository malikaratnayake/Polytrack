"""
stats.py
========
Small interval and sampling helpers shared by the validation tools
(report item 15). numpy only.
"""

from __future__ import annotations

import math

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for a proportion; None when n == 0. Unlike the
    plain normal interval it stays inside [0, 1] and is honest at small n
    and at 0% / 100%, which is exactly where a precision number of "1.00 on
    12 tracks" lives."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def stratified_sample(rows: list[dict], n: int, strata_key, seed: int = 0, min_per_stratum: int = 3) -> list[dict]:
    """Choose about n rows to label so every stratum is represented, even
    rare ones (a plain random sample of mostly-easy tracks says nothing
    about the hard minority). Allocation is proportional with a floor of
    min_per_stratum, and each returned row gets `sample_weight` = stratum
    size / number sampled, so weighted counts estimate the whole
    population."""
    rng = np.random.default_rng(seed)
    strata: dict = {}
    for row in rows:
        strata.setdefault(strata_key(row), []).append(row)
    total = len(rows)
    chosen: list[dict] = []
    for key in sorted(strata, key=str):
        members = strata[key]
        take = min(len(members), max(min_per_stratum, round(n * len(members) / total)))
        idx = rng.choice(len(members), size=take, replace=False)
        for i in idx:
            picked = dict(members[i])
            picked["sample_weight"] = len(members) / take
            picked["stratum"] = key
            chosen.append(picked)
    return chosen


def weighted_rate(flags: list[bool], weights: list[float]) -> float | None:
    """Population-level proportion from a stratified sample."""
    total = float(sum(weights))
    return float(sum(w for f, w in zip(flags, weights) if f)) / total if total else None
