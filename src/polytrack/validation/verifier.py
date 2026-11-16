"""
verifier.py
===========
A track verifier trained on your own labels, with accept / review / reject
bands (report items 14 and N13).

Why: the shipped "verified" flag is one number (the share of a track's
frames the DL detector confirmed) compared with one threshold. It cannot
use how long the track is, how far it travelled, how straight it went, or
whether DL actually looked (item 8). A small logistic regression on those
facts, trained on the tracks you already labelled in the Validation screen,
can.

The output is a probability that the track is a real insect and a band:

  accept   probability high enough that, on held-out labels, at least
           `min_accept_precision` of accepted tracks are real - judged by
           the lower end of a Wilson interval, so a lucky small sample
           cannot set a loose threshold
  reject   probability low enough that at most `max_reject_positive_rate`
           of rejected tracks are real (upper end of the interval)
  review   everything between: the tracks worth a person's time

Bands are chosen on cross-validated probabilities, not on the training
fit, so they reflect how the model does on tracks it has not seen.

numpy only (no scikit-learn dependency).
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from polytrack.validation.stats import wilson_interval

FEATURE_NAMES = (
    "dl_confirmed_ratio", "dl_hit_rate", "log_track_length", "coverage",
    "log_distance", "log_displacement", "straightness", "confidence_mean", "log_dl_count",
)


def _num(row: dict, key: str):
    v = row.get(key)
    return None if v is None or v == "" else float(v)


def features(row: dict) -> list[float | None]:
    ratio = _num(row, "dl_confirmed_ratio")
    attempts, hits = _num(row, "dl_attempts"), _num(row, "dl_hits")
    length, detected = _num(row, "track_length"), _num(row, "detected_frames")
    distance, displacement = _num(row, "distance"), _num(row, "displacement")
    conf = _num(row, "confidence_mean")
    count = _num(row, "dl_detection_count")
    return [
        ratio,
        hits / attempts if attempts else None,
        math.log1p(length) if length is not None else None,
        detected / length if length else None,
        math.log1p(distance) if distance is not None else None,
        math.log1p(displacement) if displacement is not None else None,
        min(1.0, displacement / distance) if distance else None,
        conf,
        math.log1p(count) if count is not None else None,
    ]


def _matrix(rows: list[dict], medians: np.ndarray | None = None):
    raw = np.array([[np.nan if v is None else v for v in features(r)] for r in rows], dtype=float)
    if medians is None:
        with np.errstate(all="ignore"):
            medians = np.nanmedian(raw, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
    missing = np.isnan(raw)
    filled = np.where(missing, medians, raw)
    return filled, medians


def fit(rows: list[dict], l2: float = 1.0, iterations: int = 200) -> dict:
    """Regularised logistic regression by Newton steps. rows need
    `human_positive`."""
    if len(rows) < 10:
        raise ValueError(f"need at least 10 labelled tracks to train, got {len(rows)}")
    y = np.array([1.0 if r["human_positive"] else 0.0 for r in rows])
    if y.min() == y.max():
        raise ValueError("labels are all one class; the verifier needs both insects and non-insects")
    X, medians = _matrix(rows)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    Z = np.c_[np.ones(len(X)), (X - mean) / std]
    w = np.zeros(Z.shape[1])
    reg = np.eye(Z.shape[1]) * l2
    reg[0, 0] = 0.0
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        grad = Z.T @ (p - y) + reg @ w
        hess = (Z.T * (p * (1 - p))) @ Z + reg + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return {"weights": w.tolist(), "mean": mean.tolist(), "std": std.tolist(),
            "medians": medians.tolist(), "features": list(FEATURE_NAMES)}


def predict(model: dict, rows: list[dict]) -> np.ndarray:
    X, _ = _matrix(rows, np.array(model["medians"]))
    Z = np.c_[np.ones(len(X)), (X - np.array(model["mean"])) / np.array(model["std"])]
    return 1 / (1 + np.exp(-np.clip(Z @ np.array(model["weights"]), -30, 30)))


def cross_validated_probabilities(rows: list[dict], folds: int = 5, seed: int = 0, l2: float = 1.0) -> np.ndarray:
    """Out-of-fold probability for every row. Folds are stratified by label
    so each has both classes."""
    rng = np.random.default_rng(seed)
    y = np.array([bool(r["human_positive"]) for r in rows])
    fold_of = np.zeros(len(rows), dtype=int)
    for cls in (True, False):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % folds
    out = np.zeros(len(rows))
    for k in range(folds):
        train = [r for r, f in zip(rows, fold_of) if f != k]
        test_idx = np.flatnonzero(fold_of == k)
        model = fit(train, l2=l2)
        out[test_idx] = predict(model, [rows[i] for i in test_idx])
    return out


def choose_bands(labels, probabilities, min_accept_precision: float = 0.95,
                 max_reject_positive_rate: float = 0.02, min_group: int = 20) -> dict:
    """Pick accept / reject cut-offs on held-out probabilities. Each is the
    least aggressive cut-off whose Wilson bound meets the target, and a
    band is only offered when at least `min_group` tracks fall in it."""
    y = np.asarray(labels, dtype=bool)
    p = np.asarray(probabilities, dtype=float)
    accept = reject = None
    for t in sorted(set(np.round(p, 4)), reverse=False):
        sel = p >= t
        n = int(sel.sum())
        if n < min_group:
            continue
        lo = wilson_interval(int(y[sel].sum()), n)[0]
        if lo >= min_accept_precision:
            accept = float(t)
            break
    for t in sorted(set(np.round(p, 4)), reverse=True):
        sel = p < t
        n = int(sel.sum())
        if n < min_group:
            continue
        hi = wilson_interval(int(y[sel].sum()), n)[1]
        if hi <= max_reject_positive_rate:
            reject = float(t)
            break
    if accept is not None and reject is not None and reject > accept:
        reject = accept
    return {"accept_at_or_above": accept, "reject_below": reject}


def band(probability: float, bands: dict) -> str:
    if bands.get("accept_at_or_above") is not None and probability >= bands["accept_at_or_above"]:
        return "accept"
    if bands.get("reject_below") is not None and probability < bands["reject_below"]:
        return "reject"
    return "review"


def summarise_bands(labels, probabilities, bands: dict) -> dict:
    """What each band contains, with intervals, plus the review workload."""
    y = np.asarray(labels, dtype=bool)
    names = [band(float(p), bands) for p in probabilities]
    out = {}
    for name in ("accept", "review", "reject"):
        sel = np.array([n == name for n in names])
        n = int(sel.sum())
        pos = int(y[sel].sum()) if n else 0
        out[name] = {"tracks": n, "real_insects": pos,
                     "insect_rate_ci": wilson_interval(pos, n)}
    out["review_fraction"] = out["review"]["tracks"] / len(y) if len(y) else None
    return out


def save(model: dict, bands: dict, path) -> None:
    with open(path, "w") as f:
        json.dump({"model": model, "bands": bands}, f, indent=2)


def load(path) -> tuple[dict, dict]:
    with open(path) as f:
        d = json.load(f)
    return d["model"], d["bands"]


def review_queue(model: dict, unlabelled_rows: list[dict], n: int = 50, per_video_cap: int | None = None) -> list[dict]:
    """The tracks most worth labelling next (feature N14): those the model is
    least sure about, closest to probability 0.5 first. `per_video_cap`
    keeps one busy video from filling the queue, so labels cover more
    conditions. Each returned row carries `probability`."""
    if not unlabelled_rows:
        return []
    probs = predict(model, unlabelled_rows)
    order = np.argsort(np.abs(probs - 0.5), kind="stable")
    queue, per_video = [], {}
    for i in order:
        row = dict(unlabelled_rows[i], probability=float(probs[i]))
        video = os.path.dirname(str(row.get("file", "")))
        if per_video_cap is not None and per_video.get(video, 0) >= per_video_cap:
            continue
        per_video[video] = per_video.get(video, 0) + 1
        queue.append(row)
        if len(queue) >= n:
            break
    return queue
