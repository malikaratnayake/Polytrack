"""The definition of a "verified" track, shared by the recorder and the stitcher.

A track is verified when
  1. it has at least one confirmed DL detection,
  2. the share of its detected frames that came from the DL detector is at
     least ``verified_confidence_ratio_threshold``,
  3. it is not a stationary track detected almost entirely by the DL
     detector (typically a flower, leaf or other static object), and
  4. when ``stationary_verified_min_spread`` is set, it moves more than that
     many pixels (over the whole track, or in every window of detections
     when ``stationary_verified_spread_window`` is set), whatever its DL
     ratio.

Tracks that fail are saved to ``unverified/`` instead of the main folder.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

# A track counts as "almost fully DL" for the stationary rule at or above
# this ratio, so a few FGBG frames do not exempt a static object.
STATIONARY_RATIO_FLOOR = 0.9


def is_stationary_dl_track(dl_confirmed_ratio: float | None,
                           displacement: float | None,
                           max_displacement: float,
                           ratio_floor: float = STATIONARY_RATIO_FLOOR) -> bool:
    if dl_confirmed_ratio is None or displacement is None:
        return False
    return float(dl_confirmed_ratio) >= ratio_floor and float(displacement) < float(max_displacement)


SPREAD_PERCENTILE = 90.0

# Window length (detected positions) used for the windowed spread when the
# spread column is written without a configured window, so the column can
# always be re-tuned afterwards.
DEFAULT_SPREAD_WINDOW = 250


def _spread_of(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.percentile(np.hypot(x - np.median(x), y - np.median(y)), SPREAD_PERCENTILE))


def track_spread(xs: Iterable[float], ys: Iterable[float], window: int = 0) -> float | None:
    """How far a track strays from its own centre: the 90th percentile of the
    distance of its positions from their median position, in pixels. Unlike
    start-to-end displacement it does not depend on where the track began or
    ended, and a few outliers do not move it. None for a track with no
    position.

    window > 0 gives the windowed spread: the largest such value over every
    window of that many consecutive positions (step window // 3, plus one
    window ending at the last position), or the whole-track value when the
    track has no more positions than the window. A bee that sits on a flower
    inside a long track makes the whole-track spread small, but some window
    of the track still contains it moving; a static object has a small spread
    in every window."""
    x = np.asarray([v for v in xs if v is not None], dtype=float)
    y = np.asarray([v for v in ys if v is not None], dtype=float)
    n = min(len(x), len(y))
    if n == 0:
        return None
    x, y = x[:n], y[:n]
    window = int(window or 0)
    if window <= 0 or n <= window:
        return _spread_of(x, y)
    step = max(1, window // 3)
    starts = set(range(0, n - window + 1, step))
    starts.add(n - window)
    return max(_spread_of(x[s:s + window], y[s:s + window]) for s in sorted(starts))


def is_static_track(spread: float | None, min_spread: float) -> bool:
    """True when a minimum spread is set (> 0) and the track never strayed that
    far from its centre. An unknown spread is not static."""
    return bool(min_spread) and float(min_spread) > 0 and spread is not None and float(spread) < float(min_spread)


def is_verified(has_confirmed_dl_hit: bool,
                dl_confirmed_ratio: float | None,
                displacement: float | None,
                ratio_threshold: float,
                stationary_max_displacement: float,
                spread: float | None = None,
                min_spread: float = 0.0) -> bool:
    return (
        bool(has_confirmed_dl_hit)
        and bool(dl_confirmed_ratio)
        and float(dl_confirmed_ratio) >= float(ratio_threshold)
        and not is_stationary_dl_track(dl_confirmed_ratio, displacement, stationary_max_displacement)
        and not is_static_track(spread, min_spread)
    )
