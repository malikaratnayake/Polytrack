"""
track_verification.py
=====================
The single definition of a "verified" track, shared by the live recorder and
the offline stitcher (report B5: before this module the recorder, the
stitcher and the validation overlay each used a different rule).

A track is verified when
  1. it has at least one confirmed DL hit,
  2. the share of its detected frames that came from DL is at least the
     configured ratio threshold, and
  3. it is not a "stationary, almost fully DL" track - a flower, leaf or
     other static object the detector keeps finding (report B10: the
     old rule fired only at a ratio of exactly 1.0, so one FGBG frame
     defeated it), and
  4. when a minimum spread is configured, it is not a track that stayed
     inside a few pixels of one spot whatever its ratio (audit A9: spent
     blueberry flowers the detector keeps boxing at ratios of 0.3-0.8, which
     the ratio-based rule in 3 never catches).
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

# A track counts as "almost fully DL" for the stationary rule at or above
# this ratio. Was exactly 1.0 before v6.0.
STATIONARY_RATIO_FLOOR = 0.9


def is_stationary_dl_track(dl_confirmed_ratio: float | None,
                           displacement: float | None,
                           max_displacement: float,
                           ratio_floor: float = STATIONARY_RATIO_FLOOR) -> bool:
    if dl_confirmed_ratio is None or displacement is None:
        return False
    return float(dl_confirmed_ratio) >= ratio_floor and float(displacement) < float(max_displacement)


SPREAD_PERCENTILE = 90.0


def track_spread(xs: Iterable[float], ys: Iterable[float]) -> float | None:
    """How far a track strays from its own centre: the 90th percentile of the
    distance of its positions from their median position, in pixels. Unlike
    start-to-end displacement it does not depend on where the track began or
    ended, and a few outliers do not move it. None for a track with no
    position."""
    x = np.asarray([v for v in xs if v is not None], dtype=float)
    y = np.asarray([v for v in ys if v is not None], dtype=float)
    n = min(len(x), len(y))
    if n == 0:
        return None
    x, y = x[:n], y[:n]
    return float(np.percentile(np.hypot(x - np.median(x), y - np.median(y)), SPREAD_PERCENTILE))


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
