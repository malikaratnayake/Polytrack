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
     defeated it).
"""

from __future__ import annotations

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


def is_verified(has_confirmed_dl_hit: bool,
                dl_confirmed_ratio: float | None,
                displacement: float | None,
                ratio_threshold: float,
                stationary_max_displacement: float) -> bool:
    return (
        bool(has_confirmed_dl_hit)
        and bool(dl_confirmed_ratio)
        and float(dl_confirmed_ratio) >= float(ratio_threshold)
        and not is_stationary_dl_track(dl_confirmed_ratio, displacement, stationary_max_displacement)
    )
