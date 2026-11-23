from polytrack.track_verification import is_stationary_dl_track, is_verified


def test_verified_needs_a_confirmed_hit_and_enough_ratio():
    assert is_verified(True, 0.5, 100.0, 0.25, 6.0)
    assert not is_verified(False, 0.5, 100.0, 0.25, 6.0)
    assert not is_verified(True, 0.1, 100.0, 0.25, 6.0)
    assert not is_verified(True, None, 100.0, 0.25, 6.0)


def test_stationary_rule_fires_just_below_ratio_one():
    # B10: used to need a ratio of exactly 1.0.
    assert is_stationary_dl_track(0.95, 2.0, 6.0)
    assert not is_stationary_dl_track(0.95, 50.0, 6.0)
    assert not is_stationary_dl_track(0.5, 2.0, 6.0)
    assert not is_verified(True, 0.95, 2.0, 0.25, 6.0)


# --- audit A9: static tracks (spent flowers) are never verified -------------------

import pytest

from polytrack.track_verification import is_static_track, track_spread


def test_spread_is_the_90th_percentile_distance_from_the_median_position():
    assert track_spread([10.0] * 10, [10.0] * 10) == 0.0
    # 11 points one pixel apart: median at 5, distances 0,1,1,2,2,3,3,4,4,5,5, 90th percentile 5.0
    assert track_spread(list(range(11)), [0] * 11) == pytest.approx(5.0)
    # one stray point does not move it
    assert track_spread([0.0] * 20 + [500.0], [0.0] * 21) == 0.0
    assert track_spread([], []) is None
    assert track_spread([None, 4.0], [None, 4.0]) == 0.0      # missing positions are skipped


def test_static_track_needs_a_configured_limit_and_a_known_spread():
    assert is_static_track(2.0, 5.0)
    assert not is_static_track(5.0, 5.0)           # at the limit is not static
    assert not is_static_track(2.0, 0.0)           # rule off
    assert not is_static_track(None, 5.0)          # unknown is not static


def test_a_static_track_with_a_modest_dl_ratio_is_no_longer_verified():
    """The old rule needs a ratio of 0.9: a flower boxed on half its frames got through."""
    args = (True, 0.5, 2.0, 0.25, 6.0)
    assert is_verified(*args)                                   # old behaviour, rule off
    assert is_verified(*args, spread=2.0, min_spread=0.0)
    assert not is_verified(*args, spread=2.0, min_spread=5.0)
    assert is_verified(*args, spread=30.0, min_spread=5.0)      # a moving track is unaffected
