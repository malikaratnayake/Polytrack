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

from polytrack.track_verification import DEFAULT_SPREAD_WINDOW, is_static_track, track_spread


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


def test_windowed_spread_equals_the_whole_track_spread_for_a_short_track():
    xs, ys = list(range(11)), [0] * 11
    assert track_spread(xs, ys, window=11) == track_spread(xs, ys)
    assert track_spread(xs, ys, window=500) == track_spread(xs, ys)
    assert track_spread(xs, ys, window=0) == track_spread(xs, ys)


def test_a_long_track_that_sits_still_and_then_moves_is_not_static_when_windowed():
    """A bee feeding on one flower for 900 frames, then flying 40 px: the whole-track
    90th percentile is small (most points are at the median), a window that holds the
    move is not."""
    xs = [100.0] * 900 + [100.0 + 4 * i for i in range(10, 110)]
    ys = [100.0] * len(xs)
    whole = track_spread(xs, ys)
    assert whole < 12 <= track_spread(xs, ys, window=250)


def test_a_static_object_is_static_in_every_window():
    xs = [50.0 + (i % 3) for i in range(2000)]
    ys = [50.0 + (i % 2) for i in range(2000)]
    assert track_spread(xs, ys, window=250) < 2.0


def test_the_last_window_ends_at_the_last_position():
    """100 positions, window 90 (step 30): the only regular window is [0:90]. Movement in the
    last 12 positions is seen only because a final window ends at the last position."""
    xs = [0.0] * 88 + [float(40 * i) for i in range(1, 13)]
    ys = [0.0] * 100
    assert track_spread(xs[:90], ys[:90]) == 0.0
    assert track_spread(xs, ys, window=90) > 10


def test_the_default_window_is_positive():
    assert DEFAULT_SPREAD_WINDOW > 0
