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
