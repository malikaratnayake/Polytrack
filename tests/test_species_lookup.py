from polytrack.insect_tracker import InsectTracker


def _tracker(**kw):
    t = InsectTracker.__new__(InsectTracker)
    for k, v in kw.items():
        setattr(t, k, v)
    return t


def test_species_comes_from_shared_map_not_first_digit():
    t = _tracker(track_species={1000012345: 10, 200001: 0})
    assert t._species_from_track_id(1000012345) == 10   # 11th class
    assert t._species_from_track_id(200001) == 0        # digit would say 1


def test_species_falls_back_to_first_digit():
    t = _tracker(track_species={})
    assert t._species_from_track_id(300045) == 2
