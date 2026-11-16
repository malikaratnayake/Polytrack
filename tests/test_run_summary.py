from polytrack.run_summary import health_flags


def test_flags_cover_the_obvious_failures():
    assert "no tracks were saved" in health_flags({"frames_processed": 100, "tracks_saved": 0})
    assert any("90%" in f for f in health_flags(
        {"frames_processed": 100, "tracks_saved": 1, "dl_calls": 95, "dl_enabled": True}))
    assert any("wind" in f for f in health_flags(
        {"frames_processed": 100, "tracks_saved": 1, "wind_mode_frames": 40}))
    assert health_flags({"frames_processed": 100, "tracks_saved": 2, "dl_calls": 10, "dl_enabled": True}) == []
