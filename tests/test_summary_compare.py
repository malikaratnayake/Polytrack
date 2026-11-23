import json

from polytrack.validation.summary_compare import aggregate, compare_roots, load_summaries


def _write(root, video, stats, flags=()):
    d = root / video
    d.mkdir(parents=True)
    (d / "run_summary.json").write_text(json.dumps({"stats": stats, "flags": list(flags)}))


def _run(tmp_path, name, scale, expired, lost):
    root = tmp_path / name
    for i in range(2):
        _write(root, f"v{i}", {"frames_processed": 1000, "wind_mode_frames": 100, "tracks_saved": 10,
                               "tracks_saved_verified": 5, "cand_expired_fgbg": expired,
                               "cand_lost_to_activity_bar_fgbg": lost,
                               "tracking_settings": {"new_track_suppress_scale": scale}})
    return str(root)


def test_counters_are_summed_across_videos(tmp_path):
    agg = aggregate(load_summaries(_run(tmp_path, "a", 0.0, 10, 4)))
    assert agg["videos"] == 2
    assert agg["totals"]["frames_processed"] == 2000
    assert agg["totals"]["cand_lost_to_activity_bar_fgbg"] == 8


def test_report_shows_rates_and_marks_differing_settings(tmp_path):
    a = _run(tmp_path, "v60", 0.0, 10, 4)
    b = _run(tmp_path, "v61", 1.25, 10, 1)
    text = compare_roots([a, b], ["v6.0", "v6.1"])
    assert "wind mode share of frames" in text and "0.100" in text
    line = next(l for l in text.splitlines() if l.startswith("new_track_suppress_scale"))
    assert "0.0" in line and "1.25" in line and "differs" in line
    lost = next(l for l in text.splitlines() if l.startswith("motion candidates lost to the activity bar"))
    assert "0.400" in lost and "0.100" in lost


def test_a_run_with_mixed_settings_is_warned_about(tmp_path):
    root = tmp_path / "r"
    _write(root, "v0", {"frames_processed": 10, "tracking_settings": {"x": 1}})
    _write(root, "v1", {"frames_processed": 10, "tracking_settings": {"x": 2}})
    assert aggregate(load_summaries(root))["videos_with_other_settings"] == 1
    assert "WARNING" in compare_roots([str(root)], ["r"])


def test_missing_counters_do_not_break_the_report(tmp_path):
    root = tmp_path / "old"
    _write(root, "v0", {"frames_processed": 100})        # a pre-v6.1 summary
    text = compare_roots([str(root)], ["old"])
    assert "videos" in text


def test_per_video_extremes_take_the_largest_not_the_sum():
    from polytrack.validation.summary_compare import aggregate
    a = {"stats": {"slowest_frame_seconds": 3.0, "slowest_frame_number": 50, "peak_rss_mb": 900.0,
                   "wind_longest_episode_frames": 10, "frames_processed": 100}}
    b = {"stats": {"slowest_frame_seconds": 9.0, "slowest_frame_number": 7, "peak_rss_mb": 800.0,
                   "wind_longest_episode_frames": 4, "frames_processed": 100}}
    t = aggregate([a, b])["totals"]
    assert t["slowest_frame_seconds"] == 9.0 and t["slowest_frame_number"] == 7
    assert t["peak_rss_mb"] == 900.0 and t["wind_longest_episode_frames"] == 10
    assert t["frames_processed"] == 200


def _provenance(code, config="cfg1", commit="abc123", dirty=False):
    return {"code_sha256": code, "config_settings_sha256": config, "git_commit": commit,
            "git_dirty": dirty, "polytrack_version": "6.1.0"}


def _write_with(root, video, extra):
    d = root / video
    d.mkdir(parents=True)
    (d / "run_summary.json").write_text(json.dumps({"stats": {"frames_processed": 10}, "flags": [], **extra}))


def test_a_batch_that_mixes_code_or_settings_is_called_out(tmp_path):
    root = tmp_path / "batch"
    _write_with(root, "v0", _provenance("aaaa"))
    _write_with(root, "v1", _provenance("aaaa"))
    _write_with(root, "v2", _provenance("bbbb", config="cfg2", dirty=True))
    agg = aggregate(load_summaries(root))
    assert agg["provenance"]["values"]["code_sha256"] == {"aaaa": 2, "bbbb": 1}
    assert agg["provenance"]["videos_dirty"] == 1
    text = compare_roots([str(root)], ["batch"])
    assert "mixes 2 code versions" in text and "aaaa x2" in text and "bbbb x1" in text
    assert "mixes 2 config settings" in text
    assert "1 video(s) in 'batch' ran on uncommitted code" in text


def test_a_consistent_batch_has_no_provenance_warning(tmp_path):
    root = tmp_path / "batch"
    for i in range(3):
        _write_with(root, f"v{i}", _provenance("aaaa"))
    text = compare_roots([str(root)], ["batch"])
    assert "distinct code versions" in text
    assert "WARNING" not in text


def test_summaries_without_provenance_fields_still_report(tmp_path):
    root = tmp_path / "old"
    _write(root, "v0", {"frames_processed": 100})
    agg = aggregate(load_summaries(root))
    assert agg["provenance"]["videos_dirty"] == 0 and agg["provenance"]["videos_unknown_commit"] == 0
    assert "videos with no git commit recorded" in compare_roots([str(root)], ["old"])
