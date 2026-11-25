"""v6.1 smaller items: detector gating for unverified tracks, per-stage timing and slow-frame
watchdog, video preflight, lint notes, and the in-progress save log."""
import logging
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from polytrack.config.lint import lint
from polytrack.insect_tracker import InsectTracker
from polytrack.run_summary import health_flags
from polytrack.video_check import check_video, summarise
from test_new_track_persistence_gate import _make_recorder


# ---- detector gating ---------------------------------------------------------------

def _t(**kw):
    t = InsectTracker.__new__(InsectTracker)
    t.fgbg_detector = True
    t.det_cache = None
    t.dl_sweep_interval = None
    t.dl_unverified_interval = 1
    for k, v in kw.items():
        setattr(t, k, v)
    return t


def test_unverified_tracks_trigger_the_detector_every_frame_by_default():
    t = _t()
    assert all(t._dl_needed(n, False, True, False) for n in range(1, 8))


def test_interval_thins_detector_calls_for_unverified_tracks_alone():
    t = _t(dl_unverified_interval=3)
    ran = [n for n in range(1, 13) if t._dl_needed(n, False, True, False)]
    assert ran == [3, 6, 9, 12]
    assert t.run_stats["dl_skipped_unverified_only"] == 8


@pytest.mark.parametrize("fgbg_wants,wind", [(True, False), (False, True)])
def test_motion_events_and_wind_still_trigger_the_detector(fgbg_wants, wind):
    t = _t(dl_unverified_interval=5)
    assert t._dl_needed(1, fgbg_wants, True, wind)


def test_sweep_and_no_motion_detector_still_trigger_the_detector():
    assert _t(dl_unverified_interval=5, dl_sweep_interval=4)._dl_needed(8, False, True, False)
    assert _t(dl_unverified_interval=5, fgbg_detector=False)._dl_needed(1, False, False, False)


def test_nothing_to_do_means_no_detector_call():
    assert not _t()._dl_needed(1, False, False, False)


# ---- timing and watchdog ---------------------------------------------------------------

def _runner(limit=1.0, warmup=0):
    from polytrack.main import TracknRecord
    r = TracknRecord.__new__(TracknRecord)
    r.TrackInsects = SimpleNamespace(slow_frame_warn_seconds=limit)
    r.SLOW_FRAME_WARMUP = warmup
    return r


def test_stage_seconds_accumulate_and_slowest_frame_is_remembered():
    r = _runner()
    r._note_frame_timing(1, 0.01, 0.2, 0.05)
    r._note_frame_timing(2, 0.01, 0.4, 0.05)
    s = r.TrackInsects.run_stats
    assert s["seconds_track"] == pytest.approx(0.6)
    assert s["slowest_frame_number"] == 2 and s["slowest_frame_seconds"] == pytest.approx(0.46)
    assert "slow_frames" not in s


def test_a_slow_frame_is_warned_about_with_its_stage_breakdown(caplog):
    r = _runner(limit=1.0)
    with caplog.at_level(logging.WARNING):
        r._note_frame_timing(7, 0.1, 5.0, 0.2)
    assert any("Slow frame 7" in m and "tracker 5.0s" in m for m in caplog.messages)
    assert r.TrackInsects.run_stats["slow_frames"] == 1


def test_warm_up_frames_are_logged_but_not_counted_as_slow(caplog):
    """The first frames load the model and tune cuDNN: 77 s on frame 6 of the first site A video."""
    r = _runner(limit=1.0, warmup=3)
    with caplog.at_level(logging.WARNING):
        r._note_frame_timing(2, 0.1, 77.0, 0.2)
    s = r.TrackInsects.run_stats
    assert any("warm-up" in m for m in caplog.messages)
    assert "slow_frames" not in s and "slowest_frame_seconds" not in s
    assert s["warmup_seconds"] == pytest.approx(77.3)
    assert s["seconds_track"] == pytest.approx(77.0)           # the time is still accounted for


def test_a_stall_after_the_warm_up_is_still_counted():
    r = _runner(limit=1.0, warmup=2)
    r._note_frame_timing(1, 0.1, 5.0, 0.1)
    r._note_frame_timing(2, 0.1, 5.0, 0.1)
    r._note_frame_timing(3, 0.1, 5.0, 0.1)
    s = r.TrackInsects.run_stats
    assert s["slow_frames"] == 1 and s["slowest_frame_number"] == 3


def test_the_real_class_has_a_positive_warm_up():
    from polytrack.main import TracknRecord
    assert TracknRecord.SLOW_FRAME_WARMUP > 0


def test_watchdog_can_be_switched_off(caplog):
    r = _runner(limit=0.0)
    with caplog.at_level(logging.WARNING):
        r._note_frame_timing(1, 0.1, 500.0, 0.2)
    assert not caplog.messages


def test_summary_flags_slow_frames_and_video_problems():
    flags = health_flags({"frames_processed": 100, "tracks_saved": 1, "slow_frames": 2,
                          "slowest_frame_number": 40, "slowest_frame_seconds": 300.0,
                          "video_check": {"issues": ["frame 99 of 100 cannot be read: the file may be cut short"]}})
    assert any("very slow" in f and "frame 40" in f for f in flags)
    assert any(f.startswith("video:") for f in flags)


# ---- video check ---------------------------------------------------------------------------

def _write_video(path, n=20):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 10 % 255, dtype=np.uint8))
    w.release()


def test_a_good_video_passes(tmp_path):
    p = tmp_path / "ok.mp4"
    _write_video(p)
    r = check_video(p)
    assert r["ok"] and r["issues"] == [] and r["frames"] == 20 and (r["width"], r["height"]) == (64, 48)


def test_missing_empty_and_garbage_files_fail_with_a_reason(tmp_path):
    assert not check_video(tmp_path / "nope.mp4")["ok"]
    empty = tmp_path / "empty.mp4"; empty.write_bytes(b"")
    assert "empty" in check_video(empty)["issues"][0]
    junk = tmp_path / "junk.mp4"; junk.write_bytes(b"not a video" * 100)
    r = check_video(junk)
    assert not r["ok"] and r["issues"]


def test_summary_lists_each_video_and_counts(tmp_path):
    good = tmp_path / "ok.mp4"; _write_video(good)
    bad = tmp_path / "bad.mp4"; bad.write_bytes(b"x" * 50)
    text = summarise([check_video(good), check_video(bad)])
    assert "OK " in text and "FAIL" in text and "1 unreadable" in text


# ---- lint ------------------------------------------------------------------------------------

def _cfg(**dl):
    return {"insect_tracking": {"detectors": ["dl_detection"],
                                "detector_properties": {"dl_detection": dict(dl)}}}


def test_zero_nms_iou_gets_a_note_for_yolo_but_not_rfdetr():
    assert any("NMS" in m for _, p, m in lint(_cfg(iou_threshold=0, architecture="yolo")))
    assert not any("NMS" in m for _, p, m in lint(_cfg(iou_threshold=0, architecture="rfdetr")))
    assert not any("NMS" in m for _, p, m in lint(_cfg(iou_threshold=0.5, architecture="yolo")))


def test_lowconf_fill_without_the_detector_is_a_warning():
    cfg = {"insect_tracking": {"detectors": ["fgbg_detection"], "lowconf_fill": True}}
    assert any(lv == "warn" and p.endswith("lowconf_fill") for lv, p, _ in lint(cfg))


def test_missing_model_file_is_noted(tmp_path):
    found = lint(_cfg(model=str(tmp_path / "gone.pt")))
    assert any(p.endswith("dl_detection.model") and "does not exist" in m for _, p, m in found)


# ---- in-progress save log -----------------------------------------------------------------------

def test_in_progress_log_does_not_claim_a_too_short_track_was_saved(tmp_path, caplog):
    r = _make_recorder(tmp_path)
    r.min_track_length = 10
    r.insect_tracks.append([1, 1, "bee", [[1, 5, 5, None, 100, "fgbg", None]]])
    r.track_index[1] = 0
    with caplog.at_level(logging.INFO):
        r.save_inprogress_tracks(None)
    assert not any("saved" in m.lower() and "Insect track saved" in m for m in caplog.messages)
    assert not any("written at end of video" in m for m in caplog.messages)
