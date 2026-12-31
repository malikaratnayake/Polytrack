"""Local activity, calm-cell release in wind mode, DL exemption from
the busy-scene bar, and the counters / birth log that let two runs be compared."""
import csv
import logging

import numpy as np
import pytest

from polytrack.insect_tracker import FGBG_Detector, InsectTracker
from test_new_track_persistence_gate import _make_recorder, _det, _track

FRAME = np.zeros((10, 10, 3), dtype=np.uint8)


# ---- recorder: activity bar -------------------------------------------------

def test_busy_scene_delays_dl_candidates_by_default(tmp_path):
    r = _make_recorder(tmp_path)
    assert r._required_hits("dl", 3.0) == 1 + round(2.0 * 3.0)


def test_dl_candidates_ignore_the_busy_scene_when_exempted(tmp_path):
    r = _make_recorder(tmp_path, new_track_activity_applies_to_dl=False)
    assert r._required_hits("dl", 3.0) == 1
    assert r._required_hits("fgbg", 3.0) == 2 + 6          # motion-only still faces it


def test_candidate_expiring_below_the_raised_bar_is_counted_as_lost_to_activity(tmp_path):
    r = _make_recorder(tmp_path)
    r._stage_new_candidates(_det(50, 50), nframe=1, mapped_frame_num=1, source="dl")
    # busy scene: needs 1 + 6 hits, has 1 (>= calm bar of 1); then it expires unseen
    assert r._graduate_pending_candidates(FRAME, 1, 1, scene_activity_scale=3.0) == []
    r._graduate_pending_candidates(FRAME, 20, 20, scene_activity_scale=3.0)
    assert r.track_stats["cand_expired_dl"] == 1
    assert r.track_stats["cand_lost_to_activity_bar_dl"] == 1


def test_candidate_that_never_reached_the_calm_bar_is_not_blamed_on_activity(tmp_path):
    r = _make_recorder(tmp_path)
    r._stage_new_candidates(_det(50, 50), nframe=1, mapped_frame_num=1, source="fgbg")   # 1 hit; calm bar is 2
    r._graduate_pending_candidates(FRAME, 20, 20, scene_activity_scale=1.0)
    assert r.track_stats["cand_expired_fgbg"] == 1
    assert r.track_stats["cand_lost_to_activity_bar_fgbg"] == 0


def test_local_activity_lookup_replaces_the_frame_figure_for_motion_candidates(tmp_path):
    r = _make_recorder(tmp_path)
    r.activity_lookup = lambda x, y: 1.0 if x < 100 else 4.0
    near = {"source": "fgbg", "x": 20, "y": 20}
    far = {"source": "fgbg", "x": 150, "y": 20}
    assert r._candidate_activity(near, scene_activity_scale=4.0) == 1.0
    assert r._candidate_activity(far, scene_activity_scale=1.0) == 4.0
    assert r._candidate_activity({"source": "dl", "x": 150, "y": 20}, 2.0) == 2.0   # DL keeps the frame figure


def test_a_gust_in_one_cell_does_not_stop_a_track_starting_elsewhere(tmp_path):
    r = _make_recorder(tmp_path)
    r.activity_lookup = lambda x, y: 4.0 if x > 100 else 1.0
    r._stage_new_candidates(_det(20, 20), nframe=1, mapped_frame_num=1, source="fgbg")
    r._stage_new_candidates(_det(20, 20), nframe=2, mapped_frame_num=2, source="fgbg")
    r._stage_new_candidates(_det(150, 150), nframe=1, mapped_frame_num=1, source="fgbg")
    r._stage_new_candidates(_det(150, 150), nframe=2, mapped_frame_num=2, source="fgbg")
    out = r._graduate_pending_candidates(FRAME, 2, 2, scene_activity_scale=4.0)
    assert len(out) == 1 and (out[0][2], out[0][3]) == (20, 20)


# ---- recorder: counters and birth log --------------------------------------

def test_suppressed_candidates_are_counted_and_scale_only_ones_separated(tmp_path):
    r = _make_recorder(tmp_path, new_track_suppress_scale=1.25)
    _track(r, 1, 100, 100, area=1000)
    r._stage_new_candidates(_det(103, 100), nframe=2, mapped_frame_num=2, source="fgbg")   # inside 5 px: the fixed radius alone also drops it
    r._stage_new_candidates(_det(140, 100), nframe=2, mapped_frame_num=2, source="fgbg")   # only the widened radius catches it
    assert r.track_stats["cand_suppressed_fgbg"] == 2
    assert r.track_stats["cand_suppressed_fgbg_by_suppress_scale"] == 1


def test_reversal_rejection_is_counted(tmp_path):
    r = _make_recorder(tmp_path, new_track_reversal_max=0.5, new_track_min_hits_fgbg=1)
    r._stage_new_candidates(_det(50, 50), nframe=1, mapped_frame_num=1, source="fgbg")
    cand = next(iter(r.pending_candidates.values()))
    r._reverses_too_often = lambda c: True
    r._graduate_pending_candidates(FRAME, 1, 1, 1.0)
    assert r.track_stats["cand_rejected_reversal_fgbg"] == 1
    assert cand is not None


def test_new_track_is_logged_with_sightings_and_activity(tmp_path):
    r = _make_recorder(tmp_path, new_track_min_hits_dl=2)
    r._stage_new_candidates(_det(50, 50), nframe=5, mapped_frame_num=5, source="dl")
    r._stage_new_candidates(_det(51, 50), nframe=6, mapped_frame_num=6, source="dl")
    assert len(r._graduate_pending_candidates(FRAME, 6, 6, scene_activity_scale=1.0)) == 1
    assert r.track_stats["tracks_born_dl"] == 1
    assert r.track_stats["tracks_born_dl_after_extra_hits"] == 0
    files = list(tmp_path.glob("*_track_birth.csv"))
    assert len(files) == 1
    rows = list(csv.DictReader(open(files[0], encoding="utf-8")))
    assert rows[0]["source"] == "dl" and rows[0]["sightings_base"] == "2" and rows[0]["sightings"] == "2"
    assert float(rows[0]["activity_frame"]) == 1.0


def test_track_born_after_extra_hits_is_counted(tmp_path):
    r = _make_recorder(tmp_path, new_track_min_hits_fgbg=1, new_track_activity_hit_growth=3.0)
    for n in (1, 2, 3, 4):
        r._stage_new_candidates(_det(50 + n, 50), nframe=n, mapped_frame_num=n, source="fgbg")
    assert len(r._graduate_pending_candidates(FRAME, 4, 4, scene_activity_scale=2.0)) == 1   # needs 1 + 3
    assert r.track_stats["tracks_born_fgbg_after_extra_hits"] == 1


def test_settings_snapshot_reports_the_optional_rules(tmp_path):
    r = _make_recorder(tmp_path, new_track_suppress_scale=1.25, new_track_activity_applies_to_dl=False)
    snap = r.settings_snapshot()
    assert snap["new_track_suppress_scale"] == 1.25
    assert snap["new_track_activity_applies_to_dl"] is False
    assert snap["local_activity"] is False


# ---- tracker: per-cell activity and wind-local release ---------------------

def _bare_fgbg(**kw):
    f = FGBG_Detector.__new__(FGBG_Detector)
    f.activity_ema = None
    f.activity_ema_alpha = 0.1
    f.activity_gain = 40.0
    f.activity_scale_cap = 4.0
    f.activity_scale = 1.0
    f.last_activity_ratio = 0.0
    f.wind_dispersion_grid = 4
    f.wind_local_cell_blobs = 3
    f._frame_hw = (400, 400)
    for k, v in kw.items():
        setattr(f, k, v)
    return f


def _mask_with_patch(x0, y0, x1, y1, size=400):
    m = np.zeros((size, size), dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


def test_a_gust_in_one_corner_raises_only_that_cells_scale():
    f = _bare_fgbg(local_activity=True)
    f._update_activity_estimate(_mask_with_patch(0, 0, 0, 0))
    f._update_activity_estimate(_mask_with_patch(0, 0, 100, 100))        # top-left cell fully active
    assert f.activity_scale_at(50, 50) == pytest.approx(4.0)
    assert f.activity_scale_at(350, 350) == pytest.approx(1.0)


def test_local_activity_off_leaves_cell_estimates_unset():
    f = _bare_fgbg(local_activity=False)
    f._update_activity_estimate(_mask_with_patch(0, 0, 0, 0))
    f._update_activity_estimate(_mask_with_patch(0, 0, 100, 100))
    assert f.activity_cell_scale is None
    assert f.activity_scale_at(50, 50) == f.activity_scale


def test_calm_cell_blobs_keeps_blobs_away_from_windy_patches():
    f = _bare_fgbg(wind_local=True)
    windy = [[50 + i, 50 + i, 100, 0, 0] for i in range(4)]             # 4 blobs in the top-left cell
    calm = [[350, 350, 100, 0, 0]]
    beside = [[150, 50, 100, 0, 0]]                                      # neighbouring cell: held back
    out = f.calm_cell_blobs(np.array(windy + beside + calm, dtype=float), 400, 400)
    assert out.tolist() == [[350.0, 350.0, 100.0, 0.0, 0.0]]


def test_calm_cell_blobs_with_no_windy_cell_keeps_everything():
    f = _bare_fgbg(wind_local=True)
    blobs = np.array([[50, 50, 100, 0, 0], [350, 350, 100, 0, 0]], dtype=float)
    assert len(f.calm_cell_blobs(blobs, 400, 400)) == 2


# ---- tracker: wind logging ----------------------------------------------------

def _bare_tracker():
    t = InsectTracker.__new__(InsectTracker)
    return t


def test_wind_mode_logs_one_line_per_episode_not_per_frame(caplog):
    t = _bare_tracker()
    with caplog.at_level(logging.INFO):
        for n, windy in enumerate([False, True, True, True, False, True, False]):
            t._log_wind_transition(n, windy, blobs=9, tracks=1)
    msgs = [m for m in caplog.messages if m.startswith("Wind mode")]
    assert len(msgs) == 4                                                # ON, OFF, ON, OFF
    assert "OFF at frame 4 after 3 frames" in msgs[1]
    assert t.run_stats["wind_episodes"] == 2
    assert t.run_stats["wind_longest_episode_frames"] == 3


def test_bump_stat_accepts_an_amount():
    t = _bare_tracker()
    t._bump_stat("wind_local_blobs_released", 5)
    t._bump_stat("wind_local_blobs_released", 2)
    assert t.run_stats["wind_local_blobs_released"] == 7
