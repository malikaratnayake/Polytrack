from types import SimpleNamespace

import numpy as np
import pytest

from polytrack.insect_recorder import Recorder


def _make_recorder(tmp_path, **insect_overrides) -> Recorder:
    insect_config = SimpleNamespace(
        edge_analysis=SimpleNamespace(
            edge_pixels=40,
            max_edge_occlusions=32,
            continious_analysis=False,
            compressed_video_time_jump=100,
        ),
        max_occlusions=60,
        max_occlusions_on_flower=150,
        labels=["bee"],
        min_track_length=1,
        spatial_filtering=SimpleNamespace(
            use_include_zone=False,
            use_exclude_zone=False,
            include_zone_coord=[0, 0, 0, 0],
            exclude_zone_coord=[0, 0, 0, 0],
        ),
        new_track_distance_thresh=5,
        record_yolo_bbox=False,
        **insect_overrides,
    )
    output_config = SimpleNamespace(
        resolution=[100, 100],
        show=False,
        save=False,
        codec="mp4v",
        compressed_time_as_filename=False,
        save_insect_snapshots=False,
        log_level="INFO",
    )
    source_config = SimpleNamespace(compressed_video=False)
    directory_config = SimpleNamespace(source="fake_source.mp4", output=str(tmp_path))

    recorder = Recorder(
        output_config=output_config,
        insect_config=insect_config,
        source_config=source_config,
        flower_config=None,
        video_resolution=[200, 200],
        framerate=30,
        directory_config=directory_config,
    )
    recorder.active_tracks = []
    recorder.missing_tracks = []
    return recorder


def _det(x, y, area=100, species=0, conf=0.9):
    return np.array([[x, y, area, species, conf]])


def test_single_dl_sighting_graduates_immediately_at_default_hits(tmp_path):
    # new_track_min_hits_dl defaults to 1: DL detections already passed the
    # model's own confidence gate, so one sighting is enough.
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path)

    recorder._stage_new_candidates(_det(50, 50), nframe=1, mapped_frame_num=1, source="dl")
    graduated = recorder._graduate_pending_candidates(frame, nframe=1, mapped_frame_num=1, scene_activity_scale=1.0)

    assert len(graduated) == 1
    assert len(recorder.pending_candidates) == 0


def test_fgbg_only_sighting_requires_default_two_hits(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path)

    recorder._stage_new_candidates(_det(50, 50), nframe=1, mapped_frame_num=1, source="fgbg")
    graduated = recorder._graduate_pending_candidates(frame, nframe=1, mapped_frame_num=1, scene_activity_scale=1.0)
    assert graduated == []
    assert len(recorder.pending_candidates) == 1

    # Second sighting near the same spot matches the pending candidate and
    # pushes it over the default requirement of 2 hits.
    recorder._stage_new_candidates(_det(51, 51), nframe=2, mapped_frame_num=2, source="fgbg")
    graduated = recorder._graduate_pending_candidates(frame, nframe=2, mapped_frame_num=2, scene_activity_scale=1.0)

    assert len(graduated) == 1
    assert len(recorder.pending_candidates) == 0


def test_fgbg_new_tracks_can_be_disabled(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path, allow_fgbg_new_tracks=False, new_track_pending_expiry_frames=1)

    recorder.record_track(
        frame=frame,
        nframe=1,
        mapped_frame_num=1,
        fgbg_associated_detections=np.zeros((0, 8)),
        dl_associated_detections=np.zeros((0, 8)),
        missing_insects=np.array([]),
        new_insects=np.zeros((0, 7)),
        new_insects_fgbg=_det(50, 50),
        low_conf_associated_detections=np.zeros((0, 8)),
    )

    assert len(recorder.pending_candidates) == 1
    assert len(recorder.insect_tracks) == 0

    recorder.record_track(
        frame=frame,
        nframe=3,
        mapped_frame_num=3,
        fgbg_associated_detections=np.zeros((0, 8)),
        dl_associated_detections=np.zeros((0, 8)),
        missing_insects=np.array([]),
        new_insects=np.zeros((0, 7)),
        new_insects_fgbg=np.zeros((0, 5)),
        low_conf_associated_detections=np.zeros((0, 8)),
    )

    assert len(recorder.pending_candidates) == 0
    assert len(recorder.insect_tracks) == 0


def test_disabled_fgbg_candidate_can_graduate_after_dl_upgrade_with_history(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(
        tmp_path,
        allow_fgbg_new_tracks=False,
        new_track_min_hits_dl=2,
        new_track_pending_match_distance=80,
    )

    recorder.record_track(
        frame=frame,
        nframe=10,
        mapped_frame_num=10,
        fgbg_associated_detections=np.zeros((0, 8)),
        dl_associated_detections=np.zeros((0, 8)),
        missing_insects=np.array([]),
        new_insects=np.zeros((0, 7)),
        new_insects_fgbg=_det(50, 50, conf=0.0),
        low_conf_associated_detections=np.zeros((0, 8)),
    )
    recorder.record_track(
        frame=frame,
        nframe=11,
        mapped_frame_num=11,
        fgbg_associated_detections=np.zeros((0, 8)),
        dl_associated_detections=np.zeros((0, 8)),
        missing_insects=np.array([]),
        new_insects=_det(55, 55, conf=0.8),
        new_insects_fgbg=np.zeros((0, 5)),
        low_conf_associated_detections=np.zeros((0, 8)),
    )
    assert len(recorder.pending_candidates) == 1
    assert len(recorder.insect_tracks) == 0

    recorder.record_track(
        frame=frame,
        nframe=12,
        mapped_frame_num=12,
        fgbg_associated_detections=np.zeros((0, 8)),
        dl_associated_detections=np.zeros((0, 8)),
        missing_insects=np.array([]),
        new_insects=_det(56, 56, conf=0.8),
        new_insects_fgbg=np.zeros((0, 5)),
        low_conf_associated_detections=np.zeros((0, 8)),
    )

    assert len(recorder.pending_candidates) == 0
    assert len(recorder.insect_tracks) == 1
    records = recorder.insect_tracks[0][3]
    assert [record[0] for record in records] == [10, 11, 12]
    assert [record[5] for record in records] == ["fgbg", "dl", "dl"]


def test_old_fgbg_candidate_cannot_graduate_from_one_dl_upgrade(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(
        tmp_path,
        allow_fgbg_new_tracks=False,
        new_track_min_hits_dl=2,
        new_track_pending_match_distance=80,
    )

    recorder._stage_new_candidates(_det(50, 50, conf=0.0), nframe=1, mapped_frame_num=1, source="fgbg")
    recorder._stage_new_candidates(_det(51, 51, conf=0.0), nframe=2, mapped_frame_num=2, source="fgbg")
    recorder._stage_new_candidates(_det(52, 52, conf=0.0), nframe=3, mapped_frame_num=3, source="fgbg")
    recorder._stage_new_candidates(_det(53, 53, conf=0.8), nframe=4, mapped_frame_num=4, source="dl")

    graduated = recorder._graduate_pending_candidates(frame, nframe=4, mapped_frame_num=4, scene_activity_scale=1.0)

    assert graduated == []
    candidate = next(iter(recorder.pending_candidates.values()))
    assert candidate["hits"] == 4
    assert candidate["fgbg_hits"] == 3
    assert candidate["dl_hits"] == 1


def test_stale_pending_candidate_expires_even_if_refreshed(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(
        tmp_path,
        allow_fgbg_new_tracks=False,
        new_track_pending_match_distance=80,
        new_track_pending_expiry_frames=5,
        new_track_pending_max_age_frames=3,
    )

    for nframe in range(1, 5):
        recorder._stage_new_candidates(_det(50, 50, conf=0.0), nframe=nframe, mapped_frame_num=nframe, source="fgbg")

    graduated = recorder._graduate_pending_candidates(frame, nframe=5, mapped_frame_num=5, scene_activity_scale=1.0)

    assert graduated == []
    assert len(recorder.pending_candidates) == 0


def test_single_frame_fgbg_blip_never_becomes_a_track(tmp_path):
    """
    This is the actual false-positive suppression mechanism: a candidate
    that is only ever seen once (a single-frame wind-blown leaf/shadow)
    must expire without ever producing a track.
    """
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path, new_track_pending_expiry_frames=2)

    recorder._stage_new_candidates(_det(50, 50), nframe=1, mapped_frame_num=1, source="fgbg")
    graduated = recorder._graduate_pending_candidates(frame, nframe=1, mapped_frame_num=1, scene_activity_scale=1.0)
    assert graduated == []

    # No further sighting arrives; simulate frames passing until the
    # pending candidate's expiry window elapses.
    for nframe in (2, 3, 4):
        graduated = recorder._graduate_pending_candidates(frame, nframe=nframe, mapped_frame_num=nframe, scene_activity_scale=1.0)
        assert graduated == []

    assert len(recorder.pending_candidates) == 0
    assert len(recorder.insect_tracks) == 0


def test_required_hits_scale_with_scene_activity(tmp_path):
    recorder = _make_recorder(tmp_path, new_track_activity_hit_growth=3.0)

    assert recorder._required_hits("fgbg", scene_activity_scale=1.0) == recorder.new_track_min_hits_fgbg
    # activity_scale of 2.0 -> +1.0 activity units above calm -> +3 hits
    assert recorder._required_hits("fgbg", scene_activity_scale=2.0) == recorder.new_track_min_hits_fgbg + 3
    # DL candidates scale from their own (lower) base, same growth term
    assert recorder._required_hits("dl", scene_activity_scale=2.0) == recorder.new_track_min_hits_dl + 3


def test_higher_activity_delays_fgbg_graduation(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path, new_track_activity_hit_growth=3.0)

    recorder._stage_new_candidates(_det(50, 50), nframe=1, mapped_frame_num=1, source="fgbg")
    # Under high activity (scale=2.0), default fgbg base (2) + 3 = 5 hits
    # required - the default-case 2 hits from test_fgbg_only_sighting is
    # not enough here.
    recorder._stage_new_candidates(_det(51, 51), nframe=2, mapped_frame_num=2, source="fgbg")
    graduated = recorder._graduate_pending_candidates(frame, nframe=2, mapped_frame_num=2, scene_activity_scale=2.0)

    assert graduated == []
    assert len(recorder.pending_candidates) == 1


def test_dl_sighting_upgrades_a_pending_fgbg_candidate(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path)

    recorder._stage_new_candidates(_det(50, 50, species=0), nframe=1, mapped_frame_num=1, source="fgbg")
    assert len(recorder.pending_candidates) == 1
    candidate = next(iter(recorder.pending_candidates.values()))
    assert candidate["source"] == "fgbg"

    # A DL sighting of the same physical location is stronger evidence and
    # should upgrade (not duplicate) the pending candidate.
    recorder._stage_new_candidates(_det(51, 51, species=0), nframe=1, mapped_frame_num=1, source="dl")

    assert len(recorder.pending_candidates) == 1
    candidate = next(iter(recorder.pending_candidates.values()))
    assert candidate["source"] == "dl"
    assert candidate["hits"] == 1
    assert len(candidate["history"]) == 1
    assert candidate["history"][0]["source"] == "dl"

    # Now bearing the DL requirement (1 hit, already met) -> graduates.
    graduated = recorder._graduate_pending_candidates(frame, nframe=1, mapped_frame_num=1, scene_activity_scale=1.0)
    assert len(graduated) == 1


def test_candidate_history_is_backfilled_on_graduation(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path, new_track_min_hits_dl=2, new_track_pending_match_distance=10)

    recorder._stage_new_candidates(_det(50, 50, species=0, conf=0.7), nframe=10, mapped_frame_num=110, source="dl")
    recorder._stage_new_candidates(_det(54, 54, species=0, conf=0.8), nframe=11, mapped_frame_num=111, source="dl")
    graduated = recorder._graduate_pending_candidates(frame, nframe=11, mapped_frame_num=111, scene_activity_scale=1.0)

    assert len(graduated) == 1
    records = recorder.insect_tracks[0][3]
    assert [record[0] for record in records] == [110, 111]
    assert [record[1:3] for record in records] == [[50, 50], [54, 54]]


def test_candidate_near_active_track_is_dropped_at_staging(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path)

    # Seed an active track directly (bypassing the gate) to simulate an
    # already-confirmed insect at (50, 50).
    recorder.insect_tracks.append([12345, 1, "bee", [[1, 50, 50, None, 100, "dl", 0.9]]])
    recorder.track_index[12345] = 0
    recorder.active_tracks = [12345]

    recorder._stage_new_candidates(_det(52, 52), nframe=1, mapped_frame_num=1, source="fgbg")

    assert len(recorder.pending_candidates) == 0


def test_pending_match_distance_defaults_to_jump_distance_not_new_track_distance_thresh(tmp_path):
    """
    Regression test: new_track_pending_match_distance used to default to
    new_track_distance_thresh (a tight duplicate-suppression radius, e.g.
    5px), which meant a genuinely moving insect could outrun its own
    pending candidate before ever accumulating enough hits to graduate.
    It should default to the DL jump_distance budget instead.
    """
    recorder = _make_recorder(tmp_path, jump_distance=[50, 50])
    assert recorder.new_track_pending_match_distance == 50.0
    assert recorder.new_track_pending_match_distance != recorder.new_track_distance_thresh


def test_moving_candidate_still_matches_across_frames(tmp_path):
    """
    A candidate moving ~30px/frame (well beyond the old 5px default) must
    still be matched to its own pending candidate on successive frames,
    or it can never accumulate the hits required to graduate.
    """
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path, jump_distance=[50, 50], new_track_min_hits_fgbg=3)

    recorder._stage_new_candidates(_det(50, 50), nframe=1, mapped_frame_num=1, source="fgbg")
    assert len(recorder.pending_candidates) == 1

    recorder._stage_new_candidates(_det(80, 50), nframe=2, mapped_frame_num=2, source="fgbg")
    candidate = next(iter(recorder.pending_candidates.values()))
    assert candidate["hits"] == 2  # matched, not treated as a second new candidate

    recorder._stage_new_candidates(_det(110, 50), nframe=3, mapped_frame_num=3, source="fgbg")
    graduated = recorder._graduate_pending_candidates(frame, nframe=3, mapped_frame_num=3, scene_activity_scale=1.0)
    assert len(graduated) == 1
    assert len(recorder.pending_candidates) == 0


def test_stationary_debris_does_not_benefit_from_speed_widening(tmp_path):
    """
    A candidate that never moves keeps a zero speed term, so the gate
    stays at the (still generous) base distance rather than growing
    without bound - speed widening only helps candidates that are
    actually moving.
    """
    recorder = _make_recorder(tmp_path, jump_distance=[50, 50])
    candidate = {"x": 0.0, "y": 0.0, "speed": 0.0}
    assert recorder._pending_gate(candidate) == recorder.new_track_pending_match_distance


def test_pending_match_distance_explicit_override_still_respected(tmp_path):
    recorder = _make_recorder(
        tmp_path, jump_distance=[50, 50], new_track_pending_match_distance=12.0
    )
    assert recorder.new_track_pending_match_distance == 12.0


def test_candidate_near_track_that_appeared_during_pending_is_dropped_at_graduation(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path)

    recorder._stage_new_candidates(_det(50, 50), nframe=1, mapped_frame_num=1, source="dl")
    assert len(recorder.pending_candidates) == 1

    # A real track appears at the same spot before this candidate graduates
    # (e.g. matched in by the main association pipeline on frame 2).
    recorder.insect_tracks.append([99999, 1, "bee", [[2, 50, 50, None, 100, "dl", 0.9]]])
    recorder.track_index[99999] = 0
    recorder.active_tracks = [99999]

    graduated = recorder._graduate_pending_candidates(frame, nframe=1, mapped_frame_num=1, scene_activity_scale=1.0)

    assert graduated == []
    assert len(recorder.pending_candidates) == 0  # resolved (dropped), not left pending forever


def test_reversal_fraction_separates_a_swaying_blob_from_a_travelling_one():
    from polytrack.insect_recorder import Recorder
    sway = [(100 + (6 if i % 2 else 0), 50) for i in range(8)]            # back and forth
    flight = [(100 + 7 * i, 50 + 2 * i) for i in range(8)]                # steady heading
    assert Recorder.reversal_fraction(sway) == 1.0
    assert Recorder.reversal_fraction(flight) == 0.0
    assert Recorder.reversal_fraction(flight[:3]) is None                  # too short to judge
    assert Recorder.reversal_fraction([(5, 5)] * 8) is None                # sub-pixel jitter is not direction


def test_reversal_check_is_off_by_default_and_only_judges_fgbg_candidates():
    from polytrack.insect_recorder import Recorder
    r = Recorder.__new__(Recorder)
    hist = [{"x": 100 + (6 if i % 2 else 0), "y": 50} for i in range(8)]
    cand = {"source": "fgbg", "history": hist}
    r.new_track_reversal_max = 0.0
    assert r._reverses_too_often(cand) is False
    r.new_track_reversal_max = 0.5
    assert r._reverses_too_often(cand) is True
    assert r._reverses_too_often({"source": "dl", "history": hist}) is False


# ---- v6.1 item 1: size-scaled duplicate suppression ---------------------------------

def _track(recorder, track_id, x, y, area, missed=0):
    """A track with one detection at (x, y), then `missed` empty rows."""
    rows = [[1, x, y, None, area, "dl", 0.9]] + [[2 + i, None, None, None, None, None, None] for i in range(missed)]
    recorder.insect_tracks.append([track_id, 1, "bee", rows])
    recorder.track_index[track_id] = len(recorder.insect_tracks) - 1
    recorder.missing_counts[track_id] = missed
    (recorder.missing_tracks if missed else recorder.active_tracks).append(track_id)


def test_suppression_is_off_by_default(tmp_path):
    recorder = _make_recorder(tmp_path)
    _track(recorder, 1, 100, 100, area=1000)
    assert recorder._is_near_existing_track(130, 100) is False      # 30 px: outside the fixed 5 px
    assert recorder._is_near_existing_track(103, 100) is True


def test_suppress_scale_widens_the_radius_by_the_insects_size(tmp_path):
    recorder = _make_recorder(tmp_path, new_track_suppress_scale=1.25)
    _track(recorder, 1, 100, 100, area=1000)            # diameter ~35.7 px -> radius 5 + 44.6
    assert recorder._is_near_existing_track(140, 100) is True
    assert recorder._is_near_existing_track(160, 100) is False


def test_larger_insects_get_a_larger_radius(tmp_path):
    recorder = _make_recorder(tmp_path, new_track_suppress_scale=1.0)
    _track(recorder, 1, 100, 100, area=200)             # diameter ~16 px -> radius ~21
    assert recorder._is_near_existing_track(130, 100) is False
    recorder2 = _make_recorder(tmp_path, new_track_suppress_scale=1.0)
    _track(recorder2, 1, 100, 100, area=3000)           # diameter ~62 px -> radius ~67
    assert recorder2._is_near_existing_track(130, 100) is True


def test_a_track_that_missed_this_frame_still_blocks_a_duplicate(tmp_path):
    recorder = _make_recorder(tmp_path, new_track_suppress_scale=1.25)
    _track(recorder, 1, 100, 100, area=1000, missed=3)
    assert recorder._is_near_existing_track(130, 100) is True


def test_coasting_tracks_are_ignored_when_the_feature_is_off(tmp_path):
    recorder = _make_recorder(tmp_path)
    _track(recorder, 1, 100, 100, area=1000, missed=3)
    assert recorder._is_near_existing_track(101, 100) is False      # v6.0 behaviour preserved


def test_a_track_lost_for_a_long_time_stops_blocking(tmp_path):
    recorder = _make_recorder(tmp_path, new_track_suppress_scale=1.25)
    _track(recorder, 1, 100, 100, area=1000, missed=Recorder.SUPPRESS_MAX_MISSING_FRAMES + 1)
    assert recorder._is_near_existing_track(110, 100) is False


def test_a_missing_area_falls_back_to_the_fixed_radius(tmp_path):
    recorder = _make_recorder(tmp_path, new_track_suppress_scale=1.25)
    _track(recorder, 1, 100, 100, area=None)
    assert recorder._is_near_existing_track(130, 100) is False
    assert recorder._is_near_existing_track(103, 100) is True


def test_a_duplicate_blob_beside_a_tracked_insect_never_becomes_a_track(tmp_path):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    recorder = _make_recorder(tmp_path, new_track_suppress_scale=1.25, new_track_min_hits_fgbg=1)
    _track(recorder, 1, 100, 100, area=1000)
    recorder._stage_new_candidates(_det(145, 100, area=350), nframe=2, mapped_frame_num=2, source="fgbg")
    graduated = recorder._graduate_pending_candidates(frame, nframe=2, mapped_frame_num=2, scene_activity_scale=1.0)
    assert graduated == [] and len(recorder.pending_candidates) == 0
    # a blob well away from it still starts a track
    recorder._stage_new_candidates(_det(20, 20, area=350), nframe=2, mapped_frame_num=2, source="fgbg")
    assert len(recorder._graduate_pending_candidates(frame, nframe=2, mapped_frame_num=2, scene_activity_scale=1.0)) == 1
