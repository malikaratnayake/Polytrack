from types import SimpleNamespace

import numpy as np
import pytest

from insect_recorder import Recorder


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
    assert candidate["hits"] == 2

    # Now bearing the DL requirement (1 hit, already met) -> graduates.
    graduated = recorder._graduate_pending_candidates(frame, nframe=1, mapped_frame_num=1, scene_activity_scale=1.0)
    assert len(graduated) == 1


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
