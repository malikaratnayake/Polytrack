from types import SimpleNamespace

import numpy as np
import pytest

from polytrack.flower_recorder import FlowerRecorder


def _make_flower_recorder(tmp_path, **config_overrides) -> FlowerRecorder:
    config = SimpleNamespace(
        border_extension=2.5,
        detector_properties=SimpleNamespace(iou_threshold=0.95),
        **config_overrides,
    )
    directory_config = SimpleNamespace(output=str(tmp_path))
    return FlowerRecorder(
        config=config,
        directory_config=directory_config,
        video_resolution=(200, 200),
        framerate=10,  # fps=10 keeps seconds<->frames test math simple
    )


# ---------------------------------------------------------------------------
# Time-adaptive EMA flower-position smoothing
# ---------------------------------------------------------------------------

def test_first_detection_seeds_smoothed_position_exactly(tmp_path):
    fr = _make_flower_recorder(tmp_path)

    fr._update_smoothed_flower(0, 100.0, 200.0, 30.0, mapped_frame_num=10)

    s = fr.flower_smoothed[0]
    assert (s["x"], s["y"], s["radius"]) == (100.0, 200.0, 30.0)


def test_short_gap_barely_moves_smoothed_position(tmp_path):
    # half_life=60s @ fps=10 -> 600-frame half-life. A 1-frame gap should
    # nudge the smoothed position only a small fraction toward the new
    # detection, damping single-detection jitter.
    fr = _make_flower_recorder(tmp_path, flower_smoothing_half_life_seconds=60.0)
    fr._update_smoothed_flower(0, 100.0, 100.0, 20.0, mapped_frame_num=0)

    fr._update_smoothed_flower(0, 200.0, 100.0, 20.0, mapped_frame_num=1)  # moved 100px in 1 frame

    assert 100.0 < fr.flower_smoothed[0]["x"] < 105.0


def test_gap_equal_to_half_life_moves_position_halfway(tmp_path):
    fr = _make_flower_recorder(tmp_path, flower_smoothing_half_life_seconds=60.0)
    fr._update_smoothed_flower(0, 100.0, 100.0, 20.0, mapped_frame_num=0)

    fr._update_smoothed_flower(0, 200.0, 100.0, 20.0, mapped_frame_num=600)  # 60s later = 1 half-life

    assert fr.flower_smoothed[0]["x"] == pytest.approx(150.0, abs=1.0)


def test_very_long_gap_lets_new_detection_dominate(tmp_path):
    # A flower not re-checked in a very long time (large detection_interval,
    # or missed several cycles) should be trusted almost fully on the next
    # sighting, since that much elapsed time makes real drift at least as
    # likely as measurement noise.
    fr = _make_flower_recorder(tmp_path, flower_smoothing_half_life_seconds=60.0)
    fr._update_smoothed_flower(0, 100.0, 100.0, 20.0, mapped_frame_num=0)

    fr._update_smoothed_flower(0, 500.0, 100.0, 20.0, mapped_frame_num=60000)  # 100 half-lives later

    assert fr.flower_smoothed[0]["x"] == pytest.approx(500.0, abs=0.1)


def test_get_last_recorded_flower_positions_reads_smoothed_values(tmp_path):
    fr = _make_flower_recorder(tmp_path)
    fr.flower_tracks = [[0, 0, [[0, 100, 100, 20]]]]
    fr._update_smoothed_flower(0, 100.0, 100.0, 20.0, mapped_frame_num=0)
    fr._update_smoothed_flower(0, 300.0, 100.0, 20.0, mapped_frame_num=1)  # jitter, barely moves smoothed

    positions = fr.get_last_recorded_flower_positions()

    assert positions[0][0] == 0
    assert positions[0][1] != 300.0  # not the raw jittery detection
    assert positions[0][1] == pytest.approx(fr.flower_smoothed[0]["x"])


# ---------------------------------------------------------------------------
# Visit dwell-time + hysteresis state machine
# ---------------------------------------------------------------------------

def _step(fr, insect_tracks, insect_id, frame, x, y):
    insect_tracks[0][3].append([frame, x, y, None, 50, "dl", 0.9])
    fr.update_flower_visits(np.array([[insect_id, x, y]]), mapped_frame_num=frame, insect_tracks=insect_tracks)


def test_single_frame_jitter_inside_radius_never_gets_tagged(tmp_path):
    fr = _make_flower_recorder(tmp_path, visit_dwell_open_seconds=0.3, visit_dwell_close_seconds=0.5)
    assert fr.visit_open_threshold_frames == 3
    fr.last_recorded_flower_positions = [[7, 100, 100, 20]]
    insect_tracks = [[1, 1, "bee", []]]

    _step(fr, insect_tracks, 1, 0, 100, 100)   # 1 in-radius frame - below threshold of 3
    _step(fr, insect_tracks, 1, 1, 500, 500)   # leaves before confirming

    tags = [r[3] for r in insect_tracks[0][3]]
    assert tags == [None, None]


def test_sustained_dwell_confirms_and_backfills_the_visit_start(tmp_path):
    fr = _make_flower_recorder(tmp_path, visit_dwell_open_seconds=0.3, visit_dwell_close_seconds=0.5)
    assert fr.visit_open_threshold_frames == 3
    fr.last_recorded_flower_positions = [[7, 100, 100, 20]]
    insect_tracks = [[1, 1, "bee", []]]

    for frame in range(3):
        _step(fr, insect_tracks, 1, frame, 100, 100)

    # Confirmed on the 3rd frame; all 3 frames (including the ones recorded
    # before confirmation) are backfilled with the flower id - the visit's
    # recorded start is accurate, not delayed by the confirmation window.
    tags = [r[3] for r in insect_tracks[0][3]]
    assert tags == [7, 7, 7]


def test_opening_switches_candidate_immediately_when_unconfirmed(tmp_path):
    fr = _make_flower_recorder(tmp_path, visit_dwell_open_seconds=0.3, visit_dwell_close_seconds=0.5)
    fr.last_recorded_flower_positions = [[1, 0, 0, 20], [2, 500, 500, 20]]
    insect_tracks = [[1, 1, "bee", []]]

    _step(fr, insect_tracks, 1, 0, 0, 0)      # near flower 1 - starts opening
    _step(fr, insect_tracks, 1, 1, 500, 500)  # near flower 2 instead - not enough hysteresis yet, switches candidate

    state = fr.visit_state[1]
    assert state["status"] == "opening"
    assert state["candidate_flower"] == 2
    assert len(state["pending_records"]) == 1  # only the flower-2 sighting counts toward it


def test_hysteresis_bridges_brief_excursion_during_a_confirmed_visit(tmp_path):
    fr = _make_flower_recorder(tmp_path, visit_dwell_open_seconds=0.1, visit_dwell_close_seconds=0.3)
    assert fr.visit_open_threshold_frames == 1
    assert fr.visit_close_threshold_frames == 3
    fr.last_recorded_flower_positions = [[9, 100, 100, 20]]
    insect_tracks = [[1, 1, "bee", []]]

    _step(fr, insect_tracks, 1, 0, 100, 100)  # in -> confirmed immediately (open threshold 1)
    _step(fr, insect_tracks, 1, 1, 500, 500)  # brief excursion (1 of 3 needed to close)
    _step(fr, insect_tracks, 1, 2, 100, 100)  # back inside before closing

    tags = [r[3] for r in insect_tracks[0][3]]
    assert tags == [9, 9, 9]  # the excursion frame stayed bridged, not fragmented into a gap


def test_visit_closes_and_untags_the_bridge_once_close_threshold_is_reached(tmp_path):
    fr = _make_flower_recorder(tmp_path, visit_dwell_open_seconds=0.1, visit_dwell_close_seconds=0.3)
    assert fr.visit_close_threshold_frames == 3
    fr.last_recorded_flower_positions = [[9, 100, 100, 20]]
    insect_tracks = [[1, 1, "bee", []]]

    _step(fr, insect_tracks, 1, 0, 100, 100)  # in -> confirmed
    _step(fr, insect_tracks, 1, 1, 500, 500)  # out (1/3)
    _step(fr, insect_tracks, 1, 2, 500, 500)  # out (2/3)
    _step(fr, insect_tracks, 1, 3, 500, 500)  # out (3/3) -> genuinely ends

    tags = [r[3] for r in insect_tracks[0][3]]
    assert tags == [9, None, None, None]
    assert fr.visit_state[1]["status"] == "idle"


def test_dwell_zero_reproduces_old_single_frame_behaviour(tmp_path):
    fr = _make_flower_recorder(tmp_path, visit_dwell_open_seconds=0.0, visit_dwell_close_seconds=0.0)
    assert fr.visit_open_threshold_frames == 1
    assert fr.visit_close_threshold_frames == 1
    fr.last_recorded_flower_positions = [[4, 100, 100, 20]]
    insect_tracks = [[1, 1, "bee", []]]

    _step(fr, insect_tracks, 1, 0, 100, 100)  # instantly tagged
    _step(fr, insect_tracks, 1, 1, 500, 500)  # instantly untagged (no hysteresis)

    tags = [r[3] for r in insect_tracks[0][3]]
    assert tags == [4, None]
