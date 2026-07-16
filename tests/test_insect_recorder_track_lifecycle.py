import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from insect_recorder import Recorder


def _make_recorder(tmp_path, min_track_length: int = 1) -> Recorder:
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
        min_track_length=min_track_length,
        spatial_filtering=SimpleNamespace(
            use_include_zone=False,
            use_exclude_zone=False,
            include_zone_coord=[0, 0, 0, 0],
            exclude_zone_coord=[0, 0, 0, 0],
        ),
        new_track_distance_thresh=5,
        record_yolo_bbox=False,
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
        video_resolution=[100, 100],
        framerate=30,
        directory_config=directory_config,
    )
    # Normally set at the top of record_track(); tests call record_new_insect
    # directly so it must be primed by hand.
    recorder.active_tracks = []
    recorder.missing_tracks = []
    return recorder


def _new_insect(recorder: Recorder, x=50, y=50) -> int:
    """
    record_new_insect() was replaced by a stage/graduate persistence gate
    (Batch C). new_track_min_hits_dl defaults to 1, so a single DL-sourced
    staging call graduates immediately - this helper drives exactly that
    path so existing lifecycle tests don't need to know about pending
    candidates at all.
    """
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = np.array([[x, y, 100, 0, 0.9]])
    recorder._stage_new_candidates(detections, nframe=1, mapped_frame_num=1, source="dl")
    recorded = recorder._graduate_pending_candidates(frame, nframe=1, mapped_frame_num=1, scene_activity_scale=1.0)
    assert len(recorded) == 1
    return recorded[0][0]


def _verification_info_rows(recorder: Recorder) -> list[dict]:
    matches = sorted(Path(recorder.output_directory).glob("*_verification_Info.csv"))
    if not matches:
        return []
    with open(matches[0], "r", newline="") as f:
        return list(csv.DictReader(f))


def test_find_track_position_uses_index_cache(tmp_path):
    recorder = _make_recorder(tmp_path)

    id_a = _new_insect(recorder, x=10, y=10)
    id_b = _new_insect(recorder, x=90, y=90)

    assert recorder.track_index[id_a] == 0
    assert recorder.track_index[id_b] == 1
    assert recorder._find_track_position(id_a) == 0
    assert recorder._find_track_position(id_b) == 1
    assert recorder._find_track_position(999999) is None


def test_save_track_is_idempotent_and_does_not_duplicate_csv_rows(tmp_path):
    recorder = _make_recorder(tmp_path, min_track_length=1)
    insect_id = _new_insect(recorder)

    position = recorder._find_track_position(insect_id)
    recorder.save_track(position)

    rows_after_first_save = _verification_info_rows(recorder)
    assert len(rows_after_first_save) == 1
    assert insect_id in recorder.saved_track_ids

    # Calling save_track again for the same (still-present, never-pruned)
    # track must not append a second row to verification_Info.csv.
    recorder.save_track(position)

    rows_after_second_save = _verification_info_rows(recorder)
    assert len(rows_after_second_save) == 1


def test_save_inprogress_tracks_skips_already_saved_tracks(tmp_path):
    recorder = _make_recorder(tmp_path, min_track_length=1)
    insect_id = _new_insect(recorder)

    position = recorder._find_track_position(insect_id)
    recorder.save_track(position)
    assert len(_verification_info_rows(recorder)) == 1

    # Simulates end-of-video save: predicted_position still references the
    # already-saved track (as it does when nothing evicted it earlier).
    recorder.save_inprogress_tracks(predicted_position=[[insect_id, 0, 0, 0, 0]])

    assert len(_verification_info_rows(recorder)) == 1


def test_dl_confirmed_ratio_written_to_verification_info(tmp_path):
    """
    dl_confirmed_ratio is the fraction of a track's detected frames whose
    method is "dl" rather than "fgbg" - a track built almost entirely from
    FGBG blobs with few DL hits is a stronger false-positive signal than
    track length alone.
    """
    recorder = _make_recorder(tmp_path, min_track_length=1)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    # First hit (from _new_insect) is already "dl"; add one more dl and two
    # fgbg hits so the ratio is a non-trivial 2/4 = 0.5.
    insect_tracks_records = recorder.insect_tracks[position][3]
    insect_tracks_records.append([2, 51, 51, None, 100, "dl", 0.9])
    insect_tracks_records.append([3, 52, 52, None, 100, "fgbg", None])
    insect_tracks_records.append([4, 53, 53, None, 100, "fgbg", None])

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert float(rows[0]["dl_confirmed_ratio"]) == 0.5


def test_dl_confirmed_ratio_blank_for_track_with_no_detected_frames(tmp_path):
    recorder = _make_recorder(tmp_path, min_track_length=1)
    assert recorder._dl_confirmed_ratio([[1, None, None, None, None, None, None]]) is None
