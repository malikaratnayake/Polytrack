import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from polytrack.insect_recorder import Recorder


def _make_recorder(tmp_path, min_track_length: int = 1, verified_confidence_ratio_threshold: float = 0.25) -> Recorder:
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
        verified_confidence_ratio_threshold=verified_confidence_ratio_threshold,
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


def test_dl_confirmed_ratio_counts_floor_cleared_low_confidence_hits(tmp_path):
    """
    dl_confirmed_ratio is dl / (dl + fgbg), where "dl" includes not just
    in-track "dl" records (which cleared detection_confidence) but also
    sub-threshold associations parked in low_confidence_hits that only
    cleared detection_confidence_floor. Those hits never become per-frame
    track records, so they must be added to both the numerator and the
    denominator - not just the numerator - to keep the ratio a true
    fraction of dl+fgbg evidence.
    """
    recorder = _make_recorder(tmp_path, min_track_length=1)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    # 1 fgbg detected frame, no full-confidence dl hits in-track.
    recorder.insect_tracks[position][3] = [[1, 50, 50, None, 100, "fgbg", None]]
    # 3 floor-cleared but sub-threshold DL associations for this track.
    recorder.record_low_confidence_detections(
        np.array([[insect_id, 0, 0, 0, 0, 0.06], [insect_id, 0, 0, 0, 0, 0.08], [insect_id, 0, 0, 0, 0, 0.1]])
    )

    insect_track = recorder.insect_tracks[position][3]
    # dl=3 (low-conf), fgbg=1 -> 3 / (3 + 1) = 0.75.
    assert recorder._dl_confirmed_ratio(insect_track, insect_id) == 0.75


def test_low_confidence_hits_alone_never_verify_a_track(tmp_path):
    """
    Regression test: low_confidence_hits accumulate against a track's
    Kalman-predicted position on every frame it's "unverified", including
    frames where the track is actually missing (no fgbg or dl detection at
    all) - see low_conf_associated_detections in insect_tracker.py. A
    long-missing track can therefore rack up far more low-conf hits than
    it has real detected frames, pushing dl_confirmed_ratio close to 1.0
    from noise alone. save_track must not call such a track verified
    without at least one hit that actually cleared detection_confidence.
    """
    recorder = _make_recorder(tmp_path, min_track_length=1, verified_confidence_ratio_threshold=0.1)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    recorder.dl_confirmed_tracks.discard(insect_id)
    recorder.insect_tracks[position][3] = [[1, 50, 50, None, 100, "fgbg", None]]
    recorder.record_low_confidence_detections(
        np.array([[insect_id, 0, 0, 0, 0, 0.06]] * 50)
    )

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    # dl=50 (low-conf only), fgbg=1 -> 50/51 ~ 0.98, well above the 0.1
    # threshold, but must still be unverified: zero full-confidence hits.
    assert float(rows[0]["dl_confirmed_ratio"]) > 0.9
    assert rows[0]["verification"] == "False"


def test_low_confidence_hits_can_tip_a_track_into_verified_given_one_full_hit(tmp_path):
    """Once a track has at least one full-confidence dl hit, floor-cleared
    low-confidence hits can still tip an otherwise-below-threshold ratio
    over the bar."""
    recorder = _make_recorder(tmp_path, min_track_length=1, verified_confidence_ratio_threshold=0.4)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    # 1 full-confidence dl + 4 fgbg = 5 detected, ratio without floor
    # inclusion would be 1/5 = 0.2 (< 0.4 threshold).
    recorder.insect_tracks[position][3] = [
        [1, 50, 50, None, 100, "dl", 0.9],
        [2, 51, 51, None, 100, "fgbg", None],
        [3, 52, 52, None, 100, "fgbg", None],
        [4, 53, 53, None, 100, "fgbg", None],
        [5, 54, 54, None, 100, "fgbg", None],
    ]
    recorder.record_low_confidence_detections(
        np.array([[insect_id, 0, 0, 0, 0, 0.06], [insect_id, 0, 0, 0, 0, 0.08], [insect_id, 0, 0, 0, 0, 0.1]])
    )

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    # dl=1+3=4 (full + low-conf), fgbg=4 -> 4/8 = 0.5 >= 0.4 threshold.
    assert float(rows[0]["dl_confirmed_ratio"]) == 0.5
    assert rows[0]["verification"] == "True"


def test_confidence_mean_is_mean_not_running_max_for_low_confidence_track(tmp_path):
    """
    Regression test for the switch from a running max to real aggregates:
    an unconfirmed track whose sub-threshold DL associations are
    [0.2, 0.4, 0.9] must keep reporting confidence (max) == 0.9 for
    back-compat, but confidence_mean must be the mean (0.5), not the max.
    """
    recorder = _make_recorder(tmp_path, min_track_length=1)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    # _new_insect graduates via a "dl" hit, which auto-confirms fgbg-sourced
    # tracks only (see save_track's union comment) - force this track back
    # to "unconfirmed" and replace the graduation-time "dl" record with a
    # plain fgbg one (keeps detected_positions >= min_track_length without
    # contributing to conf_values) so confidence_mean reflects only the
    # record_low_confidence_detections values below.
    recorder.dl_confirmed_tracks.discard(insect_id)
    recorder.insect_tracks[position][3] = [[1, 50, 50, None, 100, "fgbg", None]]

    recorder.record_low_confidence_detections(
        np.array([[insect_id, 0, 0, 0, 0, 0.2], [insect_id, 0, 0, 0, 0, 0.4], [insect_id, 0, 0, 0, 0, 0.9]])
    )

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert float(rows[0]["confidence"]) == 0.9
    assert float(rows[0]["confidence_mean"]) == 0.5
    assert float(rows[0]["confidence_median"]) == 0.4
    assert int(rows[0]["dl_detection_count"]) == 3


def test_dl_sourced_track_is_verified_by_confidence_ratio_not_origin(tmp_path):
    """
    verified is decided purely by dl_confirmed_ratio (fraction of detected
    frames that are DL) against verified_confidence_ratio_threshold - it no
    longer matters whether the track originated from FGBG or DL. A track
    can be DL-sourced (track_sources[id] == "dl") without ever being added
    to the legacy dl_confirmed_tracks set (that set is only populated for
    fgbg-sourced tracks that later get a DL hit - see record_DL_detections),
    but it must still show up as verified here since 100% of its detected
    frames are DL, well above the default 0.25 threshold.

    This also regression-tests the union fix: such a track's real in-track
    "dl" confidences must not be discarded in favour of an empty
    low_confidence_hits lookup, which would leave `confidence` blank
    despite the track having DL evidence.
    """
    recorder = _make_recorder(tmp_path, min_track_length=1)
    insect_id = _new_insect(recorder)  # graduates via a "dl" hit at 0.9
    position = recorder._find_track_position(insect_id)

    assert recorder.track_sources[insect_id] == "dl"
    assert insect_id not in recorder.dl_confirmed_tracks
    recorder.insect_tracks[position][3].append([2, 60, 50, None, 100, "dl", 0.9])

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert rows[0]["verification"] == "True"
    assert float(rows[0]["dl_confirmed_ratio"]) == 1.0
    assert float(rows[0]["confidence"]) == 0.9
    assert float(rows[0]["confidence_mean"]) == 0.9
    assert int(rows[0]["dl_detection_count"]) == 2


def test_stationary_full_dl_ratio_track_is_saved_unverified(tmp_path):
    recorder = _make_recorder(tmp_path, min_track_length=1)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    _set_track_records(recorder, position, [
        [1, 50, 50, None, 100, "dl", 0.9],
        [2, 55, 50, None, 100, "dl", 0.9],
    ])

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert float(rows[0]["dl_confirmed_ratio"]) == 1.0
    assert float(rows[0]["displacement"]) == 5.0
    assert rows[0]["verification"] == "False"
    assert rows[0]["filename"].startswith("unverified/")
    assert insect_id not in recorder.saved_verified_track_ids
    assert (Path(recorder.output_directory) / rows[0]["filename"]).exists()


def test_full_dl_ratio_track_moving_at_stationary_limit_stays_verified(tmp_path):
    recorder = _make_recorder(tmp_path, min_track_length=1)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    _set_track_records(recorder, position, [
        [1, 50, 50, None, 100, "dl", 0.9],
        [2, 56, 50, None, 100, "dl", 0.9],
    ])

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert float(rows[0]["dl_confirmed_ratio"]) == 1.0
    assert float(rows[0]["displacement"]) == 6.0
    assert rows[0]["verification"] == "True"
    assert not rows[0]["filename"].startswith("unverified/")
    assert insect_id in recorder.saved_verified_track_ids


def _set_track_records(recorder, position, records):
    recorder.insect_tracks[position][3] = records


def test_verified_at_exactly_the_ratio_threshold(tmp_path):
    recorder = _make_recorder(tmp_path, min_track_length=1, verified_confidence_ratio_threshold=0.25)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    # 1 dl + 3 fgbg = 4 detected frames, ratio exactly 0.25 (>= threshold).
    _set_track_records(recorder, position, [
        [1, 50, 50, None, 100, "dl", 0.9],
        [2, 51, 51, None, 100, "fgbg", None],
        [3, 52, 52, None, 100, "fgbg", None],
        [4, 53, 53, None, 100, "fgbg", None],
    ])

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert float(rows[0]["dl_confirmed_ratio"]) == 0.25
    assert rows[0]["verification"] == "True"


def test_dl_unverified_below_ratio_threshold(tmp_path):
    recorder = _make_recorder(tmp_path, min_track_length=1, verified_confidence_ratio_threshold=0.25)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    # 1 dl + 4 fgbg = 5 detected frames, ratio 0.2 (< 0.25 threshold) - has
    # DL evidence but not enough to be verified ("dl_unverified" bucket).
    _set_track_records(recorder, position, [
        [1, 50, 50, None, 100, "dl", 0.9],
        [2, 51, 51, None, 100, "fgbg", None],
        [3, 52, 52, None, 100, "fgbg", None],
        [4, 53, 53, None, 100, "fgbg", None],
        [5, 54, 54, None, 100, "fgbg", None],
    ])

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert float(rows[0]["dl_confirmed_ratio"]) == 0.2
    assert rows[0]["verification"] == "False"


def test_verified_ratio_threshold_is_configurable(tmp_path):
    """The same 0.2 ratio that fails the default 0.25 threshold must pass
    once the threshold is configured lower."""
    recorder = _make_recorder(tmp_path, min_track_length=1, verified_confidence_ratio_threshold=0.1)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    _set_track_records(recorder, position, [
        [1, 50, 50, None, 100, "dl", 0.9],
        [2, 51, 51, None, 100, "fgbg", None],
        [3, 52, 52, None, 100, "fgbg", None],
        [4, 53, 53, None, 100, "fgbg", None],
        [5, 54, 54, None, 100, "fgbg", None],
    ])

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert float(rows[0]["dl_confirmed_ratio"]) == 0.2
    assert rows[0]["verification"] == "True"


def test_fgbg_only_track_never_verified_even_at_zero_threshold(tmp_path):
    """
    "No DL evidence at all" (fgbg only) is a harder floor than "ratio below
    the bar" (dl_unverified) - a zero-DL track must never be verified, even
    if an operator sets the ratio threshold all the way down to 0.
    """
    recorder = _make_recorder(tmp_path, min_track_length=1, verified_confidence_ratio_threshold=0.0)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    _set_track_records(recorder, position, [[1, 50, 50, None, 100, "fgbg", None]])

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert float(rows[0]["dl_confirmed_ratio"]) == 0.0
    assert rows[0]["verification"] == "False"


def test_confidence_columns_blank_for_fgbg_only_track(tmp_path):
    recorder = _make_recorder(tmp_path, min_track_length=1)
    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)

    # Replace the graduation-time "dl" record with a pure fgbg record so the
    # track has no DL evidence at all.
    recorder.insect_tracks[position][3] = [[1, 50, 50, None, 100, "fgbg", None]]

    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 1
    assert rows[0]["confidence"] == ""
    assert rows[0]["confidence_mean"] == ""
    assert rows[0]["confidence_median"] == ""
    assert rows[0]["dl_detection_count"] == "0"


def test_append_widens_preexisting_old_header(tmp_path):
    """
    Resuming a run into an output directory written by a pre-upgrade
    Polytrack (10-column verification_Info.csv) must not misalign new rows
    under the old header - _ensure_verification_header widens the file,
    blank-padding old rows, before any new row is appended.
    """
    recorder = _make_recorder(tmp_path, min_track_length=1)
    info_path = Path(tmp_path) / "fake_source_verification_Info.csv"
    old_header = (
        "filename,verification,confidence,track_length,detected_frames,distance,displacement,"
        "dl_confirmed_ratio,trait_score,trait_label\n"
    )
    old_row = "old_track.csv,True,0.800000,20,20,15.000,10.000,1.000000,,\n"
    info_path.write_text(old_header + old_row)

    insect_id = _new_insect(recorder)
    position = recorder._find_track_position(insect_id)
    recorder.save_track(position)

    rows = _verification_info_rows(recorder)
    assert len(rows) == 2
    assert list(rows[0].keys()) == list(rows[1].keys())
    assert rows[0]["filename"] == "old_track.csv"
    assert rows[0]["confidence_mean"] == ""
    assert rows[0]["dl_detection_count"] == ""
    assert rows[1]["filename"].endswith(".csv")
    assert float(rows[1]["confidence_mean"]) == 0.9


def test_saved_fgbg_track_is_not_reported_unverified(tmp_path):
    """Report B1: finished FGBG tracks must not keep forcing DL runs."""
    recorder = _make_recorder(tmp_path)
    recorder.track_sources[123] = "fgbg"
    recorder.track_sources[456] = "fgbg"
    assert sorted(recorder.get_unverified_track_ids()) == [123, 456]

    recorder.saved_track_ids.add(123)
    assert recorder.get_unverified_track_ids() == [456]

    recorder.dl_confirmed_tracks.add(456)
    assert recorder.get_unverified_track_ids() == []


def test_tracking_stats_count_only_live_tracks(tmp_path):
    """Report B14: 'active' must not be a cumulative total."""
    recorder = _make_recorder(tmp_path)
    recorder.insect_tracks = [[1, 0, "bee", []], [2, 0, "bee", []], [3, 0, "bee", []]]
    recorder.active_tracks = [3]
    recorder.missing_tracks = []
    recorder.dl_confirmed_tracks = {1, 3}
    tracking, verified, _, _ = recorder.get_tracking_stats()
    assert (tracking, verified) == (1, 1)


def test_dl_attempt_and_hit_counters(tmp_path):
    """Report item 8: attempts only count frames where DL actually ran."""
    recorder = _make_recorder(tmp_path)
    recorder.active_tracks = [7]
    recorder.missing_tracks = [8]
    empty = np.zeros((0, 7))
    hit = np.array([[7, 10.0, 10.0, 50, 0, 0.9, 5.0, 5.0]])
    recorder.record_track(None, 1, 1, empty, hit, [], [], [], empty, dl_ran=True)
    recorder.active_tracks, recorder.missing_tracks = [7], [8]
    recorder.record_track(None, 2, 2, empty, empty, [], [], [], empty, dl_ran=False)
    assert recorder.dl_attempts == {7: 1, 8: 1}
    assert recorder.dl_hits == {7: 1}


def test_species_is_decided_by_weighted_vote_not_the_first_hit(tmp_path):
    """Feature N9."""
    recorder = _make_recorder(tmp_path)
    recorder.tracking_insects = ["bee", "fly"]
    recorder.insect_tracks = [[5, 0, "bee", []]]
    recorder.track_species[5] = 0
    recorder._vote_species(5, 0, 1, 0.5)      # one early "fly"
    assert recorder.insect_tracks[0][2] == "fly"
    for _ in range(3):
        recorder._vote_species(5, 0, 0, 0.8)  # then three confident "bee"
    assert recorder.insect_tracks[0][2] == "bee" and recorder.track_species[5] == 0
