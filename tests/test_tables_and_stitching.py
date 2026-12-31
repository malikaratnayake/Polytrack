"""visits.csv and summary.csv, and stitching one video at a time."""
import csv
import json

import pytest

from polytrack.tables import GUIDE_NAME, write_tables
from polytrack.track_stitching import StitchConfig, is_stitched, load_tracklets_from_dir, stitch_results
from polytrack.validation.discovery import discover_verification_rows

HEADER = "nframe, x, y, flower, insect_area, detection_method, confidence"


def _video(root, name, tracks, frames=300, finished=True, read=None):
    """tracks: {track name: (confirmed, [(first frame, last frame, x, flower)])}"""
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "config_copy.yaml").write_text("flower_tracking: {labels: [rose, daisy], classes: [0, 3]}")
    lines = ["filename,verification"]
    for track, (confirmed, pieces) in tracks.items():
        file = f"{folder.name}_{track}.csv"
        where = folder if confirmed else folder / "unverified"
        where.mkdir(exist_ok=True)
        rows = [f"{f},{x + f - a},100,{flower},50,dl,0.9" for a, b, x, flower in pieces for f in range(a, b + 1)]
        (where / file).write_text("\n".join([HEADER, *rows]) + "\n")
        lines.append(f"{'' if confirmed else 'unverified/'}{file},{confirmed}")
    (folder / f"{folder.name}_verification_Info.csv").write_text("\n".join(lines) + "\n")
    (folder / f"{folder.name}_flower_positions.csv").write_text("flower_num, species, cx, cy, radius\n1,3.0,1,1,5\n")
    (folder / f"{folder.name}_flower_tracks.csv").write_text("flower_num, species, recorded_positions\n1,d,[[1, 2, 3]]\n")
    if finished:
        (folder / "run_summary.json").write_text(json.dumps({"stats": {
            "frames_read": read or frames, "video_check": {"fps": 10, "frames": frames}}}))
    return folder


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_tables_cover_every_video_and_keep_confirmed_apart(tmp_path):
    _video(tmp_path, "N1/clip_20260512_091530", {
        "blue_bee_1": (True, [(1, 20, 10, None), (21, 50, 30, 1), (51, 60, 70, None)]),
        "fly_2": (False, [(100, 119, 10, 1)])})
    _video(tmp_path, "N2/empty", {})
    _video(tmp_path, "N2/cut", {}, read=100)
    _video(tmp_path, "N2/stopped", {"bee_1": (True, [(1, 50, 1, 1)])}, finished=False)
    done = write_tables(tmp_path)
    assert (done["videos"], done["visits"]) == (4, 2) and (tmp_path / GUIDE_NAME).exists()

    first, second = _read(tmp_path / "visits.csv")
    assert first == {"video": "N1/clip_20260512_091530", "insect": "blue_bee_1", "species": "blue_bee",
                     "confirmed": "yes", "flower": "1", "flower_species": "daisy", "start_s": "2.0", "end_s": "5.0",
                     "seconds": "3.0", "start_time": "2026-05-12T09:15:32", "start_frame": "21", "end_frame": "50"}
    assert (second["insect"], second["confirmed"], second["seconds"]) == ("fly_2", "no", "2.0")

    summary = {(r["video"], r["species"]): r for r in _read(tmp_path / "summary.csv")}
    assert len(summary) == 5
    bee = summary["N1/clip_20260512_091530", "blue_bee"]
    assert (bee["insects"], bee["visits"], bee["visit_seconds"], bee["video_minutes"]) == ("1", "1", "3.0", "0.5")
    fly = summary["N1/clip_20260512_091530", "fly"]
    assert (fly["insects"], fly["insects_unconfirmed"], fly["visits_unconfirmed"]) == ("0", "1", "1")
    empty = summary["N2/empty", ""]
    assert (empty["status"], empty["insects"], empty["visits"]) == ("finished", "0", "0")
    assert summary["N2/cut", ""]["status"] == "incomplete"
    assert (summary["N2/stopped", ""]["status"], summary["N2/stopped", ""]["insects"]) == ("not finished", "")


def test_making_the_tables_twice_gives_the_same(tmp_path):
    _video(tmp_path, "a", {"bee_1": (True, [(1, 30, 1, 1)])})
    write_tables(tmp_path)
    before = (tmp_path / "visits.csv").read_text(), (tmp_path / "summary.csv").read_text()
    for rebuild in (False, True):
        write_tables(tmp_path, rebuild=rebuild)
        assert ((tmp_path / "visits.csv").read_text(), (tmp_path / "summary.csv").read_text()) == before


def test_tracks_of_different_videos_are_never_joined(tmp_path):
    # b's bee starts just where and when a's left off, but in another video.
    _video(tmp_path, "a", {"bee_1": (True, [(10, 39, 100, None)])})
    _video(tmp_path, "b", {"bee_1": (True, [(45, 74, 135, None)])})
    with pytest.raises(ValueError, match="several videos"):
        load_tracklets_from_dir(tmp_path)
    results = stitch_results(tmp_path, StitchConfig())
    assert [(r.folder.name, r.tracks) for r in results] == [("a", 1), ("b", 1)]


def test_a_stitched_insect_is_counted_once_and_restitching_changes_nothing(tmp_path):
    folder = _video(tmp_path, "a", {"bee_1": (True, [(10, 39, 100, 1)]), "bee_2": (True, [(55, 84, 145, 1)])})
    assert write_tables(tmp_path)["visits"] == 2
    for _ in range(3):
        result, = stitch_results(tmp_path, StitchConfig())
        assert (result.tracklets, result.tracks) == (2, 1)
    assert is_stitched(folder, StitchConfig(), {}) and not is_stitched(folder, StitchConfig(jump_distance=1), {})
    write_tables(tmp_path)
    visit, = _read(tmp_path / "visits.csv")                       # one stay across the bridged gap
    assert (visit["insect"], visit["flower"], visit["start_frame"], visit["end_frame"]) == ("bee_1", "1", "10", "84")
    assert _read(tmp_path / "summary.csv")[0]["insects"] == "1"
    assert len(discover_verification_rows(tmp_path)) == 2         # review sees the originals only
    assert len(discover_verification_rows(folder / "stitched")) == 1

    # Settings that no longer join them leave no stale track, and labels stay.
    (folder / "stitched" / "stitched-annotations.csv").write_text("file,label\n")
    result, = stitch_results(tmp_path, StitchConfig(max_gap_frames=2))
    assert result.tracks == 2
    assert {p.name for p in (folder / "stitched").glob("a_bee_*.csv")} == {"a_bee_1.csv", "a_bee_2.csv"}
    assert (folder / "stitched" / "stitched-annotations.csv").exists()


def test_the_stitched_verification_file_is_named_after_the_video(tmp_path):
    folder = _video(tmp_path, "a", {"bee_1": (False, [(10, 39, 100, 1)])})
    stitch_results(tmp_path, StitchConfig())
    assert [p.name for p in (folder / "stitched").glob("*_Info.csv")] == ["a_verification_Info.csv"]


def test_stitching_cannot_overwrite_the_originals(tmp_path):
    _video(tmp_path, "a", {"bee_1": (True, [(10, 39, 100, 1)])})
    with pytest.raises(ValueError, match="folder of their own"):
        stitch_results(tmp_path, StitchConfig(), out=".")
