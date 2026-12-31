"""Earlier results survive until their replacement is complete."""
import json
import os
import shutil
import socket

import pytest

from polytrack.results_folder import (
    FolderLock, ResultsFolderError, discard_previous, previous_results_dir, results_of_another_video,
    start_afresh,
)
from polytrack.run_summary import INTERRUPTED_FILENAME, SUMMARY_FILENAME, output_is_finished


def _results(folder, text, summary=None, interrupted=False):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "track.csv").write_text(text, encoding="utf-8")
    if summary is not None:
        (folder / SUMMARY_FILENAME).write_text(json.dumps(summary), encoding="utf-8")
    if interrupted:
        (folder / INTERRUPTED_FILENAME).write_text("x", encoding="utf-8")


def test_finished_results_survive_failed_runs_and_go_when_replaced(tmp_path):
    out = tmp_path / "clip"
    _results(out, "good", summary={})
    (out / "clip-annotations.csv").write_text("file,label\n", encoding="utf-8")
    old = previous_results_dir(out)

    start_afresh(out)
    assert (old / "track.csv").read_text(encoding="utf-8") == "good"
    assert [p.name for p in out.iterdir()] == ["clip-annotations.csv"]     # labels come along

    _results(out, "partial", interrupted=True)
    discard_previous(out)                       # not finished: nothing is deleted
    start_afresh(out)
    assert (old / "track.csv").read_text(encoding="utf-8") == "good"

    _results(out, "cut short", summary={"stats": {"frames_read": 10, "frames_expected": 500}})
    discard_previous(out)                       # finished, but the video could not be read to its end
    assert (old / "track.csv").read_text(encoding="utf-8") == "good"
    start_afresh(out)
    assert (old / "track.csv").read_text(encoding="utf-8") == "good"

    _results(out, "new", summary={})
    discard_previous(out)
    assert not old.parent.exists() and (out / "track.csv").read_text(encoding="utf-8") == "new"


def test_a_different_recording_with_the_same_name_is_noticed(tmp_path):
    video = tmp_path / "GX01.MP4"
    video.write_bytes(b"12345")
    out = tmp_path / "GX01"
    _results(out, "x", summary={"video": {"name": "GX01.MP4", "size_bytes": 5}})
    assert results_of_another_video(out, video) is None
    video.write_bytes(b"1234567")
    assert results_of_another_video(out, video) == out
    # Also when its finished results have been set aside by an interrupted rerun.
    start_afresh(out)
    assert results_of_another_video(out, video) == previous_results_dir(out)


def test_a_partial_run_is_recognised_by_the_video_it_began_with(tmp_path):
    video, out = tmp_path / "GX01.MP4", tmp_path / "GX01"
    video.write_bytes(b"12345")
    start_afresh(out, video)
    video.write_bytes(b"1234567")
    assert results_of_another_video(out, video) is None         # nothing was tracked: nothing to protect
    (out / "track.csv").write_text("x", encoding="utf-8")
    assert results_of_another_video(out, video) == out


def test_a_folder_is_never_finished_until_the_run_says_so(tmp_path):
    video, out = tmp_path / "a.mp4", tmp_path / "a"
    video.write_bytes(b"1")
    start_afresh(out, video)
    (out / "a-track_plot.jpg").write_bytes(b"x")                 # killed after the plot was saved
    assert not output_is_finished(out)
    other = tmp_path / "b"
    other.mkdir()
    (other / SUMMARY_FILENAME).write_text("", encoding="utf-8")                    # the disk filled up
    assert not output_is_finished(other)


def test_labels_survive_every_order_of_stops_and_reruns(tmp_path):
    out = tmp_path / "clip"
    labels = out / "clip-annotations.csv"
    _results(out, "good", summary={})
    labels.write_text("file,label\na,insect\nb,insect\n", encoding="utf-8")
    (out / "stitched").mkdir()
    (out / "stitched" / "stitched-annotations.csv").write_text("file,label\ns,insect\n", encoding="utf-8")

    start_afresh(out)                                            # rerun, stopped
    labels.write_text(labels.read_text(encoding="utf-8") + "c,insect\nb,not_insect\n", encoding="utf-8")
    start_afresh(out)
    rows = labels.read_text(encoding="utf-8").split()
    assert set(rows[1:]) == {"a,insect", "b,insect", "c,insect", "b,not_insect"} and rows[-1] == "b,not_insect"

    shutil.rmtree(out)                                           # the user deletes the partial folder
    start_afresh(out)
    _results(out, "new", summary={})
    discard_previous(out)
    assert "c,insect" in labels.read_text(encoding="utf-8")
    assert "s,insect" in (out / "stitched" / "stitched-annotations.csv").read_text(encoding="utf-8")


def test_a_partial_result_with_tracks_outlives_reruns_that_get_nowhere(tmp_path):
    out = tmp_path / "clip"
    _results(out, "14 tracks", interrupted=True)
    for _ in range(3):
        start_afresh(out)
        (out / INTERRUPTED_FILENAME).write_text("x", encoding="utf-8")
    assert (previous_results_dir(out) / "track.csv").read_text(encoding="utf-8") == "14 tracks"


def test_a_folder_holding_other_videos_is_never_replaced(tmp_path):
    inner = tmp_path / "day1" / "clip"
    _results(inner, "x", summary={})
    (inner / "config_copy.yaml").write_text("", encoding="utf-8")
    with pytest.raises(ResultsFolderError, match="another video"):
        start_afresh(tmp_path / "day1")
    assert (inner / "track.csv").exists()


def test_a_folder_in_use_is_refused_and_a_dead_runs_lock_is_not(tmp_path):
    out = tmp_path / "clip"
    lock = FolderLock(out)

    def held_by(**owner):
        lock.path.write_text(json.dumps(owner), encoding="utf-8")

    held_by(host=socket.gethostname(), pid=os.getppid())
    with pytest.raises(ResultsFolderError, match="another Polytrack run"):
        lock.acquire()
    held_by(host="another-node", pid=1)
    with pytest.raises(ResultsFolderError):
        lock.acquire()
    os.utime(lock.path, (1, 1))                                  # not refreshed for years
    lock.acquire()
    lock.release()
    held_by(host=socket.gethostname(), pid=2 ** 22 + 12345)      # no such process
    lock.acquire()
    lock.release()
    assert not lock.path.exists()


def test_an_undone_label_does_not_come_back_and_any_encoding_is_fine(tmp_path):
    out = tmp_path / "clip"
    labels = out / "clip-annotations.csv"
    _results(out, "good", summary={})
    labels.write_bytes("file,label\nté,insect\nb,insect\n".encode("latin-1"))
    os.utime(labels, (1000, 1000))
    start_afresh(out)
    labels.write_text("file,label\nb,insect\n", encoding="utf-8")                  # one undone while the video is tracked again
    _results(out, "new", summary={})
    discard_previous(out)
    assert labels.read_text(encoding="utf-8") == "file,label\nb,insect\n" and not previous_results_dir(out).exists()


def test_two_runs_cannot_both_take_over_a_dead_lock(tmp_path):
    out = tmp_path / "clip"
    slow, quick = FolderLock(out), FolderLock(out)
    slow.path.write_text(json.dumps({"host": socket.gethostname(), "pid": 2 ** 22 + 12345}), encoding="utf-8")
    look = slow.in_use

    def look_then_be_overtaken(path=None):
        used = look(path)
        if path is None and not quick._held:
            quick.acquire()
            quick.path.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getppid()}), encoding="utf-8")
        return used

    slow.in_use = look_then_be_overtaken
    with pytest.raises(ResultsFolderError):
        slow.acquire()
    assert quick.path.exists() and [p.name for p in tmp_path.iterdir()] == [quick.path.name]
