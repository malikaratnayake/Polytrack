"""Earlier results survive until their replacement is complete."""
import json
import os
import socket

import pytest

from polytrack.results_folder import (
    RUNNING_FILENAME, FolderLock, ResultsFolderError, discard_previous, holds_another_video,
    previous_results_dir, start_afresh,
)
from polytrack.run_summary import INTERRUPTED_FILENAME, SUMMARY_FILENAME


def _results(folder, text, summary=None, interrupted=False):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "track.csv").write_text(text)
    if summary is not None:
        (folder / SUMMARY_FILENAME).write_text(json.dumps(summary))
    if interrupted:
        (folder / INTERRUPTED_FILENAME).write_text("x")


def test_finished_results_survive_failed_runs_and_go_when_replaced(tmp_path):
    out = tmp_path / "clip"
    _results(out, "good", summary={})
    (out / "clip-annotations.csv").write_text("labels")
    old = previous_results_dir(out)

    start_afresh(out)
    assert (old / "track.csv").read_text() == "good"
    assert [p.name for p in out.iterdir()] == ["clip-annotations.csv"]     # labels come along

    _results(out, "partial", interrupted=True)
    discard_previous(out)                       # not finished: nothing is deleted
    start_afresh(out)
    assert (old / "track.csv").read_text() == "good"

    _results(out, "cut short", summary={"stats": {"frames_read": 10, "frames_expected": 500}})
    discard_previous(out)                       # finished, but the video could not be read to its end
    assert (old / "track.csv").read_text() == "good"
    start_afresh(out)
    assert (old / "track.csv").read_text() == "good"

    _results(out, "new", summary={})
    discard_previous(out)
    assert not old.parent.exists() and (out / "track.csv").read_text() == "new"


def test_a_different_recording_with_the_same_name_is_noticed(tmp_path):
    video = tmp_path / "GX01.MP4"
    video.write_bytes(b"12345")
    out = tmp_path / "GX01"
    _results(out, "x", summary={"video": {"name": "GX01.MP4", "size_bytes": 5}})
    assert holds_another_video(out, video) is None
    video.write_bytes(b"1234567")
    assert holds_another_video(out, video) == "GX01.MP4"


def test_a_folder_in_use_is_refused_and_a_dead_runs_folder_is_not(tmp_path):
    lock = FolderLock(tmp_path)
    running = tmp_path / RUNNING_FILENAME
    running.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getppid()}))
    with pytest.raises(ResultsFolderError, match="another Polytrack run"):
        lock.check_free()
    running.write_text(json.dumps({"host": socket.gethostname(), "pid": 2 ** 22 + 12345}))
    lock.check_free()
    running.write_text(json.dumps({"host": "another-node", "pid": 1}))
    with pytest.raises(ResultsFolderError):
        lock.check_free()
    os.utime(running, (1, 1))
    lock.check_free()
    lock.acquire()
    lock.release()
    assert not running.exists()
