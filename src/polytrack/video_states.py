"""How far each video of a project is, read from its results folder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from polytrack.results_folder import FolderLock
from polytrack.run_summary import output_is_complete, output_is_finished
from polytrack.videos import output_folders

RUNNING, FINISHED, INCOMPLETE = "running", "finished", "incomplete"
STOPPED, NOT_STARTED, UNREADABLE = "stopped", "not started", "unreadable"


@dataclass
class VideoState:
    video: str
    folder: Path
    state: str


def video_states(source: str, output: str | None, check: bool = True) -> list[VideoState]:
    """One VideoState for each video a run on `source` would process. With
    `check`, videos that were never tracked are opened to see if they can be."""
    found = []
    for video, folder in output_folders(source, output).items():
        lock = FolderLock(folder)
        if lock.path.exists() and lock.in_use():
            state = RUNNING
        elif output_is_finished(folder):
            state = FINISHED if output_is_complete(folder) else INCOMPLETE
        elif folder.is_dir():
            state = STOPPED
        elif check:
            from polytrack.video_check import check_video
            state = NOT_STARTED if check_video(video)["ok"] else UNREADABLE
        else:
            state = NOT_STARTED
        found.append(VideoState(video, folder, state))
    return found
