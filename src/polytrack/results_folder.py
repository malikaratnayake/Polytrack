"""Safe handling of one video's output folder.

Processing a video again never destroys its earlier results up front. They are
moved to ``_previous/<name>`` beside the output folder and deleted only when
the new run has read the whole video and finished. If the new run fails or is
stopped, the better of the two sets is kept there. Labels saved inside the
folder are carried over.

A folder is marked INTERRUPTED from the start and the mark is removed when the
run finishes, so however a run dies its folder never looks finished. While a
video is being processed, a ``.<name>.running`` file beside its folder stops a
second run from using it.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import time
import uuid
from pathlib import Path

from polytrack.run_summary import mark_interrupted, output_is_complete, output_is_finished, read_summary
from polytrack.videos import PREVIOUS_DIRNAME

_LABELS_PATTERN = "*-annotations.csv"
_VIDEO_RECORD = ".video.json"            # which recording this folder is for, written at the start

_HEARTBEAT_SECONDS = 20
# A lock not refreshed for this long belongs to a run that is gone. Generous,
# because loading a model on a cold cluster node takes minutes.
_STALE_SECONDS = 900


class ResultsFolderError(RuntimeError):
    """The folder must not be used; the message says why and what to do."""


def previous_results_dir(output_directory: Path) -> Path:
    return output_directory.parent / PREVIOUS_DIRNAME / output_directory.name


def start_afresh(output_directory: Path, video: str | Path | None = None) -> None:
    """Leave `output_directory` ready to be written, holding nothing but labels,
    with whatever it held kept in ``_previous``."""
    previous = previous_results_dir(output_directory)
    if output_directory.exists():
        inner = next((p.parent for p in output_directory.rglob("config_copy.yaml")
                      if p.parent != output_directory), None)
        if inner is not None:
            raise ResultsFolderError(f"{output_directory} contains the results of another video ({inner.name}). "
                                     "Rename one of the two videos, or choose another output folder")
        if previous.exists() and _worth(previous) > _worth(output_directory):
            _carry_labels(output_directory, previous)
            shutil.rmtree(output_directory)
        else:
            if previous.exists():
                _carry_labels(previous, output_directory)
                shutil.rmtree(previous)
            previous.parent.mkdir(exist_ok=True)
            os.replace(output_directory, previous)
    output_directory.mkdir(parents=True)
    if previous.exists():
        _carry_labels(previous, output_directory)
    if video is not None:
        mark_interrupted(output_directory, "processing began and has not finished")
        (output_directory / _VIDEO_RECORD).write_text(json.dumps(
            {"name": Path(video).name, "size_bytes": Path(video).stat().st_size}), encoding="utf-8")


def discard_previous(output_directory: Path) -> None:
    """Delete the earlier results, now that the new ones are complete."""
    if not output_is_complete(output_directory):
        return
    previous = previous_results_dir(output_directory)
    if previous.exists():
        _carry_labels(previous, output_directory)      # labels given while the new run was working
        shutil.rmtree(previous, ignore_errors=True)
    try:
        previous.parent.rmdir()          # only succeeds when empty
    except OSError:
        pass


def _worth(folder: Path) -> tuple:
    """Which of two sets of results to keep: a finished one over an unfinished
    one, then the one with more tracks."""
    return output_is_finished(folder), output_is_complete(folder), _track_files(folder)


def _track_files(folder: Path) -> int:
    """How many tracks `folder` holds. A CSV that Polytrack does not recognise
    counts too: this decides which results are worth keeping."""
    from polytrack.track_stitching import _NON_TRACK_SUFFIXES
    return sum(1 for p in folder.rglob("*.csv") if not p.stem.endswith(_NON_TRACK_SUFFIXES))


def _carry_labels(source: Path, target: Path) -> None:
    """Bring every labels file below `source` into `target`, unless `target` has
    a newer one. Each run starts with a copy of the labels there were, so the
    newer file already holds the older one's rows, less any the user undid."""
    for path in source.rglob(_LABELS_PATTERN):
        there = target / path.relative_to(source)
        if not there.exists() or path.stat().st_mtime > there.stat().st_mtime:
            there.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, there)


def recorded_video(folder: Path) -> dict:
    """{"name", "size_bytes"} of the video these results came from; {} if unknown."""
    record = read_summary(folder).get("video")
    if not isinstance(record, dict):
        try:
            record = json.loads((folder / _VIDEO_RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
    return record if isinstance(record, dict) else {}


def results_of_another_video(output_directory: Path, video: str | Path) -> Path | None:
    """The folder (this one, or its ``_previous``) that holds results from a
    different recording with the same name, or None. Cameras restart their
    numbering, so ``GX010001`` is often two recordings."""
    try:
        size = Path(video).stat().st_size
    except OSError:
        return None
    for folder in (output_directory, previous_results_dir(output_directory)):
        was = recorded_video(folder).get("size_bytes")
        if was is not None and was != size and (output_is_finished(folder) or _track_files(folder)):
            return folder
    return None


class FolderLock:
    """The ``.<name>.running`` file beside one output folder."""

    def __init__(self, output_directory: Path):
        self.path = output_directory.parent / f".{output_directory.name}.running"
        self._last_beat = 0.0
        self._held = False

    def acquire(self) -> None:
        """Take the folder, or raise if another run is working in it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self.in_use() or not self._remove_stale():
                    break
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps({"host": socket.gethostname(), "pid": os.getpid()}))
            self._last_beat = time.monotonic()
            self._held = True
            return
        raise ResultsFolderError(
            "another Polytrack run is processing this video right now. Wait for it to finish, or stop it first. "
            f"If you are sure none is running, delete the file {self.path}")

    def _remove_stale(self) -> bool:
        """Remove a dead run's lock. Two runs may try this at the same moment, so
        it is moved aside first and looked at again: if the other run was
        quicker, what was moved is its new lock, and that is put back."""
        aside = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}")
        try:
            os.rename(self.path, aside)
        except FileNotFoundError:
            return True                  # the other run removed it; try again
        except OSError:
            return False
        if self.in_use(aside):
            try:
                os.rename(aside, self.path)
            except OSError:
                pass
            return False
        aside.unlink(missing_ok=True)
        return True

    def in_use(self, path: Path | None = None) -> bool:
        path = path or self.path
        try:
            age = time.time() - path.stat().st_mtime
        except OSError:
            return False
        if age > _STALE_SECONDS:
            return False
        try:
            owner = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True                  # being written at this moment
        return not (isinstance(owner, dict) and owner.get("host") == socket.gethostname()
                    and not _process_exists(owner.get("pid")))

    def beat(self) -> None:
        """Show that the run is alive. Cheap enough to call on every frame."""
        now = time.monotonic()
        if self._held and now - self._last_beat >= _HEARTBEAT_SECONDS:
            self._last_beat = now
            try:
                os.utime(self.path)
            except OSError:
                pass

    def release(self) -> None:
        if self._held:
            self._held = False
            try:
                self.path.unlink()
            except OSError:
                pass


def _process_exists(pid) -> bool:
    if not isinstance(pid, int) or pid == os.getpid():
        return False
    if os.name == "nt":                  # os.kill(pid, 0) would end the process there
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        kernel32.CloseHandle(ctypes.c_void_p(handle))
        return code.value == 259                            # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True
