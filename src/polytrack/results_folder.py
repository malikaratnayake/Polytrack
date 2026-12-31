"""Safe handling of one video's output folder.

Processing a video again never destroys its earlier results up front. They are
moved to ``_previous/<name>`` beside the output folder and deleted only when
the new run has finished. If the new run fails or is stopped, the earlier
results are still there. Labels saved inside the folder are copied across.

While a video is being processed its folder holds a ``RUNNING`` file, which
stops a second run from replacing the folder underneath the first.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import time
from pathlib import Path

from polytrack.run_summary import SUMMARY_FILENAME, output_is_complete, output_is_finished
from polytrack.videos import PREVIOUS_DIRNAME

RUNNING_FILENAME = "RUNNING"
_LABELS_PATTERN = "*-annotations.csv"

_HEARTBEAT_SECONDS = 20
# A RUNNING file not refreshed for this long belongs to a run that is gone.
# Generous, because loading a model on a cold cluster node takes minutes.
_STALE_SECONDS = 900


class ResultsFolderError(RuntimeError):
    """The folder must not be used; the message says why and what to do."""


def previous_results_dir(output_directory: Path) -> Path:
    return output_directory.parent / PREVIOUS_DIRNAME / output_directory.name


def start_afresh(output_directory: Path) -> None:
    """Leave `output_directory` empty and ready to be written, with whatever it
    held kept in ``_previous``."""
    if not output_directory.exists():
        output_directory.mkdir(parents=True)
        return
    previous = previous_results_dir(output_directory)
    if previous.exists():
        # Left by a run that did not finish. Keep whichever set of results is
        # worth more: an unfinished folder never replaces finished results.
        if _worth(previous) > _worth(output_directory):
            _copy_labels(output_directory, previous)
            shutil.rmtree(output_directory)
        else:
            _copy_labels(previous, output_directory)
            shutil.rmtree(previous)
    if output_directory.exists():
        previous.parent.mkdir(exist_ok=True)
        os.replace(output_directory, previous)
    output_directory.mkdir()
    _copy_labels(previous, output_directory)


def _worth(output_directory: Path) -> int:
    return int(output_is_finished(output_directory)) + int(output_is_complete(output_directory))


def discard_previous(output_directory: Path) -> None:
    """Delete the earlier results, now that the new ones are complete."""
    if not output_is_complete(output_directory):
        return
    previous = previous_results_dir(output_directory)
    if previous.exists():
        shutil.rmtree(previous, ignore_errors=True)
    try:
        previous.parent.rmdir()          # only succeeds when empty
    except OSError:
        pass


def _copy_labels(source: Path, target: Path) -> None:
    for path in source.glob(_LABELS_PATTERN):
        if not (target / path.name).exists():
            shutil.copy2(path, target / path.name)


def holds_another_video(output_directory: Path, video: str | Path) -> str | None:
    """Name of the video whose finished results are in this folder, if it is a
    different recording that happens to have the same name; otherwise None.
    Cameras restart their numbering, so ``GX010001`` is often two recordings."""
    if not output_is_finished(output_directory):
        return None
    try:
        recorded = json.loads((output_directory / SUMMARY_FILENAME).read_text()).get("video") or {}
        was, now = recorded.get("size_bytes"), Path(video).stat().st_size
    except (OSError, ValueError, AttributeError):
        return None                      # written before summaries existed, or the video is offline
    if was is None or was == now:
        return None
    return str(recorded.get("name") or output_directory.name)


class FolderLock:
    """The ``RUNNING`` file of one output folder."""

    def __init__(self, output_directory: Path):
        self.path = output_directory / RUNNING_FILENAME
        self._last_beat = 0.0
        self._held = False

    def check_free(self) -> None:
        """Raise if another run is working in this folder right now."""
        try:
            age = time.time() - self.path.stat().st_mtime
            owner = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        if age > _STALE_SECONDS or not isinstance(owner, dict):
            return
        if owner.get("host") == socket.gethostname() and not _process_exists(owner.get("pid")):
            return
        raise ResultsFolderError(
            "another Polytrack run is processing this video right now. Wait for it to finish, or stop it first. "
            f"If you are sure none is running, delete the file {self.path}")

    def acquire(self) -> None:
        self.path.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid()}))
        self._last_beat = time.monotonic()
        self._held = True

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
