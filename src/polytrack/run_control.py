"""How a run reports to, and takes orders from, the program that started it.

Reporting: with ``--events``, Polytrack prints one line per event,

    @polytrack {"event": "progress", "index": 3, "frame": 900, ...}

so the desktop app (or a script) never has to interpret text meant for people.

    run_started     total, videos [{index, name, path}]
    video_started   index
    progress        index, frame, total, tracks, verified, flowers
    video_finished  index, status, detail, warnings, tracks, verified, seconds, fps, output
    notice          level ("info" / "warning" / "error"), text
    run_finished    counts {status: number}, exit_code

``index`` counts from 1 and identifies a video even when two share a name.

Orders: with ``--control-file PATH``, the run looks at that file between
frames. ``pause`` holds the run, ``stop`` ends it after saving what it has, and
anything else (or no file) means carry on. A file works the same on Windows,
macOS and Linux and reaches every worker process; signals do not.

Settings travel as environment variables so that worker processes inherit them.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

ENV_EVENTS = "POLYTRACK_EVENTS"
ENV_CONTROL = "POLYTRACK_CONTROL_FILE"
EVENT_PREFIX = "@polytrack "

# How a video ended.
DONE = "done"                  # tracked to the last frame
INCOMPLETE = "incomplete"      # saved, but the video could not be read to its end
SKIPPED = "skipped"            # already finished earlier, or the user said no
FAILED = "failed"              # no usable result
STOPPED = "stopped"            # the user or the scheduler stopped it part-way; tracks so far are saved
NOT_STARTED = "not_started"    # the run was stopped before its turn
STATUSES = (DONE, INCOMPLETE, SKIPPED, FAILED, STOPPED, NOT_STARTED)

# Exit codes of the polytrack command.
EXIT_OK = 0
EXIT_SOME_FAILED = 1
EXIT_SETUP = 2                 # nothing was run: a mistake in the settings, or no videos
EXIT_INTERRUPTED = 130
EXIT_TERMINATED = 143


@dataclass
class VideoOutcome:
    status: str
    detail: str = ""
    warnings: list[str] = field(default_factory=list)
    tracks: int = 0
    verified: int = 0
    seconds: float = 0.0
    fps: float = 0.0
    output: str = ""
    ends_batch: bool = False   # the whole batch was told to stop, not just this video

    def as_dict(self) -> dict:
        data = asdict(self)
        del data["ends_batch"]
        return data


# ---------------------------------------------------------------- reporting

def print_any_name() -> None:
    """Print a letter the terminal does not have as ``?`` instead of stopping the
    run (Windows, when the output goes to a file)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def events_enabled() -> bool:
    return os.environ.get(ENV_EVENTS) == "1"


def emit(event: str, **data) -> None:
    """Print one event line; does nothing unless events are on. The leading
    newline keeps the event on a line of its own even if a library left the
    cursor mid-line, and the single write keeps worker processes that share
    this stdout from mixing their lines."""
    if not events_enabled():
        return
    line = "\n" + EVENT_PREFIX + json.dumps({"event": event, **data}, default=str) + "\n"
    sys.stdout.write(line)
    sys.stdout.flush()


def parse_event(line: str) -> dict | None:
    """The event on this line of output, or None if it is ordinary text."""
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        data = json.loads(line[len(EVENT_PREFIX):])
    except ValueError:
        return None
    return data if isinstance(data, dict) and "event" in data else None


def notice(text: str, level: str = "info") -> None:
    """Tell the user something about the run: an event, or a line of text."""
    if events_enabled():
        emit("notice", level=level, text=text)
    else:
        print(text if level == "info" else f"{level.capitalize()}: {text}", flush=True)


# ------------------------------------------------------------------- orders

_stop_requested = False
_flag_only = False
terminated = False             # True once SIGTERM (a cluster time limit or cancel) arrived


def request_stop() -> None:
    global _stop_requested
    _stop_requested = True


@contextmanager
def signals_set_a_flag():
    """While tracking, Ctrl-C and SIGTERM ask the run to stop after the current
    frame instead of breaking into whatever it is doing. A second Ctrl-C
    interrupts at once."""
    global _flag_only
    previous, _flag_only = _flag_only, True
    try:
        yield
    finally:
        _flag_only = previous


def _on_signal(signum, frame) -> None:
    global terminated
    if signum != signal.SIGINT:
        terminated = True
    if _flag_only and not (_stop_requested and signum == signal.SIGINT):
        if not _stop_requested and signum == signal.SIGINT:
            # os.write: print() must not be used inside a signal handler
            os.write(2, b"\nStopping: saving the tracks found so far. "
                        b"Press Ctrl-C again to quit without saving.\n")
        request_stop()
        return
    raise KeyboardInterrupt


def install_signal_handlers() -> None:
    """Make Ctrl-C and SIGTERM end the whole batch in an orderly way: tracks
    found so far are saved and the folder is marked INTERRUPTED, so a resume
    redoes the video. Handlers someone else installed are left alone, and only
    the main thread may do this."""
    import threading
    if threading.current_thread() is not threading.main_thread():
        return
    for name, default in (("SIGINT", signal.default_int_handler), ("SIGTERM", signal.SIG_DFL)):
        signum = getattr(signal, name, None)
        if signum is None or signal.getsignal(signum) is not default:
            continue
        try:
            signal.signal(signum, _on_signal)
        except (ValueError, OSError):  # pragma: no cover - not available here
            pass


def send_order(path: str | Path, order: str) -> None:
    """Write an order ("run", "pause" or "stop") so a reader never sees half of it."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(order, encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:      # Windows, while a worker has the file open
            time.sleep(0.02)
    path.write_text(order, encoding="utf-8")


class RunControl:
    """Reads the control file, at most every `interval` seconds so that calling
    it on every frame costs nothing noticeable."""

    def __init__(self, path: str | Path | None = None, interval: float = 0.25):
        path = path or os.environ.get(ENV_CONTROL) or None
        self.path = Path(path) if path else None
        self.interval = interval
        self.paused_seconds = 0.0
        self._next_check = 0.0
        self._order = ""

    def order(self) -> str:
        if _stop_requested:
            return "stop"
        if self.path is None:
            return ""
        now = time.monotonic()
        if now >= self._next_check:
            self._next_check = now + self.interval
            try:
                self._order = self.path.read_text(encoding="utf-8").strip().lower()
            except FileNotFoundError:
                self._order = ""
            except OSError:          # being replaced right now: keep the last order
                pass
        return self._order

    def stop_requested(self) -> bool:
        return self.order() == "stop"

    def wait_while_paused(self, on_wait=None) -> None:
        """Return at once unless paused; otherwise return when resumed or
        stopped. `on_wait` is called on every check."""
        if self.order() != "pause":
            return
        started = time.monotonic()
        while self.order() == "pause":
            if on_wait is not None:
                on_wait()
            time.sleep(self.interval)
        self.paused_seconds += time.monotonic() - started
