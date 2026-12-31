"""Starting, following, pausing and stopping a run from the desktop app.

No widgets here: the app connects to the signals. The run itself is the same
``python -m polytrack.main`` a user would type, told to report as events and to
watch a control file (see run_control.py).
"""

from __future__ import annotations

import codecs
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from polytrack.run_control import parse_event, send_order


class LineReader:
    """Turns chunks of process output into whole lines. A chunk can end in the
    middle of a line, or of a character."""

    def __init__(self):
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._rest = ""

    def feed(self, data: bytes, final: bool = False) -> list[str]:
        *lines, self._rest = re.split(r"[\r\n]", self._rest + self._decoder.decode(data, final))
        if final:
            lines.append(self._rest)
            self._rest = ""
        return [line.strip() for line in lines if line.strip()]


class RunProcess(QObject):
    event = Signal(dict)       # a progress event (see run_control.py)
    text = Signal(str)         # any other line of output
    finished = Signal(int)     # exit code; -1 if it crashed, was ended by force or never started

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self._reader = LineReader()
        self._folder: str | None = None
        self.paused = False
        self.stopping = False

    @property
    def running(self) -> bool:
        return self._process is not None

    def start(self, args: list[str]) -> None:
        """Run ``python -m polytrack.main <args>``."""
        if self.running:
            raise RuntimeError("a run is already in progress")
        self.paused = self.stopping = False
        self._reader = LineReader()
        self._folder = tempfile.mkdtemp(prefix="polytrack-run-")
        send_order(self._control_file, "run")

        # Makes `polytrack` importable when it is not pip-installed.
        src_dir = str(Path(__file__).resolve().parents[1])
        env = QProcessEnvironment.systemEnvironment()
        inherited = env.value("PYTHONPATH", "")
        env.insert("PYTHONPATH", src_dir + (os.pathsep + inherited if inherited else ""))
        env.insert("PYTHONIOENCODING", "utf-8")

        process = self._process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.setProcessEnvironment(env)
        process.readyRead.connect(self._read)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)
        process.start(sys.executable, ["-m", "polytrack.main", *args,
                                       "--events", "--control-file", self._control_file])

    @property
    def _control_file(self) -> str:
        return os.path.join(self._folder, "control")

    def set_paused(self, paused: bool) -> None:
        if self.running and not self.stopping:
            self.paused = paused
            send_order(self._control_file, "pause" if paused else "run")

    def stop(self) -> None:
        """Ask the run to save the tracks found so far and end. Returns at once;
        `finished` follows."""
        if self.running and not self.stopping:
            self.stopping = True
            self.paused = False
            send_order(self._control_file, "stop")

    def end_now(self) -> None:
        """End the run and its workers without saving."""
        if not self.running:
            return
        pid = int(self._process.processId())
        if pid and hasattr(os, "killpg"):
            try:
                os.killpg(pid, signal.SIGKILL)   # the run leads its own process group
            except OSError:
                pass                              # still starting: it has no group yet
        elif pid:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        self._process.kill()

    def _read(self, final: bool = False) -> None:
        for line in self._reader.feed(bytes(self._process.readAll()), final):
            event = parse_event(line)
            if event is not None:
                self.event.emit(event)
            else:
                self.text.emit(line)

    def _on_error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:     # `finished` never comes
            self.text.emit(f"Polytrack could not be started: {self._process.errorString()}")
            self._end(-1)

    def _on_finished(self, exit_code: int, exit_status) -> None:
        self._read(final=True)
        self._end(-1 if exit_status == QProcess.ExitStatus.CrashExit else exit_code)

    def _end(self, exit_code: int) -> None:
        self._process.deleteLater()
        self._process = None
        self.paused = False
        shutil.rmtree(self._folder, ignore_errors=True)
        self.finished.emit(exit_code)
