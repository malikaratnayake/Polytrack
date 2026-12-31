"""Run: tracks every video. One progress bar, plain words for each video."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QHeaderView, QLineEdit, QPlainTextEdit, QProgressBar, QSpinBox, QTableWidget, QTableWidgetItem,
    QWidget, QVBoxLayout,
)

from polytrack import run_control, video_states
from polytrack.app.parts import (
    Page, Panel, button, duration, heading, in_background, plural, remembered, row, set_tone, text,
)
from polytrack.run_process import RunProcess
from polytrack.uikit import PAL, _mono, _ui, register_style

WAITING, TRACKING = "waiting", "tracking"
FINISHED = (run_control.DONE, run_control.SKIPPED, run_control.INCOMPLETE)

WORDS = {WAITING: ("Waiting", "text_dim"), TRACKING: ("Tracking", "text_pri"),
         run_control.DONE: ("Done", "ok"), run_control.SKIPPED: ("Done", "ok"),
         run_control.INCOMPLETE: ("Done in part", "warn"), run_control.FAILED: ("Did not work", "err"),
         run_control.STOPPED: ("Stopped", "warn"), run_control.NOT_STARTED: ("Not started", "text_dim")}

ON_DISK = {video_states.RUNNING: (TRACKING, "by another Polytrack"),
           video_states.FINISHED: (run_control.DONE, ""),
           video_states.INCOMPLETE: (run_control.INCOMPLETE, "Only part of the video could be read."),
           video_states.STOPPED: (run_control.STOPPED, "Will be tracked again from the start."),
           video_states.NOT_STARTED: (run_control.NOT_STARTED, ""),
           video_states.UNREADABLE: (run_control.FAILED, "This video cannot be opened. Copy it from the camera again.")}


class Video:
    def __init__(self, name: str, path: str = ""):
        self.name, self.path = name, path
        self.state, self.detail = run_control.NOT_STARTED, ""
        self.share = 0.0                    # how much of it is tracked


class RunPage(Page):
    title = "Run"
    finished = Signal(int)

    def __init__(self, window):
        super().__init__(window)
        self.run = RunProcess(self)
        self.run.event.connect(self._event)
        self.run.text.connect(self._log)
        self.run.finished.connect(self._finished)
        self.videos: list[Video] = []
        self._looking = False
        self._result = ""                   # what came of the last run, in words
        self._result_tone = "text_sec"
        self._last_error = ""
        self._other_settings = 0
        self.started = 0.0

        self.heading = heading("Run")
        self.lead = text("")
        self.pause_button = button("Pause", self._pause)
        self.stop_button = button("Stop", self._ask_stop, "danger")
        self.start_button = button("Start", self.start, "primary")
        self.again_button = button("Track finished videos again…", self._ask_again)
        words = QVBoxLayout()
        words.addWidget(self.heading)
        words.addWidget(self.lead)
        head = row(words, self.again_button, self.pause_button, self.stop_button, self.start_button)
        head.setStretch(0, 1)
        self.box.addLayout(head)

        self.question = Panel()
        self.question_text = text("", tone="text_pri")
        self.keep_button = button("Keep going", lambda: self.question.hide())
        self.yes_button = button("Stop", None, "stop")
        self.yes_button.clicked.connect(lambda: self._yes())
        ask = row(self.question_text, self.keep_button, self.yes_button)
        ask.setStretch(0, 1)
        self.question.box.addLayout(ask)
        self.question.hide()
        self.box.addWidget(self.question)

        progress = Panel()
        self.percent = heading("0%", 28)
        self.left = text("")
        self.left.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName("Progress of the whole run")
        progress.box.addLayout(row(self.percent, self.left))
        progress.box.addWidget(self.bar)
        self.summary = text("", size=13)
        progress.box.addWidget(self.summary)
        self.box.addWidget(progress)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Video", "Status", "Details"])
        self.table.setAccessibleName("Videos")
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(220)
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for column in (0, 1):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        register_style(self.table, lambda w: (w.setFont(_ui(13)),
                                              w.verticalHeader().setDefaultSectionSize(_ui(13).pixelSize() * 5 // 2)))
        self.box.addWidget(self.table, 1)

        self.details_button = button("Show details", self._flip_details, small=True)
        self.next_button = button("See results", lambda: self.window_.go("results"), "primary")
        self.review_button = button("Review unsure insects", lambda: self.window_.go("review"))
        self.box.addLayout(row(self.details_button, None, self.review_button, self.next_button))

        self.details = QWidget()
        d = QVBoxLayout(self.details)
        d.setContentsMargins(0, 0, 0, 0)
        speed = Panel("Speed", "Tracking several videos at the same time can be faster on a powerful computer. "
                               "It needs more memory.")
        self.workers = QSpinBox()
        self.workers.setRange(1, 64)
        self.workers.setAccessibleName("Videos at the same time")
        self.workers.setValue(int(remembered().value("workers", 1)))
        self.workers.valueChanged.connect(self._workers_changed)
        self.gpus = QLineEdit(str(remembered().value("gpus", "") or ""))
        self.gpus.setPlaceholderText("all on one, or for example 0,1")
        self.gpus.setAccessibleName("NVIDIA graphics cards")
        self.gpus.textChanged.connect(self._workers_changed)
        self.gpu_row = QWidget()
        g = row(text("NVIDIA graphics cards to share them between", tone="text_pri"), self.gpus)
        g.setContentsMargins(0, 0, 0, 0)
        self.gpu_row.setLayout(g)
        speed.box.addLayout(row(text("Videos at the same time", tone="text_pri"), self.workers, None))
        speed.box.addWidget(self.gpu_row)
        d.addWidget(speed)
        same = Panel("Run this project without the app", "The same project works in a terminal or on a cluster, and gives "
                                                         "the same results.")
        self.command = QLineEdit()
        self.command.setReadOnly(True)
        self.command.setAccessibleName("Command")
        register_style(self.command, lambda w: w.setFont(_mono(12)))
        same.box.addWidget(self.command)
        d.addWidget(same)
        log = Panel("Messages")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(4000)
        self.log.setMinimumHeight(180)
        self.log.setAccessibleName("Messages")
        register_style(self.log, lambda w: w.setFont(_mono(11)))
        log.box.addWidget(self.log)
        d.addWidget(log)
        self.details.hide()
        self.box.addWidget(self.details)

        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self._refresh)

    # ---- coming and going
    @property
    def busy(self) -> bool:
        return self.run.running

    def load(self, project):
        super().load(project)
        self.videos, self._result, self._other_settings = [], "", 0
        self.log.clear()
        self.question.hide()

    def enter(self):
        self._workers_changed()
        if not self.busy:
            self.look()
        self._refresh()

    def look(self):
        """Read from the results folder how far every video is."""
        project = self.project
        self._looking = True

        def work():
            from polytrack.run_summary import config_settings_sha256, read_summary
            found = video_states.video_states(project.source, project.output)
            now = config_settings_sha256({k: project.config[k] for k in
                                          ("source", "output", "insect_tracking", "flower_tracking")})
            made = [read_summary(v.folder).get("config_settings_sha256") for v in found]
            return found, [bool(m) and m != now for m in made]

        def then(result, error):
            if project is not self.project or self.busy:
                return
            self._looking = False
            if error is not None:
                self._result, self._result_tone = f"The videos could not be read: {error}", "err"
            else:
                found, others = result
                known = {v.path: v for v in self.videos if v.detail and v.state in
                         (run_control.DONE, run_control.FAILED, run_control.INCOMPLETE, run_control.STOPPED)}
                self.videos = []
                for v, other in zip(found, others):
                    video = Video(Path(v.video).name, v.video)
                    video.state, video.detail = ON_DISK[v.state]
                    if other and v.state in (video_states.FINISHED, video_states.INCOMPLETE):
                        video.detail = "Tracked with different settings."
                    elif v.video in known:           # what the run itself said is more precise
                        video.detail = known[v.video].detail
                        if v.state == video_states.NOT_STARTED:
                            video.state = known[v.video].state
                    video.share = 1.0 if video.state in FINISHED else 0.0
                    self.videos.append(video)
                self._other_settings = sum(others)
            self._fill()
            self._refresh()
            self.changed.emit()

        in_background(work, then)

    def note(self):
        if self.project is None:
            return False, "After the check"
        if not self.videos:
            return False, "Looking…" if self._looking else ""
        done = self._count(*FINISHED)
        words = f"{done} of {len(self.videos)} done"
        if self.busy:
            words = ("Paused, " if self.run.paused else "Running, ") + words
        return done > 0 and done == len(self.videos) - self._count(run_control.FAILED) and not self.busy, words

    def _count(self, *states) -> int:
        return sum(v.state in states for v in self.videos)

    # ---- running
    def start(self, again: bool = False):
        if self.busy:
            return
        self.question.hide()
        if self.project.needs_output:
            self._result, self._result_tone = "Choose a folder for the results in Setup first.", "err"
            self._refresh()
            return
        self._result, self._last_error, self._other_settings = "", "", 0
        self.log.clear()
        args = ["--config", str(self.project.path), "--override-output" if again else "--skip-existing"]
        if self.workers.value() > 1:
            args += ["--num-workers", str(self.workers.value())]
            if self.gpus.text().strip():
                args += ["--gpu-ids", self.gpus.text().strip()]
        self.started, self._paused_at, self._paused_for = time.monotonic(), None, 0.0
        for v in self.videos:
            v.state, v.detail, v.share = WAITING, "", 0.0
        self._skipped = 0
        self._fill()
        self.run.start(args)
        self.clock.start()
        self._refresh()
        self.changed.emit()

    _paused_at: float | None = None
    _paused_for = 0.0
    _skipped = 0

    def _event(self, e: dict):
        kind = e["event"]
        if kind == "run_started":
            self.videos = [Video(v["name"], v["path"]) for v in e["videos"]]
            for v in self.videos:
                v.state = WAITING
            self._fill()
        elif kind == "notice":
            self._log(e["text"])
            if e["level"] in ("error", "warning"):
                self._last_error = e["text"]
        elif kind == "run_finished":
            for index, status in e["statuses"].items():      # in case a line was lost
                v = self._video(int(index))
                if v and v.state in (WAITING, TRACKING):
                    v.state = status
        else:
            v = self._video(e.get("index"))
            if v is None:
                return
            if kind == "video_started":
                v.state, v.detail = TRACKING, "Starting…"
            elif kind == "progress" and v.state == TRACKING:
                v.share = min(1.0, e["frame"] / e["total"]) if e["total"] else 0.0
                v.detail = f"{plural(e['tracks'], 'insect')} so far"
            elif kind == "video_finished":
                self._ended(v, e)
                self.changed.emit()
            self._show(self.videos.index(v))
        self._refresh()

    def _ended(self, v: Video, e: dict):
        v.state, v.share = e["status"], 1.0 if e["status"] in FINISHED else v.share
        found = plural(e.get("tracks") or 0, "insect")
        detail, warnings = e.get("detail") or "", e.get("warnings") or []
        v.detail = {run_control.DONE: found + " found",
                    run_control.SKIPPED: "Finished earlier.",
                    run_control.STOPPED: f"{found} saved so far. Will be tracked again from the start.",
                    run_control.NOT_STARTED: ""}.get(v.state, (detail[:1].upper() + detail[1:]).rstrip(".") + ".")
        if v.state == run_control.SKIPPED:
            self._skipped += 1
            if any("different settings" in w for w in warnings):
                v.detail = "Finished earlier, with different settings."
                self._other_settings += 1
        elif warnings and v.state == run_control.DONE:
            v.detail += ". " + "; ".join(warnings)
        for line in (detail, *warnings):
            if line:
                self._log(f"{v.name}: {line}")

    def _video(self, index) -> Video | None:
        return self.videos[index - 1] if isinstance(index, int) and 0 < index <= len(self.videos) else None

    def _log(self, line: str):
        self.log.appendPlainText(line)
        if "error" in line.lower():
            self._last_error = line

    def _pause(self):
        self.run.set_paused(not self.run.paused)
        if self.run.paused:
            self._paused_at = time.monotonic()
        elif self._paused_at:
            self._paused_for += time.monotonic() - self._paused_at
            self._paused_at = None
        self._refresh()
        self.changed.emit()

    def _ask(self, words: str, keep: str, yes: str, then):
        self.question_text.setText(words)
        self.keep_button.setText(keep)
        self.yes_button.setText(yes)
        self._yes = then
        self.question.show()
        self.keep_button.setFocus()

    def _yes(self):
        pass

    def _ask_stop(self):
        if self.run.stopping:
            self._ask("Stop at once? The insects found so far in the current video are lost.", "Wait", "Stop at once",
                      self.run.end_now)
            return
        done = self._count(*FINISHED)
        kept = f"The {plural(done, 'finished video')} {'is' if done == 1 else 'are'} kept. " if done else ""
        self._ask(f"Stop the whole run? {kept}The insects found so far in the current video are saved, and that video "
                  "is tracked again from the start next time.", "Keep going", "Stop", self.stop)

    def _ask_again(self):
        done = self._count(*FINISHED)
        self._ask(f"Track {plural(done, 'finished video')} again with the present settings? The new results replace the "
                  "old ones. Your answers in Review are kept where the same insect is found again.",
                  "Keep the results", "Track again", lambda: self.start(again=True))

    def stop(self):
        """Save what there is, then end. Returns at once; `finished` follows."""
        self.question.hide()
        self.run.stop()
        self._refresh()

    def _finished(self, code: int):
        self.clock.stop()
        self.question.hide()
        stopped = self.run.stopping
        for v in self.videos:                       # only if the run ended without saying how
            if v.state == TRACKING:
                v.state, v.detail = (run_control.STOPPED, "") if stopped else \
                    (run_control.FAILED, "Polytrack ended unexpectedly.")
            elif v.state == WAITING:
                v.state = run_control.NOT_STARTED
        bad = self._count(run_control.FAILED, run_control.INCOMPLETE)
        if stopped:
            self._result, self._result_tone = "Stopped. Press Continue to go on with the videos that are left.", "warn"
        elif code == run_control.EXIT_SETUP:
            self._result, self._result_tone = f"Nothing was tracked. {self._last_error}", "err"
        elif code not in (run_control.EXIT_OK, run_control.EXIT_SOME_FAILED):
            self._result, self._result_tone = f"Polytrack ended unexpectedly. {self._last_error}", "err"
        elif bad:
            self._result, self._result_tone = f"Finished, but {plural(bad, 'video needs', 'videos need')} your attention.", "warn"
        else:
            self._result, self._result_tone = "Next, look at the insects Polytrack was unsure about, or go to the results.", "ok"
        self._fill()
        self._refresh()
        self.changed.emit()
        self.finished.emit(code)

    # ---- showing it
    def _fill(self):
        self.table.setRowCount(len(self.videos))
        for i in range(len(self.videos)):
            self._show(i)

    def _show(self, i: int):
        v = self.videos[i]
        words, tone = WORDS[v.state]
        if v.state == TRACKING and v.share:
            words = f"{words}, {v.share:.0%}"
        for column, value in enumerate((v.name, words, v.detail)):
            item = self.table.item(i, column)
            if item is None:
                item = QTableWidgetItem()
                self.table.setItem(i, column, item)
            item.setText(value)
            item.setToolTip(v.path if column == 0 else value)
            if column == 1:
                item.setForeground(PAL[tone])
        self.table.horizontalHeader().setSectionHidden(2, False)

    def _share(self) -> float:
        ended = (*FINISHED, run_control.FAILED)
        return sum(1.0 if v.state in ended else v.share for v in self.videos) / len(self.videos) if self.videos else 0.0

    def _time_left(self) -> str:
        """From the videos tracked in this run; those that were already done took no time."""
        if self.run.paused:
            return "Paused"
        if self.run.stopping:
            return "Saving what was found…"
        todo = len(self.videos) - self._skipped
        done = self._share() * len(self.videos) - self._skipped
        spent = time.monotonic() - self.started - self._paused_for
        if todo <= 0 or done / todo < 0.01 or spent < 10:
            return "Working out how long this takes…"
        words = duration(spent * (todo - done) / done)
        return f"{words[0].upper()}{words[1:]} left"

    def _refresh(self):
        busy, share = self.busy, self._share()
        done, total = self._count(*FINISHED), len(self.videos)
        self.heading.setText(("Saving…" if self.run.stopping else "Paused" if self.run.paused else "Tracking your videos")
                             if busy else "All videos are tracked" if total and self._count(run_control.INCOMPLETE) == 0 and done == total
                             else "The run is finished" if total and done == total else "Run")
        tone = "text_sec"
        if busy:
            words = "You can keep using your computer. Results are saved after each video."
        elif self._result:
            words, tone = self._result, self._result_tone
        elif self._looking:
            words = "Looking at your videos and results…"
        elif not total:
            words, tone = "There are no videos to track. Choose them in Setup.", "err"
        elif done:
            words = f"{done} of {plural(total, 'video')} done."
        else:
            words = f"{plural(total, 'video')} ready to track."
        if not busy and self._other_settings:
            words += (f" {plural(self._other_settings, 'video was', 'videos were')} tracked with different settings. "
                      "Track them again to make the results comparable.")
            tone = "warn"
        self.lead.setText(words)
        set_tone(self.lead, tone)
        self.percent.setText(f"{int(share * 100)}%")
        self.bar.setValue(int(share * 1000))
        self.left.setText(self._time_left() if busy else "")
        bad = self._count(run_control.FAILED)
        self.summary.setText(f"{done} of {plural(total, 'video')} done" + (f", {bad} did not work" if bad else ""))
        self.pause_button.setVisible(busy)
        self.pause_button.setEnabled(not self.run.stopping)
        self.pause_button.setText("Resume" if self.run.paused else "Pause")
        self.stop_button.setVisible(busy)
        self.stop_button.setText("Stop at once" if self.run.stopping else "Stop")
        left = total - done
        self.start_button.setVisible(not busy and left > 0)
        self.start_button.setText("Continue" if done or self._count(run_control.STOPPED) else "Start")
        self.again_button.setVisible(not busy and done > 0)
        self.next_button.setVisible(not busy and done > 0)
        self.review_button.setVisible(not busy and done > 0)
        self.workers.setEnabled(not busy)
        self.gpus.setEnabled(not busy)

    def _workers_changed(self, *_):
        n = self.workers.value()
        remembered().setValue("workers", n)
        remembered().setValue("gpus", self.gpus.text().strip())
        self.gpu_row.setVisible(n > 1)
        if self.project is not None:
            gpus = f" --gpu-ids {self.gpus.text().strip()}" if n > 1 and self.gpus.text().strip() else ""
            self.command.setText(f'polytrack run "{self.project.path}"' + (f" --workers {n}" if n > 1 else "") + gpus)
            self.command.setCursorPosition(0)

    def _flip_details(self):
        self.details.setVisible(self.details.isHidden())
        self.details_button.setText("Show details" if self.details.isHidden() else "Hide details")
