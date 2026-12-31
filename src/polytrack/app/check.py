"""Check: tracks a few seconds of one video and shows the result, before the long run."""

from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path

import yaml
from PySide6.QtWidgets import QButtonGroup, QProgressBar, QVBoxLayout

from polytrack.app import project_file
from polytrack.app.clip import Player, Track
from polytrack.app.parts import (
    ChoiceButton, Page, Panel, button, clock, heading, in_background, plural, remembered, row, set_tone, text,
)
from polytrack.config.schema import SCHEMA
from polytrack.run_control import DONE, INCOMPLETE
from polytrack.run_process import RunProcess
from polytrack.validation.configpath import get_path

SECONDS = 20
PLACES = (0.35, 0.65, 0.15, 0.8, 0.5, 0.0)      # where in the video to look, in this order
MOST = 3                                       # steps of "Missing insects" or "Too many false ones"

QUESTIONS = (("right", "Looks right", "Every insect is followed"),
             ("missing", "Missing insects", "Some have no box"),
             ("false", "Too many false ones", "Boxes on leaves or shadows"),
             ("windy", "Windy site", "Plants are moving a lot"))


def differences(before: dict, after: dict) -> list[str]:
    """What was changed, in the words of the Settings screen."""
    def words(value):
        if isinstance(value, bool):
            return "on" if value else "off"
        if isinstance(value, list):
            value = sorted(set(value)) if all(isinstance(v, (int, float)) for v in value) and len(set(value)) == 1 else value
            return ", ".join(words(v) for v in value)
        return "not set" if value is None else f"{value:g}" if isinstance(value, (int, float)) else str(value)

    found = []
    for field in SCHEMA:
        a, b = get_path(before, list(field.path)), get_path(after, list(field.path))
        if a != b:
            found.append(f"{field.label}: {words(a)} → {words(b)}")
    return found


class CheckPage(Page):
    title = "Check"

    def __init__(self, window):
        super().__init__(window)
        self.run = RunProcess(self)
        self.run.event.connect(self._event)
        self.run.text.connect(self._line)
        self.run.finished.connect(self._finished)
        self._folder: str | None = None
        self._again = False
        self._reset()

        self.heading = heading("Does this look right?")
        self.lead = text("")
        self.box.addWidget(self.heading)
        self.box.addWidget(self.lead)

        self.ignore_button = button("Ignore an area", self._ignore, small=True)
        self.player = Player(self.ignore_button)
        self.player.view.area_drawn.connect(self._area_drawn)
        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(self.player, 1)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName("Progress of the check")
        self.state = text("", size=13)
        left.addWidget(self.bar)
        left.addWidget(self.state)

        side = Panel("What do you see?")
        side.setMinimumWidth(230)
        side.setMaximumWidth(360)
        self.buttons = {}
        group = QButtonGroup(self)
        for key, title, note in QUESTIONS:
            b = ChoiceButton(title, note)
            b.clicked.connect(lambda _=False, k=key: self._answer(k))
            group.addButton(b)
            self.buttons[key] = b
            side.box.addWidget(b)
        self.message = text("", tone="text_pri")
        side.box.addWidget(self.message)
        self.changes = text("", size=12)
        side.box.addWidget(self.changes)
        self.undo_button = button("Go back to the original settings", self._undo, "link", small=True)
        side.box.addLayout(row(self.undo_button, None))
        side.box.addStretch(1)
        self.player.view.drawing_cancelled.connect(self._refresh)
        middle = row(left, side, spacing=20)
        middle.setStretch(0, 3)
        middle.setStretch(1, 2)
        self.box.addLayout(middle, 1)

        self.other_button = button("Try another part of the video", self._elsewhere)
        self.good_button = button("Looks good, run all videos", self._accept, "primary")
        self.box.addLayout(row(None, self.other_button, self.good_button))

    def _reset(self):
        self.sensitivity, self.windy = 0, False
        self.zone: list[int] | None = None          # None: as in the project
        self.base: dict | None = None
        self.place = 0
        self.video: str | None = None
        self.seen: tuple[int, int] | None = None    # first and last frame shown
        self.count: int | None = None
        self._shown_for: dict | None = None         # the settings of the result on screen
        self._lines: list[str] = []

    # ---- coming and going
    def load(self, project):
        super().load(project)
        self.run.end_now()
        self._again = False
        self._reset()
        self.player.show_words("")

    def enter(self):
        if self.project.config != self.base:        # changed in Setup or Settings
            self._reset()
            self.base = copy.deepcopy(self.project.config)
        self._refresh()
        if self._shown_for != self._wanted():
            self._start()                            # ends a check of other settings first

    def leave(self):
        self.player.view.pause()
        return True

    def close_down(self):
        self._again = False
        self.run.end_now()

    def _accepted(self) -> bool:
        return remembered().value(f"checked/{self._key()}", "") == self._what_was_checked()

    def _what_was_checked(self) -> str:
        return f"{self.project.fingerprint()} {self.project.source}"

    def _key(self) -> str:
        return str(self.project.path).replace("/", "|").replace("\\", "|")

    def note(self):
        if self.project is None:
            return False, "After setup"
        if self.run.running:
            return False, "Checking…"
        if self._accepted():
            return True, "Looks good"
        return False, "Changed since" if remembered().value(f"checked/{self._key()}", "") else "Not done yet"

    # ---- the short run
    def _wanted(self) -> dict:
        return project_file.adjusted(self.base, self.sensitivity, self.windy, self.zone)

    def _start(self):
        if self.run.running:                        # begin anew as soon as this one has ended
            self._again = True
            self.run.end_now()
            return
        if self.window_.busy:
            self.player.show_words("Your videos are being tracked. The check is available when that is finished.")
            self._refresh()
            return
        from polytrack.video_check import check_video
        videos = self.project.videos
        self._lines = []
        info = None
        for video in ([self.video] if self.video in videos else []) + videos[:20]:
            info = check_video(video)
            if info["ok"]:
                break
        if not info or not info["ok"]:
            self._failed("None of the videos can be opened. Look at them in Setup.")
            return
        self.video = info["path"]
        fps = info["fps"] or 25
        length = max(1, round(SECONDS * fps))
        latest = max(0, info["frames"] - length)
        first = 1 + int(latest * PLACES[self.place % len(PLACES)])
        self.seen, self._fps = (first, min(first + length - 1, info["frames"] or first + length - 1)), fps

        config = self._shown_for = self._wanted()
        config = copy.deepcopy(config)
        self._folder = tempfile.mkdtemp(prefix="polytrack-check-")
        config["directories"] = {"source": self.video, "output": self._folder}
        config["output"].update(save=False, show=False, save_insect_snapshots=False)
        settings = Path(self._folder) / "check.yaml"
        settings.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.player.show_words("Tracking…" if not self.project.finds_kinds else
                               "Tracking… The first time, reading the recognition file can take a minute.")
        self.bar.setRange(0, 0)                     # busy, until there is something to count
        self.run.start(["--config", str(settings), "--override-output",
                        "--start-frame", str(first), "--max-frames", str(length)])
        self._refresh()

    def _event(self, e: dict):
        if e["event"] == "progress" and self.seen:
            first, last = self.seen
            self.bar.setRange(0, max(1, last - first + 1))
            self.bar.setValue(e["frame"] - first + 1)
        elif e["event"] == "video_finished":
            self._outcome = e
        elif e["event"] == "notice" and e["level"] == "error":
            self._lines.append(e["text"])

    _outcome: dict | None = None

    def _line(self, line: str):
        self._lines = [*self._lines[-30:], line]

    def _finished(self, code: int):
        outcome, self._outcome = self._outcome, None
        folder, self._folder = self._folder, None
        if self._again or folder is None or self.project is None:
            shutil.rmtree(folder or "", ignore_errors=True)
            if self._again:
                self._again = False
                self._start()
            return
        if not outcome or outcome["status"] not in (DONE, INCOMPLETE):
            shutil.rmtree(folder, ignore_errors=True)
            self._failed((outcome or {}).get("detail") or "\n".join(self._lines[-3:]) or
                         f"Polytrack ended unexpectedly (code {code}).")
            return

        def read():
            from polytrack import tables
            try:
                root = Path(folder) / "Polytrack"
                found = tables.collect(root)["insects"]
                return [Track.read(root / t["video"] / t["file"], (t["species"] or "insect").replace("-", " "),
                                   t["confirmed"] == "yes") for t in found]
            finally:
                shutil.rmtree(folder, ignore_errors=True)

        def show(tracks, error, video=self.video, asked=self._shown_for):
            if self.run.running or self.seen is None or video != self.video or asked is not self._shown_for:
                return
            if error is not None:
                self._failed(f"The result could not be read: {error}")
                return
            before, self.count = self.count, len(tracks)
            self.compared = None if before is None or not self._comparing else self.count - before
            self._comparing = False
            self.player.open(self.video, *self.seen, [t for t in tracks if len(t.points)])
            self._show_zone()
            self._refresh()

        in_background(read, show)

    compared: int | None = None
    _comparing = False

    def _failed(self, words: str):
        self._shown_for = None
        self.count = None
        self.player.show_words(f"The check did not work.\n\n{words}")
        self._refresh()

    # ---- answers
    def _answer(self, key: str):
        self.answer = key
        if key == "missing":
            self.sensitivity = min(MOST, self.sensitivity + 1)
        elif key == "false":
            self.sensitivity = max(-MOST, self.sensitivity - 1)
        elif key == "windy":
            self.windy = True
        self._again_if_changed()

    answer = ""

    def _again_if_changed(self):
        if self._wanted() != self._shown_for:
            self._comparing = self.count is not None
            self._start()
        self._refresh()

    def _undo(self):
        self.sensitivity, self.windy, self.zone, self.answer = 0, False, None, ""
        self._again_if_changed()

    def _elsewhere(self):
        """Another part, and after going through all of those, another video."""
        self.place += 1
        if self.place % len(PLACES) == 0:
            videos = self.project.videos
            if self.video in videos:
                self.video = videos[(videos.index(self.video) + 1) % len(videos)]
        self.count, self.compared, self._shown_for = None, None, None
        self._start()

    def _current_zone(self) -> list[int]:
        zones = (self._wanted()["insect_tracking"].get("spatial_filtering") or {}) if self.base else {}
        return list(zones.get("exclude_zone_coord") or []) if zones.get("use_exclude_zone") else []

    def _show_zone(self):
        self.player.view.zone = self._current_zone() or None
        self.player.view.update()

    def _ignore(self):
        if self._current_zone():
            self.zone = []
            self._again_if_changed()
        elif self.player.view.drawing:
            self.player.view.stop_drawing()
            self._refresh()
        else:
            self.player.view.pause()
            self.player.view.start_drawing()
            self.player.view.setFocus()              # so that Esc reaches it
            self._refresh()

    def _area_drawn(self, area: list):
        self.zone = area
        self._again_if_changed()

    def _accept(self):
        config = self._wanted()
        if config != self.project.config and not self.window_.save_project(config):
            return
        self.base = copy.deepcopy(self.project.config)
        self.sensitivity, self.windy, self.zone = 0, False, None
        self._shown_for = self._wanted()
        remembered().setValue(f"checked/{self._key()}", self._what_was_checked())
        self.changed.emit()
        self.window_.go("run")
        self.window_.run_page.start()

    # ---- words
    def _refresh(self):
        running, view = self.run.running, self.player.view
        self.bar.setVisible(running)
        shown = not running and self.count is not None
        if self.video and self.seen:
            a, b = ((n - 1) / self._fps for n in self.seen)
            self.lead.setText(f"{'Polytrack is tracking' if running else 'Polytrack tracked'} {clock(a)} to {clock(b)} of "
                              f"{Path(self.video).name}. Every insect should have a box and a path.")
        else:
            self.lead.setText("Polytrack tracks a few seconds of one video, so that you can see whether it works.")
        self.state.setVisible(shown)
        if shown:
            words = f"{plural(self.count, 'insect')} found." if self.count else \
                "Nothing was found here. If there are insects, choose “Missing insects”. If not, try another part."
            if self.count and self.project.finds_kinds:
                words += " Yellow: recognised as an insect. Blue: unsure, for you to look at in Review."
            self.state.setText(words)
        for key, b in self.buttons.items():
            b.setEnabled(shown)
            b.setChecked(key == self.answer)
        self.buttons["missing"].setEnabled(shown and self.sensitivity < MOST)
        self.buttons["false"].setEnabled(shown and self.sensitivity > -MOST)
        self.ignore_button.setEnabled(shown and view._frame is not None)
        self.ignore_button.setText("Remove ignored area" if self._current_zone() else
                                   "Cancel" if view.drawing else "Ignore an area")
        self.message.setText(self._message(running, shown))
        changed = differences(self.base, self._wanted()) if self.base else []
        self.changes.setText("Changed settings: " + "; ".join(changed) if changed else "")
        self.changes.setVisible(bool(changed))
        self.undo_button.setVisible(bool(changed))
        self.other_button.setEnabled(not running and not self.window_.busy)
        self.good_button.setEnabled(shown and not self.window_.busy)
        set_tone(self.message, "text_pri")
        self.changed.emit()

    def _message(self, running: bool, shown: bool) -> str:
        if self.player.view.drawing:
            return "Drag a box over the part of the picture to ignore. Press Esc to cancel."
        what = {"missing": "Polytrack now accepts fainter insects",
                "false": "Polytrack now asks for stronger evidence before it counts an insect",
                "windy": "Polytrack now ignores more of the swaying. Very small insects may be harder to find"
                }.get(self.answer, "")
        if running:
            return f"{what}. Checking this clip again…" if what else "Checking…"
        if not shown:
            return ""
        if self.answer == "right":
            return f"Good. These settings will be used for {plural(len(self.project.videos), 'video')}."
        if not what:
            return "Watch the clip, then choose what fits best."
        if self.compared is None:
            return f"{what}."
        result = "no change in this clip" if self.compared == 0 else \
            f"{abs(self.compared)} {'more' if self.compared > 0 else 'fewer'} found in this clip"
        limit = " This is as far as this choice goes." if abs(self.sensitivity) == MOST and self.answer != "windy" else ""
        return f"{what}: {result}. Choose it again to go further.{limit}" if not limit and self.answer != "windy" \
            else f"{what}: {result}.{limit}"
