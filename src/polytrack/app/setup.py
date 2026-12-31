"""Setup: the three questions of a project. Also makes a new one."""

from __future__ import annotations

import copy
import os
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QFrame, QLineEdit, QRadioButton, QVBoxLayout, QWidget,
)

from polytrack.app import project_file
from polytrack.app.parts import (
    Page, Panel, TickBox, button, clear, grid, heading, in_background, length, plural, remembered, row, set_tone, text,
)
from polytrack.config import new_project
from polytrack.uikit import PAL, register_style, rgba
from polytrack.videos import find_videos

MODEL_FILES = "Recognition files (*.pt *.onnx *.pth *.engine);;All files (*)"
SLOW_LIST = 300             # above this many videos, only the first ones are opened to look at them


def look_at_videos(source: str) -> dict:
    """{"count", "seconds", "bad": [names], "checked", "ignored", "nested"}"""
    from polytrack.video_check import check_video
    search = find_videos(source)
    seconds, bad = 0.0, []
    for video in search.videos[:SLOW_LIST]:
        result = check_video(video)
        if not result["ok"]:
            bad.append(Path(video).name)
        elif result["fps"] > 0:
            seconds += result["frames"] / result["fps"]
    return {"count": len(search.videos), "seconds": seconds, "bad": bad,
            "nested": any(Path(v).parent != Path(source) for v in search.videos) and Path(source).is_dir(),
            "checked": min(len(search.videos), SLOW_LIST), "ignored": search.ignored_in_subfolders}


def _can_write(folder: str) -> bool:
    """Whether `folder` can be made and written to. Makes nothing."""
    nearest = Path(folder)
    while not nearest.exists() and nearest != nearest.parent:
        nearest = nearest.parent
    return nearest.is_dir() and os.access(nearest, os.W_OK)


class DropArea(QFrame):
    """Shows the chosen videos; a folder or video can be dropped on it."""

    dropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("drop")
        self.setAcceptDrops(True)
        register_style(self, lambda w: w.setStyleSheet(
            f"#drop {{ border:2px dashed {rgba(PAL['border'])}; border-radius:10px; }}"))

    def dragEnterEvent(self, e):  # noqa: N802
        urls = e.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        self.dropped.emit(e.mimeData().urls()[0].toLocalFile())


# The published starter models, also linked in the README.
STARTER = "https://drive.google.com/drive/folders/1yklR4kOtzVzgwknWcgWC7yKiby1JMjBt?usp=sharing"


class ModelChoice(QWidget):
    """A recognition file, and tick boxes for the kinds it knows."""

    changed = Signal()

    def __init__(self, what: str):
        super().__init__()
        self.what = what                            # "insect" or "flower"
        self.model: str | None = None
        self.names: dict[int, str] | None = None    # None: not read, or unreadable
        self.reading = False
        self._boxes: dict[int, TickBox] = {}
        self._wanted: list[int] | None = None       # None: all of them
        self.touched = False                        # changed by the user since set()
        self._labels: dict[int, str] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.kinds = QVBoxLayout()
        lay.addLayout(self.kinds)
        self.state = text("", size=13)
        self.choose_button = button("Choose recognition file…", self._choose, small=True)
        self.starter_button = button("Download the starter file", lambda: QDesktopServices.openUrl(QUrl(STARTER)), small=True)
        self.starter_button.setToolTip("Opens a web page with a file for honeybees, syrphids, Lepidoptera and vespids, and "
                                       "one for strawberry flowers. Download it, then choose it here.")
        lay.addLayout(row(self.state, self.starter_button, self.choose_button))
        lay.itemAt(1).layout().setStretch(0, 1)
        self._show()

    def set(self, model: str | None, labels: list[str] | None = None, classes: list[int] | None = None) -> None:
        """Without labels and classes, everything the file knows is chosen."""
        self.model, self.names, self.touched = model or None, None, False
        self._wanted = list(classes) if classes is not None else None
        self._labels = dict(zip(classes or [], labels or []))
        self.reading = bool(self.model) and Path(self.model).is_file()
        self._show()
        if self.reading:
            chosen = self.model
            in_background(lambda: new_project.model_class_names(chosen), self._read(chosen))

    def _read(self, model: str):
        def then(names, _error):
            if model == self.model:
                self.names, self.reading = names, False
                self._show()
                self.changed.emit()
        return then

    def _choose(self):
        start = self.model or remembered().value(f"model/{self.what}", "") or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, f"Choose the {self.what} recognition file", str(start), MODEL_FILES)
        if path:
            self.set(path)
            self.touched = True
            self.changed.emit()

    def _show(self):
        clear(self.kinds)
        self._boxes = {}
        file = Path(self.model).name if self.model else ""
        if not self.model:
            words = f"No {self.what} recognition file chosen."
        elif not Path(self.model).is_file():
            words = f"{file} is not where it was: {self.model}"
        elif self.reading:
            words = f"Reading {file}…"
        elif not self.names:
            labels = ", ".join(self._labels.values()) or self.what
            words = (f"Using {file}. The names inside it cannot be read, so what it finds is called “{labels}”. "
                     "You can change that in Settings.")
        else:
            words = f"Using {file} ({plural(len(self.names), 'kind')} of {self.what})."
            for i, name in self.names.items():
                box = TickBox(name.replace("_", " "))
                box.setChecked(self._wanted is None or i in self._wanted)
                box.toggled.connect(self._ticked)
                self._boxes[i] = box
            self.kinds.addLayout(grid(list(self._boxes.values()), 3))
        self.state.setText(words)
        self.starter_button.setVisible(not self.model)
        self.choose_button.setText("Choose another file…" if self.model else "Choose recognition file…")

    def _ticked(self, _on):
        self.touched = True
        self.changed.emit()

    def answer(self) -> tuple[list[str], list[int]]:
        """(labels, classes) chosen."""
        if not self.names:
            classes = self._wanted or [0]
            return [self._labels.get(c, self.what) for c in classes], classes
        classes = [i for i, box in self._boxes.items() if box.isChecked()]
        return [self._labels.get(i) or new_project.label_for(self.names[i]) for i in classes], classes

    def problem(self) -> str:
        if not self.model:
            return f"Choose {'an insect' if self.what == 'insect' else 'a flower'} recognition file."
        if not Path(self.model).is_file():
            return f"The {self.what} recognition file is missing."
        if self.reading:
            return f"Reading the {self.what} recognition file…"
        if self.names and not self.answer()[1]:
            return f"Tick at least one kind of {self.what}."
        return ""


class SetupPage(Page):
    title = "Setup"

    def __init__(self, window):
        super().__init__(window)
        self.videos = ""
        self.output = ""
        self._output_chosen = self._name_chosen = False
        self.info: dict | None = None
        self.box.addWidget(self._title("New project"))
        self.lead = text("Three questions, then a quick check on one of your videos.")
        self.box.addWidget(self.lead)

        videos = Panel("Where are your videos?", "Choose a folder, or drop one here. Your videos are never changed.")
        drop = DropArea()
        drop.dropped.connect(self.set_videos)
        inside = row(spacing=12)
        inside.setContentsMargins(14, 12, 14, 12)
        words = QVBoxLayout()
        self.videos_name = text("No videos chosen yet", tone="text_pri", size=15, bold=True)
        self.videos_state = text("", size=13)
        words.addWidget(self.videos_name)
        words.addWidget(self.videos_state)
        inside.addLayout(words, 1)
        self.folder_button = button("Choose a folder…", self._choose_folder, small=True)
        inside.addWidget(self.folder_button)
        inside.addWidget(button("One video…", self._choose_video, small=True))
        drop.setLayout(inside)
        videos.box.addWidget(drop)
        self.box.addWidget(videos)

        insects = Panel("What are you looking for?",
                        "A recognition file (also called a model) has learned what your insects look like. "
                        "The names below come from it.")
        self.by_kind = QRadioButton("Particular insects")
        self.by_movement = QRadioButton("Anything that moves")
        self.insect_kind = self._pair(insects, self.by_kind, self.by_movement)
        self.insects = ModelChoice("insect")
        insects.box.addWidget(self.insects)
        self.movement_note = text("No recognition file needed. Polytrack follows everything that moves, including "
                                  "leaves in the wind, and cannot tell which insect it is.", size=13)
        insects.box.addWidget(self.movement_note)
        self.box.addWidget(insects)

        flowers = Panel("Do you want to record flower visits?",
                        "Polytrack finds the flowers and notes when an insect is on one.")
        self.flowers_no, self.flowers_yes = QRadioButton("No"), QRadioButton("Yes")
        self.flower_kind = self._pair(flowers, self.flowers_no, self.flowers_yes)
        self.flowers = ModelChoice("flower")
        flowers.box.addWidget(self.flowers)
        self.annotated_note = text("The flower positions come from files made by hand. Settings has the details.", size=13)
        flowers.box.addWidget(self.annotated_note)
        self.box.addWidget(flowers)

        save = Panel()
        self.name = QLineEdit()
        self.name.setAccessibleName("Project name")
        self.name.setMinimumWidth(260)
        self.name.textEdited.connect(self._name_edited)
        self.name_row = QWidget()
        name_box = row(text("Project name", tone="text_pri", bold=True), self.name, None)
        name_box.setContentsMargins(0, 0, 0, 0)
        self.name_row.setLayout(name_box)
        save.box.addWidget(self.name_row)
        self.output_state = text("", size=13)
        self.output_button = button("Change…", self._choose_output, small=True)
        where = row(self.output_state, self.output_button)
        where.setStretch(0, 1)
        save.box.addLayout(where)
        self.box.addWidget(save)

        self.problem = text("", tone="text_sec", size=13)
        self.done_button = button("Check on one video", self.finish, "primary")
        end = row(self.problem, self.done_button)
        end.setStretch(0, 1)
        self.box.addLayout(end)
        self.box.addStretch(1)

        for group in (self.insect_kind, self.flower_kind):
            group.buttonToggled.connect(lambda _b, _on: self._refresh())
        self.insects.changed.connect(self._refresh)
        self.flowers.changed.connect(self._refresh)

    def _title(self, words):
        self.heading = heading(words)
        return self.heading

    def _pair(self, panel, *buttons) -> QButtonGroup:
        group = QButtonGroup(self)
        for b in buttons:
            group.addButton(b)
        panel.box.addLayout(row(*buttons, None, spacing=22))
        return group

    # ---- loading
    def start_new(self) -> None:
        self.project = None
        self._output_chosen = self._name_chosen = False
        self.heading.setText("New project")
        self.videos, self.output, self.info = "", "", None
        self.name.setText("")
        for what, choice in (("insect", self.insects), ("flower", self.flowers)):
            last = remembered().value(f"model/{what}", "") or ""
            choice.set(last if last and Path(last).is_file() else None)
        self.by_kind.setChecked(True)
        self.flowers_no.setChecked(True)
        self._describe_videos()
        self._refresh()

    def load(self, project) -> None:
        super().load(project)
        self._loaded = project.config
        self.heading.setText("Setup")
        self._output_chosen = True
        insects, flowers = project.config["insect_tracking"], project.config["flower_tracking"]
        dl = project.get(*project_file.DL) or {}
        known = project.finds_kinds
        self.insects.set(dl.get("model") if known else None, insects.get("labels") if known else None,
                         insects.get("classes") if known else None)
        (self.by_kind if known else self.by_movement).setChecked(True)
        self._annotated = flowers.get("position_source") == "annotation" and bool(flowers.get("annotation_directory"))
        used = bool(flowers.get("track")) and not self._annotated
        self.flowers.set((flowers.get("detector_properties") or {}).get("model") if used else None,
                         flowers.get("labels") if used else None, flowers.get("classes") if used else None)
        (self.flowers_yes if flowers.get("track") else self.flowers_no).setChecked(True)
        self.output = project.output
        self.set_videos(project.source)
        self._before = self._choices()

    _annotated = False
    _before: tuple = ()
    _loaded: dict | None = None                     # the settings this form was filled from

    def set_videos(self, path: str) -> None:
        self.videos, self.info = str(path), None
        if not self._output_chosen and path:
            self.output = str(new_project.default_output(path))
            if not _can_write(self.output):          # the top folder of a camera card, for example
                from polytrack.resources import user_config_dir
                self.output = str(user_config_dir() / Path(self.output).name)
        if self.project is None and not self._name_chosen and path:
            self.name.setText(Path(path).stem if Path(path).is_file() else Path(path).name)
        self._describe_videos()
        self._refresh()
        if path:
            def then(info, _error, asked=self.videos):
                if asked == self.videos:
                    self.info = info
                    self._describe_videos()
                    self._refresh()
            in_background(lambda: look_at_videos(path), then)

    def _describe_videos(self):
        self.videos_name.setText(Path(self.videos).name if self.videos else "No videos chosen yet")
        self.videos_name.setToolTip(self.videos)
        self.folder_button.setText("Choose another folder…" if self.videos else "Choose a folder…")
        tone, words = "text_sec", ""
        if self.videos and self.info is None:
            words = "Looking at the videos…"
        elif self.info and not self.info["count"]:
            tone, words = "err", ("There are no videos here." if Path(self.videos).exists()
                                  else f"This folder is not there any more: {self.videos}")
        elif self.info:
            i = self.info
            more = " or more" if i["checked"] < i["count"] else ""
            words = f"{plural(i['count'], 'video')}, {length(i['seconds'] / 60)}{more}."
            if i["bad"]:
                tone = "warn"
                names = ", ".join(i["bad"][:3]) + (" and others" if len(i["bad"]) > 3 else "")
                words += f" {plural(len(i['bad']), 'video')} cannot be opened: {names}."
            if i["ignored"]:
                tone = "warn"
                words += (f" {plural(i['ignored'], 'video')} in folders inside this one will not be tracked, because "
                          "this folder has videos of its own.")
        self.videos_state.setText(words)
        self.videos_state.setVisible(bool(words))
        set_tone(self.videos_state, tone)

    # ---- choosing
    def _choose_folder(self):
        start = self.videos if Path(self.videos or "-").is_dir() else remembered().value("videos", "") or str(Path.home())
        path = QFileDialog.getExistingDirectory(self, "Where are your videos?", str(start))
        if path:
            self.set_videos(path)

    def _choose_video(self):
        from polytrack.videos import VIDEO_SUFFIXES
        kinds = " ".join(f"*{s} *{s.upper()}" for s in sorted(VIDEO_SUFFIXES))
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video", self.videos or str(Path.home()), f"Videos ({kinds})")
        if path:
            self.set_videos(path)

    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "Where should the results go?", str(
            next((p for p in (Path(self.output or Path.home()), *Path(self.output or Path.home()).parents) if p.is_dir()), "")))
        if path:
            self.output, self._output_chosen = path, True
            self._refresh()

    def _name_edited(self, _text):
        self._name_chosen = True
        self._refresh()

    # ---- the state of the form
    def _new_file(self) -> Path:
        """The project file: beside the videos, so that the folder can be moved
        or shared as a whole. In the home folder if nothing can be written there."""
        from polytrack.resources import user_config_dir
        name = "".join(c for c in self.name.text().strip() if c not in '\\/:*?"<>|').strip(". ")
        beside = Path(self.videos).resolve().parent
        folder = beside if os.access(beside, os.W_OK) and beside != beside.parent else user_config_dir()
        return folder / f"{name}.yaml"

    def _problem(self) -> str:
        if not self.videos:
            return "Choose your videos to begin."
        if self.info is None:
            return "Looking at the videos…"
        if not self.info["count"]:
            return "Choose a folder that contains videos."
        if len(self.info["bad"]) == self.info["count"]:
            return "None of these videos can be opened."
        if self.output and not _can_write(self.output):
            return f"Results cannot be saved in {self.output}. Choose another folder."
        if not self.output and self.project is not None and self.info["nested"]:
            return "Choose a folder for the results."
        if self.by_kind.isChecked() and self.insects.problem():
            return self.insects.problem()
        if self.flowers_yes.isChecked() and not self._keeps_annotations() and self.flowers.problem():
            return self.flowers.problem()
        if self.project is None:
            if not self._new_file().stem:
                return "Give the project a name."
            if self._new_file().exists():
                return f"There is already a project called {self._new_file().stem} here. Choose another name."
        return ""

    def _keeps_annotations(self) -> bool:
        return self.project is not None and self._annotated and not self.flowers.model

    def _refresh(self):
        kinds, visits = self.by_kind.isChecked(), self.flowers_yes.isChecked()
        self.insects.setVisible(kinds)
        self.movement_note.setVisible(not kinds)
        self.flowers.setVisible(visits)
        self.annotated_note.setVisible(visits and self._keeps_annotations())
        self.name_row.setVisible(self.project is None)
        self.output_state.setText(f"Results will be saved in {self.output}" if self.output
                                  else "Results will be saved beside the videos." if self.videos else
                                  "Results are saved beside your videos unless you choose another folder.")
        if self.project is None and self.output and (Path(self.output) / "Polytrack").is_dir():
            self.output_state.setText(self.output_state.text() + ". It already holds results, which this project will "
                                      "share. Choose another folder to keep them apart.")
        self.output_button.setEnabled(bool(self.videos))
        problem = self._problem()
        self.problem.setText(problem)
        self.done_button.setEnabled(not problem)
        busy = self.window_.busy and self.project is not None
        if busy:
            self.problem.setText("The project is being tracked. Its setup can be changed when that is finished.")
            self.done_button.setEnabled(False)
        self.changed.emit()

    def enter(self):
        if self.project is not None and self.project.config is not self._loaded:
            self.load(self.project)                  # changed in Settings or Check, or not saved here
        self._refresh()

    def note(self):
        if self.project is None:
            return False, "In progress"
        if self.info is None:
            return False, "Looking at the videos…"
        return (not self._problem(), plural(self.info["count"], "video") if self.info["count"] else "No videos")

    # ---- saving
    def _answers(self) -> dict:
        kinds, visits = self.by_kind.isChecked(), self.flowers_yes.isChecked()
        return {"videos": self.videos, "output": self.output,
                "insects": (self.insects.model, *self.insects.answer()) if kinds else (None, [], []),
                "flowers": "annotated" if visits and self._keeps_annotations() else
                (self.flowers.model, *self.flowers.answer()) if visits else (None, [], [])}

    def _choices(self) -> tuple:
        return self.by_kind.isChecked(), self.flowers_yes.isChecked()

    def _save_existing(self) -> bool:
        """Write what was changed here, and nothing else."""
        now, config = self._answers(), copy.deepcopy(self.project.config)
        kinds, visits = self._choices()
        insects = kinds != self._before[0] or (kinds and self.insects.touched)
        flowers = visits != self._before[1] or (visits and self.flowers.touched)
        # What is not complete yet cannot be saved, but the folders still can.
        problem = ""
        if insects and kinds and self.insects.problem():
            problem, insects = self.insects.problem(), False
        if flowers and visits and not self._keeps_annotations() and self.flowers.problem():
            problem, flowers = self.flowers.problem(), False
        if problem and not self.window_.may_discard(f"{problem} Without that, this change is not saved."):
            return False
        for key in ("source", "output"):
            value = now["videos" if key == "source" else key]
            if value != str(config["directories"].get(key) or ""):
                config["directories"][key] = value
        if insects:
            project_file.set_insects(config, *now["insects"])
        if flowers and now["flowers"] == "annotated":
            project_file.use_annotated_flowers(config)
        elif flowers:
            project_file.set_flowers(config, *now["flowers"])
        if config != self.project.config and not self.window_.save_project(config, leaving=True):
            return False
        self._before, self.insects.touched, self.flowers.touched = (kinds, visits), False, False
        saved = config == self.project.config and not problem
        self._loaded = self.project.config if saved else None     # None: show what is saved when coming back
        return True

    def leave(self) -> bool:
        if self.project is not None and not self.window_.busy:
            return self._save_existing()
        return True

    def finish(self) -> None:
        now = self._answers()
        for what in ("insect", "flower"):
            chosen = now[f"{what}s"]
            if isinstance(chosen, tuple) and chosen[0]:
                remembered().setValue(f"model/{what}", chosen[0])
        remembered().setValue("videos", str(Path(self.videos).parent))
        if self.project is not None:
            self.window_.go("check")                 # leave() saves
            return
        answers = {}
        if now["insects"][0]:
            answers.update(zip(("model", "labels", "classes"), now["insects"]))
        if now["flowers"][0]:
            answers.update(zip(("flower_model", "flower_labels", "flower_classes"), now["flowers"]))
        path = self._new_file()
        try:
            new_project.write(path, new_project.settings(self.videos, self.output, **answers))
        except OSError as exc:
            self.problem.setText(f"The project could not be saved in {path.parent}: {exc.strerror}")
            return
        if self.window_.open_project(path):
            self.window_.go("check")
