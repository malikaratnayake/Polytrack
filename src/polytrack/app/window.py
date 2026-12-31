"""The app's window: Home, or an open project with its steps on the left."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, QStandardPaths, Qt
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QColor
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QStackedWidget, QVBoxLayout, QWidget,
)

from polytrack import __version__, uikit
from polytrack.app.check import CheckPage
from polytrack.app.home import Home, remember_project
from polytrack.app.parts import ChoiceButton, button, in_background, remembered, row, text
from polytrack.app.project_file import Project
from polytrack.app.results import ResultsPage
from polytrack.app.review import ReviewPage
from polytrack.app.run import RunPage
from polytrack.app.settings import SettingsPage
from polytrack.app.setup import SetupPage
from polytrack.uikit import PAL, register_style, rgba

DOCS = "https://github.com/malikaratnayake/Polytrack#readme"


def logo(size: int = 56) -> QPixmap:
    picture = QPixmap(size, size)
    picture.fill(Qt.GlobalColor.transparent)
    p = QPainter(picture)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 28, size / 28)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#f4b81c"))
    p.drawRoundedRect(QRectF(0, 0, 28, 28), 7, 7)
    path = QPainterPath()
    path.moveTo(6, 20)
    path.cubicTo(9, 8, 14, 22, 17, 12)
    pen = QPen(QColor("#1b2420"), 2.4)
    pen.setDashPattern([1.3, 1.1])
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#1b2420"))
    p.drawEllipse(QRectF(15.4, 5.4, 7.2, 7.2))
    p.end()
    return picture


class StepButton(ChoiceButton):
    """A step in the sidebar. The tick appears only when the step is really finished."""

    def __init__(self, title: str):
        super().__init__(title, "", "step")
        self.done = False
        self.words = title
        self.layout().setContentsMargins(42, 7, 8, 7)

    def set_state(self, done: bool, note: str):
        self.done = done
        self.set_words(self.words, note)
        self.setAccessibleName(f"{self.words}, {'finished' if done else 'not finished'}. {note}")
        self.update()

    def paintEvent(self, e):  # noqa: N802
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QRectF(13, self.height() / 2 - 9, 18, 18)
        p.setPen(QPen(PAL["accent"] if self.done or self.isChecked() else PAL["text_dim"], 1.5))
        p.setBrush(PAL["accent"] if self.done else Qt.BrushStyle.NoBrush)
        p.drawEllipse(c)
        if self.done:
            tick = QPainterPath()
            tick.moveTo(c.x() + 5, c.y() + 9.4)
            tick.lineTo(c.x() + 8, c.y() + 12.4)
            tick.lineTo(c.x() + 13, c.y() + 6.2)
            p.setPen(QPen(PAL["on_accent"], 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(tick)
        elif self.isChecked():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(PAL["accent"])
            p.drawEllipse(c.adjusted(5, 5, -5, -5))


STEPS = ("setup", "check", "run", "review", "results")


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Polytrack")
        self.setWindowIcon(QIcon(logo(256)))
        self.setMinimumSize(980, 660)
        self.resize(1240, 820)
        self.project: Project | None = None
        self.here = "home"
        self._quit_when_finished = False
        self._review_tools: QWidget | None = None

        self.setup_page, self.check_page, self.run_page = SetupPage(self), CheckPage(self), RunPage(self)
        self.review_page, self.results_page, self.settings_page = ReviewPage(self), ResultsPage(self), SettingsPage(self)
        self.pages = {"setup": self.setup_page, "check": self.check_page, "run": self.run_page,
                      "review": self.review_page, "results": self.results_page, "settings": self.settings_page}
        self.home = Home(self)

        work = QWidget()
        lay = QHBoxLayout(work)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._sidebar())
        self.stack = QStackedWidget()
        for page in self.pages.values():
            self.stack.addWidget(page)
            page.changed.connect(self.update_steps)
        lay.addWidget(self.stack, 1)
        self.outer = QStackedWidget()
        self.outer.addWidget(self.home)
        self.outer.addWidget(work)
        self.setCentralWidget(self.outer)
        self._menus()

        self.run_page.finished.connect(self._run_finished)
        self.home.refresh()
        self.home.new_button.setFocus()

    # ---- building
    def _sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("side")
        side.setFixedWidth(232)
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        register_style(side, lambda w: (w.setStyleSheet(f"#side {{ background:{rgba(PAL['bg1'])}; }}"),
                                        w.setFixedWidth(round(232 * min(1.4, max(1.0, uikit.TEXT_SCALE))))))
        lay = QVBoxLayout(side)
        lay.setContentsMargins(12, 18, 12, 18)
        lay.setSpacing(4)
        mark = QLabel()
        picture = logo(56)
        picture.setDevicePixelRatio(2)
        mark.setPixmap(picture)
        self.home_button = button("Polytrack", self.go_home, "link")
        self.home_button.setToolTip("Back to Home")
        self.home_button.setAccessibleName("Polytrack: back to Home")
        lay.addLayout(row(mark, self.home_button, None, spacing=4))
        lay.addSpacing(10)
        lay.addWidget(text("Project", size=12))
        self.project_name = text("", tone="text_pri", size=15, bold=True)
        lay.addWidget(self.project_name)
        lay.addSpacing(8)
        self.steps: dict[str, StepButton] = {}
        for key in STEPS:
            b = StepButton(self.pages[key].title)
            b.clicked.connect(lambda _=False, k=key: self._step_clicked(k))
            self.steps[key] = b
            lay.addWidget(b)
        lay.addStretch(1)
        self.settings_button = ChoiceButton("Settings", "", "step")
        self.settings_button.clicked.connect(lambda _=False: self._step_clicked("settings"))
        lay.addWidget(self.settings_button)
        return side

    def _menus(self):
        def action(menu, words, do, keys=None):
            a = QAction(words, self)
            if keys:
                a.setShortcut(QKeySequence(keys))
            a.triggered.connect(lambda _=False: do())
            menu.addAction(a)
            return a

        file = self.menuBar().addMenu("File")
        action(file, "New project…", self.new_project, QKeySequence.StandardKey.New)
        action(file, "Open a project…", self.choose_project, QKeySequence.StandardKey.Open)
        action(file, "Home", self.go_home, "Ctrl+Shift+H")
        file.addSeparator()
        action(file, "Quit Polytrack", self.close, QKeySequence.StandardKey.Quit)
        view = self.menuBar().addMenu("View")
        group = QActionGroup(self)
        for words, mode in (("Follow the system", "auto"), ("Light", "light"), ("Dark", "dark")):
            a = action(view, words, lambda m=mode: self._theme(m))
            a.setCheckable(True)
            a.setChecked((uikit.THEME.mode if uikit.THEME else "auto") == mode)
            group.addAction(a)
        view.addSeparator()
        action(view, "Larger text", lambda: self._text_size(uikit.TEXT_SCALE + 0.1), QKeySequence.StandardKey.ZoomIn)
        action(view, "Smaller text", lambda: self._text_size(uikit.TEXT_SCALE - 0.1), QKeySequence.StandardKey.ZoomOut)
        action(view, "Normal text", lambda: self._text_size(1.0), "Ctrl+0")
        tools = self.menuBar().addMenu("Tools")
        self.tools_action = action(tools, "Improve the detection from your answers…", self.open_review_tools)
        helps = self.menuBar().addMenu("Help")
        action(helps, "Polytrack guide", lambda: self._open_docs())
        action(helps, "About Polytrack", lambda: QMessageBox.about(
            self, "About Polytrack", f"Polytrack {__version__}\n\nTracks insects and records their visits to flowers."))

    @staticmethod
    def _open_docs():
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl(DOCS))

    def _theme(self, mode: str):
        remembered().setValue("theme", mode)
        if uikit.THEME:
            uikit.THEME.set_mode(mode)

    def _text_size(self, scale: float):
        if uikit.THEME:
            uikit.THEME.set_text_scale(scale)
            remembered().setValue("text_scale", uikit.TEXT_SCALE)

    # ---- projects
    @property
    def busy(self) -> bool:
        return self.run_page.busy

    def _free(self) -> bool:
        """False, with a message, while the open project is being tracked."""
        if self.busy:
            QMessageBox.information(self, "Your videos are being tracked",
                                    f"“{self.project.name}” is being tracked. Wait until it is finished, or stop it in "
                                    "Run, before you open another project.")
        return not self.busy

    def new_project(self):
        if not self._free() or not self._leave():
            return
        self._close_tools()
        self.check_page.close_down()
        self.project = None
        self.setup_page.start_new()
        self.project_name.setText("New project")
        self.outer.setCurrentIndex(1)
        self._show("setup")
        self.setup_page.folder_button.setFocus()

    def choose_project(self):
        if not self._free():
            return
        from polytrack.resources import user_config_dir
        start = remembered().value("project_folder", "") or (user_config_dir() if user_config_dir().is_dir() else Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Open a project", str(start), "Polytrack projects (*.yaml *.yml)")
        if path:
            self.open_project(path)

    def open_project(self, path) -> bool:
        if self.busy and Path(path).resolve() == self.project.path:
            self.outer.setCurrentIndex(1)            # back to the one that is being tracked
            self._show("run")
            return True
        if not self._free() or not self._leave():
            return False
        try:
            project = Project(path)
            if not isinstance(project.get("directories"), dict):
                raise SystemExit(f"{path} is not a Polytrack project.")
        except (Exception, SystemExit) as exc:
            if self.project is None and self.here == "home":
                self.home.say(str(exc))
            else:
                QMessageBox.warning(self, "The project cannot be opened", str(exc))
            return False
        self._close_tools()
        self.check_page.close_down()
        self.project = project
        remember_project(project.path)
        remembered().setValue("project_folder", str(project.path.parent))
        self.project_name.setText(project.name)
        self.project_name.setToolTip(str(project.path))
        for page in self.pages.values():
            page.load(project)
        self.outer.setCurrentIndex(1)
        self._show("results" if project.results is not None else "setup")
        if self.here != "run":
            self.run_page.look()
        if project.results is not None:
            self.review_page.refresh()
        return True

    def open_sample(self):
        """Open the sample project, making it the first time."""
        if not self._free():
            return
        from polytrack.app.scene import make_sample
        folder = Path(os.environ.get("POLYTRACK_SAMPLE") or Path(
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation) or Path.home())
            / "Polytrack sample")
        ready = folder / "Sample.yaml"
        if ready.exists():
            self.open_project(ready)
            return
        self.home.sample_button.setEnabled(False)
        self.home.sample_button.setText("Making the sample…")

        def then(path, error):
            self.home.sample_button.setEnabled(True)
            self.home.sample_button.setText("Try the sample")
            if error is not None:
                self.home.say(f"The sample could not be made in {folder}: {error}")
            elif self.here == "home":
                if self.open_project(path):
                    self.go("check")

        in_background(lambda: make_sample(folder), then)

    def may_discard(self, words: str) -> bool:
        """Ask whether to go on without saving a change."""
        yes = QMessageBox.StandardButton.Discard
        return QMessageBox.question(self, "Go on without saving?", words, yes | QMessageBox.StandardButton.Cancel,
                                    QMessageBox.StandardButton.Cancel) == yes

    def save_project(self, config: dict, leaving: bool = False) -> bool:
        """Save the open project's settings. If that fails: False, with a message;
        or with `leaving`, True if the user gives the change up."""
        moved = config.get("directories") != self.project.config.get("directories")
        try:
            self.project.save(config)
        except (OSError, SystemExit) as exc:
            if leaving:
                return self.may_discard(f"Your changes cannot be saved: {self.project.path} cannot be written ({exc}).")
            QMessageBox.warning(self, "The project was not saved", f"{self.project.path} cannot be written: {exc}")
            return False
        if moved and not self.busy:                  # other videos or results: nothing known holds any more
            for page in (self.run_page, self.review_page, self.results_page):
                page.load(self.project)
            self.run_page.look()
            self.review_page.refresh()
        self.update_steps()
        return True

    # ---- moving about
    def _leave(self) -> bool:
        return self.here not in self.pages or self.pages[self.here].leave()

    def _step_clicked(self, key: str):
        if not self.go(key):
            self.update_steps()                      # the click has ticked the wrong button

    def go(self, key: str) -> bool:
        if key == self.here:
            self.update_steps()
            return True
        if (self.project is None and key != "setup") or not self._leave():
            return False
        self._show(key)
        return True

    def _show(self, key: str):
        self.here = key
        self.stack.setCurrentWidget(self.pages[key])
        self.pages[key].enter()
        self.update_steps()

    def go_home(self):
        if not self._leave():
            return
        self.here = "home"
        if not self.busy:
            self._close_tools()
            self.check_page.close_down()
            self.project = None
        self.home.refresh()
        if self.busy:
            self.home.say("")
        self.outer.setCurrentIndex(0)

    def update_steps(self):
        for key, b in self.steps.items():
            b.setChecked(key == self.here)
            b.setEnabled(self.project is not None or key == "setup")
            if self.project is not None or key == "setup":
                b.set_state(*self.pages[key].note())
            else:
                b.set_state(False, "")
        self.settings_button.setChecked(self.here == "settings")
        self.settings_button.setEnabled(self.project is not None)
        self.tools_action.setEnabled(self.project is not None and self.project.results is not None)

    def _run_finished(self, code: int):
        if self._quit_when_finished:
            self.close()
            return
        if self.here == "home":
            self.review_page.refresh()
        else:
            self.pages[self.here].enter()            # it was locked, or its numbers have changed
            if self.here != "review":
                self.review_page.refresh()
        self.update_steps()

    # ---- the tools for tuning the detection with answers
    def open_review_tools(self):
        from polytrack.validation.screen import ValidationScreen
        self._close_tools()
        tools = self._review_tools = ValidationScreen()
        tools.setWindowTitle("Improve the detection from your answers")
        tools.resize(1180, 780)
        tools.sync_from_config(self.project.config)
        tools.configChangeRequested.connect(self._apply_changes)
        tools.show()

    def _close_tools(self):
        """The tools window belongs to one project."""
        if self._review_tools is not None:
            self._review_tools.close()
            self._review_tools.deleteLater()
            self._review_tools = None

    def _apply_changes(self, changes: list):
        import copy

        from polytrack.validation.configpath import set_path
        if not self._free():
            return
        config = copy.deepcopy(self.project.config)
        for change in changes:
            set_path(config, change.path, change.proposed)
        if self.save_project(config):
            if self.here == "settings":
                self.settings_page.enter()
            else:
                self.go("settings")

    def closeEvent(self, event):  # noqa: N802
        if not self.busy:
            if self.here != "home" and not self._leave():
                event.ignore()
                return
            self.check_page.close_down()
            self._close_tools()
            event.accept()
            return
        event.ignore()
        if self._quit_when_finished:
            return
        answer = QMessageBox.question(
            self, "Your videos are being tracked",
            "Stop and quit?\n\nThe insects found so far are saved first, so the window closes after a moment. "
            "You can continue with the videos that are left another time.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self._quit_when_finished = True
            if self.busy:
                self.run_page.stop()
            else:                                    # it finished while the question was open
                self.close()


def main():
    # OpenCV's Linux package points Qt at its own, incompatible plugins.
    if "cv2" in os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", ""):
        del os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"]
    app = QApplication(sys.argv)
    app.setApplicationName("Polytrack")
    app.setOrganizationName("Polytrack")
    # Set on the module: every widget reads uikit.THEME when it needs it.
    uikit.THEME = uikit.ThemeManager(app)
    uikit.TEXT_SCALE = float(remembered().value("text_scale", 1.0) or 1.0)
    uikit.THEME.set_mode(str(remembered().value("theme", "auto") or "auto"))
    window = Window()
    window.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        window.open_project(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
