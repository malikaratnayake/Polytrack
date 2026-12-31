"""Home: recent projects, New project, Open, Try the sample."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QFrame, QSizePolicy, QVBoxLayout, QWidget

from polytrack.app.parts import ChoiceButton, button, clear, heading, remembered, row, text
from polytrack.app.scene import FLOWERS, draw_bee, garden
from polytrack.uikit import register_style

RECENT = 8


def recent_projects() -> list[dict]:
    """[{"path", "opened"}], newest first. Files that are gone are left out."""
    saved = remembered().value("recent", []) or []
    saved = saved if isinstance(saved, list) else [saved]
    found = []
    for entry in saved:
        path, _, opened = str(entry).rpartition("|")
        if path and Path(path).is_file():
            found.append({"path": path, "opened": opened})
    return found


def remember_project(path) -> None:
    rest = [r for r in recent_projects() if r["path"] != str(path)]
    now = [{"path": str(path), "opened": datetime.now().isoformat(timespec="seconds")}, *rest][:RECENT]
    remembered().setValue("recent", [f"{r['path']}|{r['opened']}" for r in now])


def _when(opened: str) -> str:
    try:
        then = datetime.fromisoformat(opened)
    except ValueError:
        return ""
    days = (datetime.now().date() - then.date()).days
    return "opened today" if days == 0 else "opened yesterday" if days == 1 else \
        f"opened {then.day} {then.strftime('%B %Y')}"


class Picture(QWidget):
    """The drawn strawberry bed, cut to whatever size there is."""

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Drawing of strawberry flowers with a bee and the path it flew")
        self._garden = garden()

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        scale = max(self.width() / self._garden.width(), self.height() / self._garden.height())
        p.scale(scale, scale)
        visible = self.width() / scale
        left = min(max(0.0, 420 - visible / 2), self._garden.width() - visible)
        p.translate(-left, 0)
        p.drawImage(0, 0, self._garden)
        x, y, _ = FLOWERS[1]
        path = QPainterPath()
        path.moveTo(x - 60, -10)
        path.cubicTo(x + 90, 80, x - 160, 160, x - 40, y - 90)
        path.quadTo(x + 30, y - 50, x, y - 8)
        for colour, width in ((QColor(16, 37, 26, 130), 6), (QColor("#ffd34d"), 3)):
            p.setPen(QPen(colour, width))
            p.drawPath(path)
        draw_bee(p, x, y - 4, 100)
        p.setPen(QPen(QColor("#ffd34d"), 2.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(x - 24, y - 28, 48, 48), 6, 6)


class Home(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window_ = window
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        left, area = QWidget(), QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(left)
        outer.addWidget(area, 11)
        outer.addWidget(Picture(), 9)
        # Never narrower than its buttons, whatever the text size.
        register_style(area, lambda a: QTimer.singleShot(0, a, lambda: a.setMinimumWidth(left.minimumSizeHint().width())))

        box = QVBoxLayout(left)
        box.setContentsMargins(44, 40, 44, 32)
        box.setSpacing(14)
        box.addWidget(heading("See which insects visit your flowers", 31))
        box.addWidget(text("Give Polytrack a folder of videos. It follows each insect and lists every flower visit "
                           "in a spreadsheet.", size=15))
        self.new_button = button("New project", window.new_project, "primary")
        self.sample_button = button("Try the sample", window.open_sample)
        self.open_button = button("Open a project…", window.choose_project)
        box.addSpacing(4)
        box.addLayout(row(self.new_button, self.sample_button, self.open_button, None))
        self.message = text("", tone="err")
        self.message.hide()
        box.addWidget(self.message)
        box.addSpacing(14)
        self.recent_title = heading("Recent projects", 16)
        box.addWidget(self.recent_title)
        self.recent = QVBoxLayout()
        self.recent.setSpacing(8)
        box.addLayout(self.recent)
        box.addStretch(1)
        box.addWidget(text("Your videos stay on this computer.", tone="text_dim", size=12))

    def refresh(self) -> None:
        self.message.hide()
        clear(self.recent)
        projects = recent_projects()
        self.recent_title.setVisible(bool(projects))
        for p in projects:
            path = Path(p["path"])
            card = ChoiceButton(path.stem.replace("_", " "), " · ".join(
                w for w in (_when(p["opened"]), str(path.parent)) if w), "card")
            card.setCheckable(False)
            card.clicked.connect(lambda _=False, f=path: self.window_.open_project(f))
            self.recent.addWidget(card)

    def say(self, words: str) -> None:
        self.message.setText(words)
        self.message.setVisible(bool(words))
