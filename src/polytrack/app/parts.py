"""Building blocks shared by the app's screens."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRunnable, QSettings, QSize, QStandardPaths, Qt, QThreadPool, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QStyle,
    QStyleOptionButton, QVBoxLayout, QWidget,
)

from polytrack.uikit import PAL, EnterButton, PolyButton, _label, register_style, rgba


def remembered() -> QSettings:
    """What the app remembers between sessions: recent projects, text size, ..."""
    folder = os.environ.get("POLYTRACK_APP_DATA") or QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.GenericConfigLocation) + "/Polytrack"
    return QSettings(str(Path(folder) / "app.ini"), QSettings.Format.IniFormat)


# ------------------------------------------------------------- work off-screen

class _Signals(QObject):
    done = Signal(object, object)


class _Job(QRunnable):
    def __init__(self, work, signals):
        super().__init__()
        self.setAutoDelete(False)          # Python owns it, see _running
        self.work, self.signals = work, signals

    def run(self):
        try:
            result, error = self.work(), None
        except (Exception, SystemExit) as exc:
            result, error = None, exc
        self.signals.done.emit(result, error)


_running: set = set()


def in_background(work, then) -> None:
    """Run ``work()`` on another thread, then ``then(result, error)`` on this one."""
    signals = _Signals()
    job = _Job(work, signals)
    _running.add(job)

    def finish(result, error):
        _running.discard(job)
        try:
            then(result, error)
        except RuntimeError as exc:        # its widget was closed meanwhile
            if "already deleted" not in str(exc):
                raise

    # Received by an object that lives on this thread, so that Qt switches threads.
    signals.relay = _Relay(finish)
    signals.done.connect(signals.relay.receive, Qt.ConnectionType.QueuedConnection)
    QThreadPool.globalInstance().start(job)


class _Relay(QObject):
    def __init__(self, call):
        super().__init__()
        self._call = call

    @Slot(object, object)
    def receive(self, result, error):
        self._call(result, error)


# --------------------------------------------------------------------- widgets

def heading(text: str, size: int = 25) -> QLabel:
    label = _label(text, size=size, bold=True)
    label.setWordWrap(True)
    return label


def text(words: str = "", tone: str = "text_sec", size: int = 14, bold: bool = False) -> QLabel:
    label = _label(words, size=size, tone=tone, bold=bold)
    label.setWordWrap(True)
    return label


def set_tone(label: QLabel, tone: str) -> None:
    label.setStyleSheet(f"color:{PAL[tone].name()}; background:transparent;")


def button(words: str, on_click=None, variant: str = "ghost", small: bool = False) -> PolyButton:
    b = PolyButton(words, variant=variant, small=small)
    b.setAccessibleName(words)
    if on_click is not None:
        b.clicked.connect(lambda _=False: on_click())
    return b


class Panel(QFrame):
    """A white box with a title."""

    def __init__(self, title: str = "", note: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        register_style(self, lambda w: w.setStyleSheet(
            f"#panel {{ background:{rgba(PAL['glass'])}; border:1px solid {rgba(PAL['border'])}; border-radius:12px; }}"))
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(20, 18, 20, 18)
        self.box.setSpacing(10)
        if title:
            self.box.addWidget(heading(title, 16))
        if note:
            self.box.addWidget(text(note))


def row(*items, spacing: int = 10) -> QHBoxLayout:
    """Widgets side by side; None is a stretch."""
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    for item in items:
        if item is None:
            lay.addStretch(1)
        elif isinstance(item, QWidget):
            lay.addWidget(item)
        else:
            lay.addLayout(item)
    return lay


class ChoiceButton(EnterButton):
    """A large button with a title and an explanation below it."""

    def __init__(self, title: str, note: str = "", variant: str = "choice", parent=None):
        super().__init__(parent)
        self.setProperty("variant", variant)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        self.title, self.note = _label("", size=14, bold=True), _label("", size=12, tone="text_sec")
        for label in (self.title, self.note):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            label.setWordWrap(True)
            lay.addWidget(label)
        self.set_words(title, note)

    def set_words(self, title: str, note: str = ""):
        self.title.setText(title)
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self.setAccessibleName(f"{title}. {note}" if note else title)

    def hasHeightForWidth(self):  # noqa: N802
        return True

    def heightForWidth(self, width):  # noqa: N802
        return self.layout().totalHeightForWidth(width)

    def sizeHint(self):  # noqa: N802
        width = max(200, self.width())
        return QSize(width, self.heightForWidth(width))

    def minimumSizeHint(self):  # noqa: N802
        return QSize(120, self.heightForWidth(max(120, self.width())))

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        if e.size().width() != e.oldSize().width():
            self.updateGeometry()


class TickBox(QCheckBox):
    """A check box whose tick is drawn here: the system's does not suit the app's colours."""

    def paintEvent(self, e):  # noqa: N802
        super().paintEvent(e)
        if not self.isChecked():
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        box = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(PAL["on_accent"], 2))
        x, y, s = box.x(), box.y(), box.width()
        p.drawPolyline([QPointF(x + s * a, y + s * b) for a, b in ((0.24, 0.52), (0.43, 0.7), (0.77, 0.3))])


class Page(QWidget):
    """A screen of an open project. `changed` tells the sidebar to look again."""

    changed = Signal()
    title = ""

    def __init__(self, window, scroll: bool = True):
        super().__init__()
        self.window_ = window
        self.project = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        inner = QWidget()
        if scroll:
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.Shape.NoFrame)
            area.setWidget(inner)
            outer.addWidget(area)
        else:
            outer.addWidget(inner)
        self.box = QVBoxLayout(inner)
        self.box.setContentsMargins(34, 28, 34, 28)
        self.box.setSpacing(18)

    def load(self, project) -> None:
        """Another project was opened."""
        self.project = project

    def enter(self) -> None:
        """The screen comes into view."""

    def leave(self) -> bool:
        """The user moves on. False to stay."""
        return True

    def note(self) -> tuple[bool, str]:
        """(finished, a few words) for the sidebar."""
        return False, ""


def clear(layout) -> None:
    """Remove everything in a layout."""
    while layout.count():
        item = layout.takeAt(0)
        if item.widget() is not None:
            item.widget().hide()
            item.widget().deleteLater()
        elif item.layout() is not None:
            clear(item.layout())


def grid(widgets: list[QWidget], columns: int) -> QGridLayout:
    lay = QGridLayout()
    lay.setSpacing(8)
    for i, w in enumerate(widgets):
        lay.addWidget(w, i // columns, i % columns)
    lay.setColumnStretch(columns, 1)
    return lay


def show_folder(path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n:,} {one if n == 1 else many or one + 's'}"


def duration(seconds: float) -> str:
    """'about 1 hour 10 minutes'"""
    minutes = seconds / 60
    if minutes < 1:
        return "less than a minute"
    if minutes < 60:
        return "about " + plural(round(minutes), "minute")
    hours, rest = divmod(round(minutes / 5) * 5, 60)
    return "about " + plural(hours, "hour") + (f" {rest} minutes" if rest else "")


def length(minutes: float) -> str:
    """'4 hours 10 minutes', for a known length"""
    if minutes < 1:
        return plural(round(minutes * 60), "second")
    hours, rest = divmod(round(minutes), 60)
    return " ".join(w for w in (plural(hours, "hour") if hours else "", plural(rest, "minute") if rest or not hours else "") if w)


def clock(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, m, s = seconds // 3600, seconds // 60 % 60, seconds % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
