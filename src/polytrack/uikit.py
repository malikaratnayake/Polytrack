"""Theme and reusable widgets for the Polytrack desktop app.

Provides the colour palette (``PAL``), the ``ThemeManager`` (Auto / Light /
Dark) and generic PySide6 widgets: GlassPanel, PolyButton, StatusPill,
Segmented, PathPicker, Stepper, ToggleSwitch and form rows. Both
polytrack_ui.py and validation/{video,screen}.py import this module, and it
imports neither, which avoids a circular import.

``THEME`` is a module-level global set once in ``polytrack_ui.main()``
(``uikit.THEME = ThemeManager(app)``). Read it as ``uikit.THEME``; a
``from uikit import THEME`` made before that assignment would see ``None``.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRectF, QSize, QObject, Signal
from PySide6.QtGui import (
    QColor, QFont, QFontDatabase, QPainter, QPalette, QPen, QBrush,
)
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QFileDialog, QSizePolicy, QFrame,
)

# ---------------------------------------------------------------------------
# Theme palettes
# ---------------------------------------------------------------------------

# Text colours have a contrast of at least 4.5:1 on every background here.
LIGHT = {
    "scheme":       "light",
    "accent":       QColor("#17614a"),
    "accent_hover": QColor("#0f4c39"),
    "on_accent":    QColor("#ffffff"),
    "soft":         QColor("#e3efe9"),     # selected rows and choices
    "bg0":          QColor("#f5f7f5"),     # window
    "bg1":          QColor("#e8ece9"),     # sidebar
    "glass":        QColor("#ffffff"),     # panels
    "field":        QColor("#ffffff"),
    "border":       QColor("#c3cbc6"),
    "text_pri":     QColor("#1b2420"),
    "text_sec":     QColor("#4a5650"),
    "text_dim":     QColor("#57635d"),
    "unsure":       QColor("#87938c"),
    "ok":           QColor("#17614a"),
    "warn":         QColor("#8a5200"),
    "err":          QColor("#a8321f"),
    "info":         QColor("#1f5f99"),
    "focus":        QColor("#2f7fd1"),
}

DARK = {
    "scheme":       "dark",
    "accent":       QColor("#5cc39b"),
    "accent_hover": QColor("#7ad3b0"),
    "on_accent":    QColor("#0b1511"),
    "soft":         QColor("#24382f"),
    "bg0":          QColor("#161c19"),
    "bg1":          QColor("#101512"),
    "glass":        QColor("#1e2622"),
    "field":        QColor("#141a17"),
    "border":       QColor("#46524b"),
    "text_pri":     QColor("#eef3f0"),
    "text_sec":     QColor("#bcc7c1"),
    "text_dim":     QColor("#a3afa8"),
    "unsure":       QColor("#75827b"),
    "ok":           QColor("#5cc39b"),
    "warn":         QColor("#f0b35a"),
    "err":          QColor("#f59a89"),
    "info":         QColor("#8abdf0"),
    "focus":        QColor("#7db8f0"),
}

# Active palette – mutated in place so painted widgets pick it up live.
PAL: dict = dict(DARK)


def rgba(c: QColor) -> str:
    return f"rgba({c.red()},{c.green()},{c.blue()},{c.alpha() / 255:.3f})"


# ---------------------------------------------------------------------------
# Theme manager
# ---------------------------------------------------------------------------

class ThemeManager(QObject):
    """Holds the active mode (auto/light/dark) and re-styles the app on change."""

    changed = Signal()

    def __init__(self, app: QApplication):
        super().__init__()
        self._app = app
        self._mode = "auto"
        sh = app.styleHints()
        if hasattr(sh, "colorSchemeChanged"):
            sh.colorSchemeChanged.connect(self._on_os_change)

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str):
        self._mode = mode.lower()
        self.apply()

    def set_text_scale(self, scale: float):
        global TEXT_SCALE
        TEXT_SCALE = max(0.8, min(2.0, round(scale, 1)))
        self.apply()

    def _resolved(self) -> str:
        if self._mode in ("light", "dark"):
            return self._mode
        sh = self._app.styleHints()
        if hasattr(sh, "colorScheme"):
            try:
                if sh.colorScheme() == Qt.ColorScheme.Light:
                    return "light"
            except Exception:
                pass
        return "dark"

    def apply(self):
        PAL.clear()
        PAL.update(LIGHT if self._resolved() == "light" else DARK)
        hints = self._app.styleHints()
        if hasattr(hints, "setColorScheme"):          # native controls follow too
            hints.blockSignals(True)
            hints.setColorScheme({"light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark}.get(
                self._mode, Qt.ColorScheme.Unknown))
            hints.blockSignals(False)
        self._app.setPalette(_palette())
        self._app.setFont(_ui(13))
        self._app.setStyleSheet(app_stylesheet())
        _restyle_all()
        self.changed.emit()

    def _on_os_change(self, _scheme):
        if self._mode == "auto":
            self.apply()


def _palette() -> QPalette:
    """The same colours for the controls the system draws."""
    p, role = QPalette(), QPalette.ColorRole
    for r, key in ((role.Window, "bg0"), (role.WindowText, "text_pri"), (role.Base, "field"), (role.Text, "text_pri"),
                   (role.AlternateBase, "bg1"), (role.Button, "glass"), (role.ButtonText, "text_pri"),
                   (role.ToolTipBase, "glass"), (role.ToolTipText, "text_pri"), (role.PlaceholderText, "text_dim"),
                   (role.Highlight, "accent"), (role.HighlightedText, "on_accent"), (role.Link, "accent")):
        p.setColor(r, PAL[key])
    for r in (role.WindowText, role.Text, role.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, r, PAL["text_dim"])
    if hasattr(role, "Accent"):
        p.setColor(role.Accent, PAL["accent"])
    return p


THEME: ThemeManager | None = None     # set in polytrack_ui.main() as uikit.THEME = ...


# Registry of (widget, styler_fn) so stylesheet-based widgets follow the theme.
_styled_registry: list[tuple[QWidget, "callable"]] = []


def register_style(widget: QWidget, fn) -> QWidget:
    fn(widget)
    _styled_registry.append((widget, fn))
    return widget


def _restyle_all():
    dead = []
    for w, fn in _styled_registry:
        try:
            fn(w)
        except RuntimeError:
            dead.append((w, fn))
    for d in dead:
        _styled_registry.remove(d)


def track_theme(widget: QWidget):
    """Repaint a custom-painted widget whenever the theme changes."""
    if THEME is not None:
        THEME.changed.connect(widget.update)


# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------

TEXT_SCALE = 1.0            # View > Larger text


def _sized(f: QFont, size: int, bold: bool) -> QFont:
    f.setPixelSize(round(max(12, size + 1) * TEXT_SCALE))     # pixels: the same on every system
    f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return f


def _mono(size: int = 11, bold: bool = False) -> QFont:
    return _sized(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont), size, bold)


def _ui(size: int = 13, bold: bool = False) -> QFont:
    return _sized(QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont), size, bold)


# ---------------------------------------------------------------------------
# Background
# ---------------------------------------------------------------------------

class BackgroundMixin:

    def paintEvent(self, event):  # noqa: N802
        QPainter(self).fillRect(self.rect(), PAL["bg0"])
        super().paintEvent(event)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# GlassPanel – theme-aware card
# ---------------------------------------------------------------------------

class GlassPanel(QFrame):

    def __init__(self, parent=None, radius: int = 12):
        super().__init__(parent)
        self._radius = radius
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        track_theme(self)

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.setBrush(QBrush(PAL["glass"]))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(r, self._radius, self._radius)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(PAL["border"], 1))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), self._radius, self._radius)
        super().paintEvent(event)


# ---------------------------------------------------------------------------
# PolyButton – push button (primary / ghost / danger); drawn by app_stylesheet()
# ---------------------------------------------------------------------------

class EnterButton(QPushButton):
    """Enter presses it too, not only Space."""

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not e.isAutoRepeat():
                self.click()
        else:
            super().keyPressEvent(e)


class PolyButton(EnterButton):

    def __init__(self, text: str = "", variant: str = "primary",
                 small: bool = False, parent=None):
        super().__init__(text, parent)
        self.setProperty("variant", variant)
        self.setProperty("small", small)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        register_style(self, lambda w: w.setFont(_ui(12 if small else 14, bold=True)))


def _focus_ring(widget: QWidget, painter: QPainter, radius: float) -> None:
    """Shows which hand-painted control the keyboard acts on."""
    if widget.hasFocus():
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(PAL["focus"], 2))
        painter.drawRoundedRect(QRectF(widget.rect()).adjusted(1, 1, -1, -1), radius, radius)


# ---------------------------------------------------------------------------
# ToggleSwitch (bool)
# ---------------------------------------------------------------------------

class ToggleSwitch(QWidget):

    toggled = Signal(bool)

    def __init__(self, checked: bool = False, parent=None):
        super().__init__(parent)
        self._checked = checked
        self.setFixedSize(46, 26)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        track_theme(self)

    def isChecked(self) -> bool:  # noqa: N802
        return self._checked

    def setChecked(self, v: bool):  # noqa: N802
        v = bool(v)
        if v != self._checked:
            self._checked = v
            self.update()

    def mouseReleaseEvent(self, e):  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self._flip()
        super().mouseReleaseEvent(e)

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._flip()
        else:
            super().keyPressEvent(e)

    def _flip(self):
        self._checked = not self._checked
        self.update()
        self.toggled.emit(self._checked)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(1, 1, self.width() - 2, self.height() - 2)
        if self._checked:
            p.setBrush(QBrush(PAL["accent"]))
            p.setPen(Qt.PenStyle.NoPen)
        else:
            p.setBrush(QBrush(PAL["field"]))
            p.setPen(QPen(PAL["border"], 1.2))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        d = self.height() - 8
        x = self.width() - d - 4 if self._checked else 4
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(PAL["on_accent"] if self._checked else PAL["text_sec"]))
        p.drawEllipse(QRectF(x, 4, d, d))
        _focus_ring(self, p, r.height() / 2)


# ---------------------------------------------------------------------------
# Segmented control (choice)
# ---------------------------------------------------------------------------

class Segmented(QWidget):

    changed = Signal(str)

    def __init__(self, options: list[str], current: str | None = None, parent=None):
        super().__init__(parent)
        self._options = list(options)
        self._index = 0
        if current in self._options:
            self._index = self._options.index(current)
        self.setFont(_ui(11, bold=True))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(30)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        track_theme(self)

    def current(self) -> str:
        return self._options[self._index]

    def set_current(self, value: str):
        if value in self._options:
            self._index = self._options.index(value)
            self.update()

    def _seg_width(self) -> float:
        return self.width() / len(self._options)

    def mouseReleaseEvent(self, e):  # noqa: N802
        idx = int(e.position().x() // self._seg_width())
        self._choose(idx)
        super().mouseReleaseEvent(e)

    def keyPressEvent(self, e):  # noqa: N802
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(e.key())
        if step:
            self._choose(self._index + step)
        else:
            super().keyPressEvent(e)

    def _choose(self, idx: int):
        idx = max(0, min(len(self._options) - 1, idx))
        if idx != self._index:
            self._index = idx
            self.update()
            self.changed.emit(self.current())

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        # segments are drawn equal-width, so size to the widest option × count
        widest = max(fm.horizontalAdvance(o) for o in self._options)
        w = (widest + 24) * len(self._options)
        return QSize(max(160, w), max(30, fm.height() + 12))

    minimumSizeHint = sizeHint               # its words are never cut off

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.setBrush(QBrush(PAL["field"]))
        p.setPen(QPen(PAL["border"], 1))
        p.drawRoundedRect(r, 7, 7)
        sw = self._seg_width()
        for i, opt in enumerate(self._options):
            seg = QRectF(i * sw, 0, sw, self.height())
            if i == self._index:
                p.setBrush(QBrush(PAL["accent"]))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(seg.adjusted(2, 2, -2, -2), 5, 5)
                p.setPen(QPen(PAL["on_accent"]))
            else:
                p.setPen(QPen(PAL["text_sec"]))
            p.setFont(self.font())
            p.drawText(seg, Qt.AlignmentFlag.AlignCenter, opt)
        _focus_ring(self, p, 7)


# ---------------------------------------------------------------------------
# Stepper (int / float)  — [-] value [+]  + unit
# ---------------------------------------------------------------------------

class Stepper(QWidget):

    def __init__(self, value=0, minimum=0, maximum=10 ** 9, step=1,
                 is_float: bool = False, decimals: int = 2, unit: str = "", parent=None):
        super().__init__(parent)
        self._float = is_float
        self._dec = decimals
        self._min = minimum
        self._max = maximum
        self._step = step
        self._value = value

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addStretch()

        self._minus = self._mk_btn("−")
        self._edit = QLineEdit()
        self._edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._edit.setFixedWidth(76)
        self._edit.setFixedHeight(30)
        self._edit.setFont(_mono(11))
        register_style(self._edit, _style_field)
        self._edit.editingFinished.connect(self._on_edit)
        self._plus = self._mk_btn("+")

        lay.addWidget(self._minus)
        lay.addWidget(self._edit)
        lay.addWidget(self._plus)
        if unit:
            u = QLabel(unit)
            u.setFont(_ui(10))
            register_style(u, lambda w: w.setStyleSheet(f"color:{PAL['text_dim'].name()};"))
            u.setFixedWidth(46)
            lay.addWidget(u)

        self._minus.clicked.connect(lambda: self._bump(-self._step))
        self._plus.clicked.connect(lambda: self._bump(self._step))
        self._render()

    def _mk_btn(self, txt) -> QPushButton:
        b = QPushButton(txt)
        b.setFixedSize(30, 30)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setFont(_ui(14, bold=True))
        register_style(b, _style_stepbtn)
        return b

    def _bump(self, delta):
        self.set_value(self._value + delta)

    def _on_edit(self):
        txt = self._edit.text().strip()
        try:
            self.set_value(float(txt) if self._float else int(float(txt)))
        except ValueError:
            self._render()

    def _clamp(self, v):
        v = max(self._min, min(self._max, v))
        return round(v, self._dec) if self._float else int(round(v))

    def value(self):
        return self._value

    def set_value(self, v):
        try:
            v = float(v) if self._float else int(round(float(v)))
        except (ValueError, TypeError):
            v = self._min
        self._value = self._clamp(v)
        self._render()

    def _render(self):
        if self._float:
            self._edit.setText(f"{self._value:.{self._dec}f}".rstrip("0").rstrip(".") or "0")
        else:
            self._edit.setText(str(self._value))


# ---------------------------------------------------------------------------
# Slider (drag handle + inline numeric readout)
# ---------------------------------------------------------------------------

class Slider(QWidget):
    """Draggable [track --o--] value control, hand-painted to match Stepper/
    ToggleSwitch. value()/set_value() mirror Stepper's interface so it plugs
    into the same kind="num" binding in polytrack_ui.py.

    invert=True flips the *screen position* only (right = higher on-screen
    handle position) while value() keeps returning the real underlying
    number - for a control like "sensitivity" where a lower stored threshold
    should feel like a higher/more-sensitive slider position.
    """

    changed = Signal(float)

    def __init__(self, value=0.0, minimum=0.0, maximum=1.0, step=0.01,
                 is_float: bool = True, decimals: int = 2, unit: str = "",
                 invert: bool = False, display_fn=None, parent=None):
        super().__init__(parent)
        self._min = minimum
        self._max = maximum
        self._step = step
        self._float = is_float
        self._dec = decimals
        self._unit = unit
        self._invert = invert
        self._display_fn = display_fn
        self._dragging = False
        self._value = self._clamp(value)
        self.setMinimumHeight(30)
        self.setMinimumWidth(200)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFont(_mono(11))
        track_theme(self)

    def value(self):
        return self._value

    def set_value(self, v, _emit: bool = False):
        v = self._clamp(v)
        if v != self._value:
            self._value = v
            self.update()
            if _emit:
                self.changed.emit(self._value)

    def _clamp(self, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = self._min
        v = max(self._min, min(self._max, v))
        return round(v, self._dec) if self._float else int(round(v))

    def _label_width(self) -> int:
        return 64 if self._unit else 52

    def _track_rect(self) -> QRectF:
        return QRectF(2, self.height() / 2 - 3, self.width() - self._label_width() - 2, 6)

    def _frac(self) -> float:
        span = self._max - self._min
        f = 0.0 if span == 0 else (self._value - self._min) / span
        return (1.0 - f) if self._invert else f

    def _set_from_x(self, x: float):
        track = self._track_rect()
        f = 0.0 if track.width() == 0 else max(0.0, min(1.0, (x - track.left()) / track.width()))
        if self._invert:
            f = 1.0 - f
        self.set_value(self._min + f * (self._max - self._min), _emit=True)

    def sizeHint(self) -> QSize:
        return QSize(240, 30)

    def keyPressEvent(self, e):  # noqa: N802
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(e.key())
        if step:
            self.set_value(self._value + step * self._step * (-1 if self._invert else 1), _emit=True)
        else:
            super().keyPressEvent(e)

    def mousePressEvent(self, e):  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._set_from_x(e.position().x())
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._dragging:
            self._set_from_x(e.position().x())
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):  # noqa: N802
        self._dragging = False
        super().mouseReleaseEvent(e)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        track = self._track_rect()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(PAL["field"]))
        p.drawRoundedRect(track, track.height() / 2, track.height() / 2)

        frac = self._frac()
        if frac > 0:
            filled = QRectF(track.left(), track.top(), track.width() * frac, track.height())
            p.setBrush(QBrush(PAL["accent"]))
            p.drawRoundedRect(filled, track.height() / 2, track.height() / 2)

        cx = track.left() + track.width() * frac
        cy = track.center().y()
        p.setBrush(QBrush(PAL["accent"]))
        p.setPen(QPen(PAL["on_accent"], 1.2))
        p.drawEllipse(QPointF(cx, cy), 8, 8)

        if self._display_fn is not None:
            txt = self._display_fn(self._value)
        elif self._float:
            txt = f"{self._value:.{self._dec}f}"
        else:
            txt = str(int(self._value))
        if self._unit:
            txt += f" {self._unit}"
        p.setPen(QPen(PAL["text_sec"]))
        p.setFont(self.font())
        label_rect = QRectF(self.width() - self._label_width(), 0, self._label_width(), self.height())
        p.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, txt)
        _focus_ring(self, p, 6)


# ---------------------------------------------------------------------------
# Status pill (rounded 999px)
# ---------------------------------------------------------------------------

class StatusPill(QLabel):

    def __init__(self, text: str = "", tone: str = "ok", parent=None):
        super().__init__(text, parent)
        self._tone = tone
        self.setFont(_ui(10, bold=True))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        track_theme(self)
        register_style(self, self._restyle)

    def set_tone(self, tone: str, text: str | None = None):
        self._tone = tone
        if text is not None:
            self.setText(text)
        self._restyle(self)

    def _restyle(self, _w=None):
        col = PAL.get(self._tone, PAL["ok"])
        bg = QColor(col); bg.setAlpha(38)
        self.setStyleSheet(
            f"background:{rgba(bg)}; color:{col.name()}; border-radius:11px;"
            f"padding:3px 12px;")


# ---------------------------------------------------------------------------
# Stylesheet helpers (registered so they follow the theme)
# ---------------------------------------------------------------------------

def _style_field(w: QWidget):
    w.setStyleSheet(f"""
        QLineEdit, QSpinBox, QDoubleSpinBox {{
            background:{rgba(PAL['field'])};
            color:{PAL['text_pri'].name()};
            border:1px solid {rgba(PAL['border'])};
            border-radius:7px; padding:4px 8px;
            selection-background-color:{PAL['accent'].name()};
            selection-color:{PAL['on_accent'].name()};
        }}""")


def _style_stepbtn(w: QWidget):
    w.setStyleSheet(f"""
        QPushButton {{
            background:{rgba(PAL['field'])};
            color:{PAL['accent'].name()};
            border:1px solid {rgba(PAL['border'])};
            border-radius:7px;
        }}
        QPushButton:hover {{ background:{rgba(PAL['accent'])}; color:{PAL['on_accent'].name()}; }}""")


def _style_console(w: QWidget):
    w.setStyleSheet(f"""
        QTextEdit {{
            background:{rgba(PAL['field'])};
            color:{PAL['text_sec'].name()};
            border:1px solid {rgba(PAL['border'])};
            border-radius:8px; padding:8px;
            selection-background-color:{PAL['accent'].name()};
            selection-color:{PAL['on_accent'].name()};
        }}""")


def app_stylesheet() -> str:
    c = {k: rgba(v) for k, v in PAL.items() if k != "scheme"}
    pad = round(8 * TEXT_SCALE)
    return f"""
        QMainWindow, QDialog, QMessageBox, QInputDialog {{ background:{c['bg0']}; }}
        QScrollArea, QScrollArea > QWidget > QWidget {{ background:transparent; border:none; }}
        QScrollBar:vertical {{ background:transparent; width:12px; margin:2px; }}
        QScrollBar::handle:vertical {{ background:{c['border']}; border-radius:4px; min-height:30px; }}
        QScrollBar:horizontal {{ background:transparent; height:12px; margin:2px; }}
        QScrollBar::handle:horizontal {{ background:{c['border']}; border-radius:4px; min-width:30px; }}
        QScrollBar::add-line, QScrollBar::sub-line {{ width:0; height:0; }}

        QPushButton {{ background:{c['glass']}; color:{c['text_pri']}; border:1px solid {c['border']};
                       border-radius:8px; padding:{pad}px 16px; }}
        QPushButton[small="true"] {{ padding:{pad - 3}px 12px; border-radius:7px; }}
        QPushButton:hover {{ background:{c['soft']}; }}
        QPushButton[variant="primary"] {{ background:{c['accent']}; color:{c['on_accent']}; border-color:{c['accent']}; }}
        QPushButton[variant="primary"]:hover {{ background:{c['accent_hover']}; }}
        QPushButton[variant="danger"] {{ color:{c['err']}; }}
        QPushButton[variant="stop"] {{ background:{c['err']}; color:{c['on_accent']}; border-color:{c['err']}; }}
        QPushButton[variant="link"] {{ background:transparent; border-color:transparent; color:{c['accent']}; padding:4px 6px; }}
        QPushButton[variant="link"]:hover {{ text-decoration:underline; }}
        QPushButton[variant="choice"] {{ text-align:left; border-width:2px; padding:{pad + 2}px 14px; }}
        QPushButton[variant="choice"]:checked {{ background:{c['soft']}; border-color:{c['accent']}; }}
        QPushButton[variant="answer"] {{ border:2px solid {c['accent']}; color:{c['accent']}; padding:{pad + 4}px 14px; }}
        QPushButton[variant="answer"]:checked {{ background:{c['accent']}; color:{c['on_accent']}; }}
        QPushButton[variant="card"] {{ text-align:left; border-radius:12px; }}
        QPushButton[variant="step"] {{ text-align:left; background:transparent; border-color:transparent; border-radius:9px; }}
        QPushButton[variant="step"]:hover {{ background:{c['soft']}; }}
        QPushButton[variant="step"]:checked {{ background:{c['glass']}; border-color:{c['border']}; }}
        QPushButton:disabled {{ color:{c['text_dim']}; background:{c['bg1']}; border-color:{c['border']}; }}
        QPushButton[variant="step"]:disabled {{ background:transparent; border-color:transparent; }}
        QPushButton:focus {{ border:2px solid {c['focus']}; }}

        QLineEdit {{ background:{c['field']}; border:1px solid {c['border']}; border-radius:7px;
                       padding:{pad - 3}px 9px; selection-background-color:{c['accent']}; selection-color:{c['on_accent']}; }}
        QLineEdit:focus {{ border:2px solid {c['focus']}; }}
        QCheckBox, QRadioButton {{ spacing:9px; padding:{pad - 3}px 4px; border:2px solid transparent; border-radius:6px; }}
        QCheckBox:focus, QRadioButton:focus {{ border-color:{c['focus']}; }}
        QCheckBox::indicator, QRadioButton::indicator {{ width:16px; height:16px; background:{c['field']};
                       border:1px solid {c['text_dim']}; border-radius:4px; }}
        QRadioButton::indicator {{ border-radius:9px; }}
        QCheckBox::indicator:checked {{ background:{c['accent']}; border-color:{c['accent']}; }}
        QRadioButton::indicator:checked {{ width:8px; height:8px; border:5px solid {c['accent']}; }}

        QTableView, QListView {{ outline:0; background:{c['glass']}; border:1px solid {c['border']}; border-radius:8px;
                       gridline-color:{c['bg1']}; selection-background-color:{c['soft']}; selection-color:{c['text_pri']}; }}
        QTableView:focus, QListView:focus {{ border:2px solid {c['focus']}; }}
        QTableView::item, QListView::item {{ padding:{pad - 2}px 10px; }}
        QHeaderView {{ background:{c['glass']}; border:none; }}
        QHeaderView::section {{ background:{c['glass']}; color:{c['text_sec']}; border:none;
                       border-bottom:1px solid {c['border']}; padding:{pad - 2}px 10px; }}
        QTableCornerButton::section {{ background:{c['glass']}; border:none; }}
        QProgressBar {{ background:{c['bg1']}; border:none; border-radius:7px; min-height:14px; max-height:14px; }}
        QProgressBar::chunk {{ background:{c['accent']}; border-radius:7px; }}
        QToolTip {{ background:{c['glass']}; color:{c['text_pri']}; border:1px solid {c['border']}; padding:5px; }}
    """


def _label(text: str, size: int = 12, bold: bool = False, tone: str = "text_pri") -> QLabel:
    lbl = QLabel(text)

    def style(w):
        w.setFont(_ui(size, bold))
        w.setStyleSheet(f"color:{PAL[tone].name()}; background:transparent;")

    register_style(lbl, style)
    return lbl


def _eyebrow(text: str) -> QLabel:
    """A small heading."""
    return _label(text, size=12, bold=True, tone="text_sec")


# ---------------------------------------------------------------------------
# Form row helper
# ---------------------------------------------------------------------------

# Sentence-enders that do NOT end a description sentence: abbreviations and
# decimals ("e.g. a moth", "0.5 rejects...") would otherwise be truncated
# mid-thought by a naive split on ". ".
_ABBREVIATIONS = (" e.g.", " i.e.", " etc.", " vs.", " approx.", " cf.")


def _first_sentence(text: str) -> str:
    """The leading sentence of a description, for the inline subtitle."""
    if not text:
        return text
    for i in range(len(text) - 1):
        if text[i] not in ".?!" or text[i + 1] != " ":
            continue
        head = text[:i + 1]
        if any(head.endswith(a.strip()) for a in _ABBREVIATIONS):
            continue
        if text[i] == "." and i and text[i - 1].isdigit():
            continue          # a decimal such as "0.5 rejects anything..."
        return head
    return text


def _info_marker(tooltip: str) -> QLabel:
    """The "i" shown after a field name whose description is truncated.

    Carries the full text as its own tooltip as well as the row's, so
    hovering the marker itself - the thing that looks hoverable - works,
    not just hovering somewhere in the row."""
    lbl = QLabel("i")
    lbl.setFont(_ui(9, bold=True))
    lbl.setFixedSize(14, 14)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setToolTip(tooltip)
    lbl.setCursor(Qt.CursorShape.WhatsThisCursor)
    register_style(lbl, lambda w: w.setStyleSheet(
        f"color:{PAL['text_dim'].name()};"
        f"border:1px solid {rgba(PAL['border'])};"
        "border-radius:7px; background:transparent;"))
    return lbl


def form_row(title: str, desc: str, control: QWidget) -> QWidget:
    row = QWidget()
    control.setAccessibleName(title)
    control.setAccessibleDescription(desc)
    for part in control.findChildren(QWidget):          # the fields inside a composite control
        says = isinstance(part, QAbstractButton) and part.text()
        if part.focusPolicy() != Qt.FocusPolicy.NoFocus and not part.accessibleName() and not says:
            part.setAccessibleName(title)
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 8, 0, 8)
    h.setSpacing(16)
    # The description label is kept on the row so a caller can swap it for
    # an explanation of why the row is greyed out and restore it again -
    # see SetupScreen._set_row_reason, which
    # needs the original text back once the condition clears.
    #
    # Descriptions are up to three sentences (what it does / what
    # moving it does / when to touch it), which is too tall to show in
    # full on every one of ~140 rows. Only the first sentence is shown
    # inline; the whole thing is on the tooltip, flagged by a small "i"
    # directly after the field name so it reads as belonging to that name
    # rather than floating at the far right of the row.
    row.desc_label = None
    row.desc_text = desc
    row.desc_short = _first_sentence(desc)

    left = QVBoxLayout(); left.setSpacing(2)
    title_row = QHBoxLayout(); title_row.setSpacing(5)
    title_row.addWidget(_label(title, size=12, bold=True))
    if desc and row.desc_short != desc:
        info = _info_marker(desc)
        title_row.addWidget(info)
        row.info_marker = info
        row.setToolTip(desc)
    title_row.addStretch()
    left.addLayout(title_row)

    if desc:
        d = _label(row.desc_short, size=10, tone="text_dim")
        d.setWordWrap(True)
        left.addWidget(d)
        row.desc_label = d
    h.addLayout(left, 1)
    control.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
    h.addWidget(control, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return row


class PathPicker(QWidget):

    def __init__(self, pick_dir: bool = True, file_filter: str = "", parent=None):
        super().__init__(parent)
        self._pick_dir = pick_dir
        self._filter = file_filter
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.edit = QLineEdit()
        self.edit.setMinimumWidth(280)
        self.edit.setFixedHeight(32)
        register_style(self.edit, _style_field)
        btn = PolyButton("Browse", variant="ghost", small=True)
        btn.clicked.connect(self._pick)
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def _pick(self):
        start = self.edit.text().strip() or str(Path.home())
        if self._pick_dir:
            d = QFileDialog.getExistingDirectory(self, "Select folder", start)
        else:
            d, _ = QFileDialog.getOpenFileName(self, "Select file", start, self._filter)
        if d:
            self.setText(d)

    def text(self) -> str:
        return self.edit.text()

    def setText(self, t):  # noqa: N802
        text = str(t) if t else ""
        self.edit.setText(text)
        # A long absolute path overflows this fixed-width field either
        # way; showing the start rather than the tail is what actually
        # differentiates two sibling paths that share a long common
        # suffix (e.g. a source and output folder both ending in the
        # same "Sample_Videos/" leaf) - the tooltip gives the rest.
        self.edit.setToolTip(text)
        self.edit.setCursorPosition(0)
