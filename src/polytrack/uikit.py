"""
uikit.py
========
Theme system (PAL palette + ThemeManager) and the generic, reusable
PySide6 chrome (GlassPanel, PolyButton, StatusPill, Segmented, PathPicker,
etc.) for the Polytrack UI. Extracted out of polytrack_ui.py so it can be
shared with src/polytrack/validation/{video,screen}.py without a circular import:
polytrack_ui.py imports ValidationScreen from validation.screen, so
validation.screen (and video.py) must not import polytrack_ui back - both
sides instead import this module, which imports neither.

THEME is a module-level global, constructed once in polytrack_ui.main()
(`uikit.THEME = ThemeManager(app)`, not a local rebind) and read here by
track_theme()/register_style() - any caller elsewhere needs `import uikit`
and `uikit.THEME`, not `from uikit import THEME`, to see that assignment.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRectF, QSize, QObject, Signal
from PySide6.QtGui import (
    QColor, QFont, QPainter, QPainterPath, QPen, QRadialGradient, QBrush,
)
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QFileDialog, QSizePolicy, QFrame,
)

# ---------------------------------------------------------------------------
# Theme palettes
# ---------------------------------------------------------------------------

_SHARED = {
    "yellow":       QColor("#FACC15"),
    "yellow_hover": QColor("#FFE066"),
    "ink":          QColor("#0D0D0D"),
    "ok":           QColor("#22C55E"),
    "warn":         QColor("#F97316"),
    "err":          QColor("#EF4444"),
    "info":         QColor("#60A5FA"),
}

DARK = {
    **_SHARED,
    "scheme":   "dark",
    "bg0":      QColor("#1B1B3A"),
    "bg1":      QColor("#0F0F1F"),
    "bg2":      QColor("#070710"),
    "glass":    QColor(22, 22, 42, 184),     # rgba(22,22,42,.72)
    "border":   QColor(250, 204, 21, 56),    # rgba(250,204,21,.22)
    "text_pri": QColor("#F4F4F6"),
    "text_sec": QColor("#A6A6BA"),
    "text_dim": QColor("#6E6E86"),
    "field":    QColor(10, 10, 24, 179),     # rgba(10,10,24,.7)
    "grid":     QColor(250, 204, 21, 18),
}

LIGHT = {
    **_SHARED,
    "scheme":   "light",
    "bg0":      QColor("#FFFDF4"),
    "bg1":      QColor("#F3EEDE"),
    "bg2":      QColor("#E7DEC6"),
    "glass":    QColor(255, 253, 247, 240),  # rgba(255,253,247,.94)
    "border":   QColor(202, 159, 10, 107),   # rgba(202,159,10,.42)
    "text_pri": QColor("#1B1A12"),
    "text_sec": QColor("#5A5642"),
    "text_dim": QColor("#8A8470"),
    "field":    QColor(255, 255, 255, 255),
    "grid":     QColor(202, 159, 10, 30),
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
        self._app.setStyleSheet(app_stylesheet())
        _restyle_all()
        self.changed.emit()

    def _on_os_change(self, _scheme):
        if self._mode == "auto":
            self.apply()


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

def _mono(size: int = 11, bold: bool = False) -> QFont:
    f = QFont("JetBrains Mono")
    f.setStyleHint(QFont.StyleHint.Monospace)
    if not f.exactMatch():
        f = QFont("Courier New")
        f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPointSize(size)
    f.setBold(bold)
    return f


def _ui(size: int = 13, bold: bool = False) -> QFont:
    f = QFont("Helvetica Neue")
    f.setPointSize(size)
    f.setBold(bold)
    f.setStyleHint(QFont.StyleHint.SansSerif)
    return f


# ---------------------------------------------------------------------------
# Background mixin – radial gradient + perspective grid (theme-aware)
# ---------------------------------------------------------------------------

class BackgroundMixin:

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        grad = QRadialGradient(w / 2, h / 3, max(w, h) * 0.85)
        grad.setColorAt(0.0, PAL["bg0"])
        grad.setColorAt(0.5, PAL["bg1"])
        grad.setColorAt(1.0, PAL["bg2"])
        p.fillRect(0, 0, w, h, grad)

        p.setPen(QPen(PAL["grid"], 1))
        cx, hy = w / 2, h * 0.42
        n_lines, spread = 22, w * 1.1
        for i in range(n_lines + 1):
            x_bot = -spread / 2 + spread * i / n_lines
            p.drawLine(QPointF(cx, hy), QPointF(x_bot, float(h)))
        n_horiz = 14
        for j in range(1, n_horiz + 1):
            frac = j / n_horiz
            y = hy + (h - hy) * frac
            t = frac ** 1.6
            p.drawLine(QPointF(cx - spread / 2 * t, y), QPointF(cx + spread / 2 * t, y))

        super().paintEvent(event)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# GlassPanel – theme-aware card
# ---------------------------------------------------------------------------

class GlassPanel(QFrame):

    def __init__(self, parent=None, radius: int = 12):
        super().__init__(parent)
        self._radius = radius
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent; border: none;")
        track_theme(self)

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.setBrush(QBrush(PAL["glass"]))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(r, self._radius, self._radius)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(PAL["border"], 1.2))
        p.drawRoundedRect(r.adjusted(0.6, 0.6, -0.6, -0.6), self._radius, self._radius)
        super().paintEvent(event)


# ---------------------------------------------------------------------------
# PolyButton – slanted parallelogram push-button (primary / ghost / danger)
# ---------------------------------------------------------------------------

class PolyButton(QPushButton):

    SKEW = 14

    def __init__(self, text: str = "", variant: str = "primary",
                 small: bool = False, parent=None):
        super().__init__(text, parent)
        self.variant = variant
        self.small = small
        self._hovered = False
        self._pressed = False
        h = 36 if small else 46
        self.setMinimumHeight(h)
        self.setMinimumWidth(108 if small else 150)
        self.setFont(_ui(11 if small else 12, bold=True))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setStyleSheet("background: transparent; border: none;")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        track_theme(self)

    def enterEvent(self, e):  # noqa: N802
        self._hovered = True; self.update(); super().enterEvent(e)

    def leaveEvent(self, e):  # noqa: N802
        self._hovered = self._pressed = False; self.update(); super().leaveEvent(e)

    def mousePressEvent(self, e):  # noqa: N802
        self._pressed = True; self.update(); super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):  # noqa: N802
        self._pressed = False; self.update(); super().mouseReleaseEvent(e)

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h, sk = self.width(), self.height(), self.SKEW
        path = QPainterPath()
        path.moveTo(sk, 0); path.lineTo(w, 0); path.lineTo(w - sk, h); path.lineTo(0, h)
        path.closeSubpath()

        enabled = self.isEnabled()
        if self.variant == "primary":
            base = PAL["yellow_hover"] if self._hovered else PAL["yellow"]
            if self._pressed:
                base = base.darker(115)
            border = QColor(0, 0, 0, 60)
            text_col = PAL["ink"]
        elif self.variant == "danger":
            base = QColor(PAL["err"]); base.setAlpha(40 if not self._hovered else 70)
            border = PAL["err"]
            text_col = PAL["err"]
        else:  # ghost
            base = QColor(PAL["yellow"]); base.setAlpha(30 if self._hovered else 0)
            border = PAL["yellow"]
            text_col = PAL["yellow"]

        if not enabled:
            base.setAlpha(min(base.alpha(), 40))
            text_col = PAL["text_dim"]
            border = PAL["border"]

        p.setBrush(QBrush(base))
        p.setPen(QPen(border, 1.4))
        p.drawPath(path)
        p.setPen(QPen(text_col))
        p.setFont(self.font())
        p.drawText(path.boundingRect().adjusted(sk / 2, 0, -sk / 2, 0),
                   Qt.AlignmentFlag.AlignCenter, self.text())

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self.text()) + self.SKEW * 2 + 36
        h = 36 if self.small else 46
        return QSize(max(text_w, 108 if self.small else 150), h)


# ---------------------------------------------------------------------------
# ToggleSwitch (bool)
# ---------------------------------------------------------------------------

class ToggleSwitch(QWidget):

    toggled = Signal(bool)

    def __init__(self, checked: bool = False, parent=None):
        super().__init__(parent)
        self._checked = checked
        self.setFixedSize(46, 26)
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
            self._checked = not self._checked
            self.update()
            self.toggled.emit(self._checked)
        super().mouseReleaseEvent(e)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(1, 1, self.width() - 2, self.height() - 2)
        if self._checked:
            p.setBrush(QBrush(PAL["yellow"]))
            p.setPen(Qt.PenStyle.NoPen)
        else:
            p.setBrush(QBrush(PAL["field"]))
            p.setPen(QPen(PAL["border"], 1.2))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        d = self.height() - 8
        x = self.width() - d - 4 if self._checked else 4
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(PAL["ink"] if self._checked else PAL["text_sec"]))
        p.drawEllipse(QRectF(x, 4, d, d))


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
        idx = max(0, min(len(self._options) - 1, idx))
        if idx != self._index:
            self._index = idx
            self.update()
            self.changed.emit(self.current())
        super().mouseReleaseEvent(e)

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        # segments are drawn equal-width, so size to the widest option × count
        widest = max(fm.horizontalAdvance(o) for o in self._options)
        w = (widest + 24) * len(self._options)
        return QSize(max(160, w), 30)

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
                p.setBrush(QBrush(PAL["yellow"]))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(seg.adjusted(2, 2, -2, -2), 5, 5)
                p.setPen(QPen(PAL["ink"]))
            else:
                p.setPen(QPen(PAL["text_sec"]))
            p.setFont(self.font())
            p.drawText(seg, Qt.AlignmentFlag.AlignCenter, opt)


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
            p.setBrush(QBrush(PAL["yellow"]))
            p.drawRoundedRect(filled, track.height() / 2, track.height() / 2)

        cx = track.left() + track.width() * frac
        cy = track.center().y()
        p.setBrush(QBrush(PAL["yellow"]))
        p.setPen(QPen(PAL["ink"], 1.2))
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
            selection-background-color:{PAL['yellow'].name()};
            selection-color:{PAL['ink'].name()};
        }}""")


def _style_stepbtn(w: QWidget):
    w.setStyleSheet(f"""
        QPushButton {{
            background:{rgba(PAL['field'])};
            color:{PAL['yellow'].name()};
            border:1px solid {rgba(PAL['border'])};
            border-radius:7px;
        }}
        QPushButton:hover {{ background:{rgba(PAL['yellow'])}; color:{PAL['ink'].name()}; }}""")


def _style_console(w: QWidget):
    w.setStyleSheet(f"""
        QTextEdit {{
            background:{rgba(PAL['field'])};
            color:{PAL['text_sec'].name()};
            border:1px solid {rgba(PAL['border'])};
            border-radius:8px; padding:8px;
            selection-background-color:{PAL['yellow'].name()};
            selection-color:{PAL['ink'].name()};
        }}""")


def app_stylesheet() -> str:
    return f"""
        QWidget {{ font-family:"Helvetica Neue", Arial, sans-serif; font-size:12px;
                   color:{PAL['text_pri'].name()}; }}
        QScrollArea {{ background:transparent; border:none; }}
        QScrollBar:vertical {{ background:transparent; width:10px; margin:2px; }}
        QScrollBar::handle:vertical {{ background:{rgba(PAL['border'])}; border-radius:5px; min-height:30px; }}
        QScrollBar::handle:vertical:hover {{ background:{rgba(PAL['yellow'])}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
        QScrollBar:horizontal {{ background:transparent; height:10px; margin:2px; }}
        QScrollBar::handle:horizontal {{ background:{rgba(PAL['border'])}; border-radius:5px; min-width:30px; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width:0; }}
        QComboBox {{ background:{rgba(PAL['field'])}; color:{PAL['text_pri'].name()};
                     border:1px solid {rgba(PAL['border'])}; border-radius:7px; padding:4px 10px; }}
        QComboBox QAbstractItemView {{ background:{PAL['bg1'].name()}; color:{PAL['text_pri'].name()};
                     selection-background-color:{PAL['yellow'].name()}; selection-color:{PAL['ink'].name()}; }}
        QToolTip {{ background:{PAL['bg1'].name()}; color:{PAL['text_pri'].name()};
                    border:1px solid {PAL['yellow'].name()}; border-radius:4px; padding:4px; }}
        QMessageBox, QInputDialog {{ background:{PAL['bg1'].name()}; color:{PAL['text_pri'].name()}; }}
    """


def _label(text: str, size: int = 12, bold: bool = False, tone: str = "text_pri") -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(_ui(size, bold))
    register_style(lbl, lambda w: w.setStyleSheet(f"color:{PAL[tone].name()}; background:transparent;"))
    return lbl


def _eyebrow(text: str) -> QLabel:
    lbl = QLabel(text.upper())
    f = _ui(10, bold=True)
    f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.5)
    lbl.setFont(f)
    register_style(lbl, lambda w: w.setStyleSheet(f"color:{PAL['text_dim'].name()}; background:transparent;"))
    return lbl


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
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 8, 0, 8)
    h.setSpacing(16)
    # The description label is kept on the row so a caller can swap it for
    # an explanation of why the row is greyed out and restore it again -
    # see SetupScreen._set_row_reason (docs/config-ux-plan.md §4.3), which
    # needs the original text back once the condition clears.
    #
    # Descriptions are now up to three sentences (what it does / what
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
