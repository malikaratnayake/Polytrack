"""
polytrack_ui.py
===============
PySide6 graphical interface for Polytrack – insect tracking and pollination
monitoring.  A three-stage workflow:

    Stage 1 — Setup       (configuration: rail of 4 sections + form)
    Stage 2 — Processing  (batch dashboard: queue, stats, live preview, console)
    Stage 3 — Validation  (review tracked output, label tracks, tune config)

The app opens directly on Setup.  A header stepper shows ① Setup → ② Processing
→ ③ Validation. Theming supports Auto (OS-follow) / Light / Dark.

Run
---
    python polytrack_ui.py
"""

from __future__ import annotations

import copy
import os
import re
import sys
import time
import signal
import tempfile
from pathlib import Path

import yaml

from polytrack.validation.configpath import get_path, set_path  # noqa: E402
from polytrack.validation.screen import ValidationScreen  # noqa: E402
from polytrack.config.schema import (  # noqa: E402
    SCHEMA, help_for, unit_for, GROUP_NOTES, GROUP_DEPS, FIELD_DEPS,
    TIER_ESSENTIAL, TIER_TUNING, TIER_EXPERT)
from polytrack import __version__ as POLYTRACK_VERSION  # noqa: E402

from PySide6.QtCore import (
    Qt, QProcess, QProcessEnvironment, QTimer, QPointF, QRectF, QSize, QObject, Signal,
)
from PySide6.QtGui import (
    QColor, QFont, QPainter, QPainterPath, QPen, QRadialGradient, QBrush,
    QPixmap, QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QStackedWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QLineEdit, QTextEdit, QFileDialog,
    QSpinBox, QDoubleSpinBox, QComboBox,
    QScrollArea, QSizePolicy, QFrame, QMessageBox, QProgressBar, QInputDialog,
)

# ---------------------------------------------------------------------------
# Theme system + generic chrome (PAL, ThemeManager, GlassPanel, PolyButton,
# StatusPill, Segmented, PathPicker, ...) live in uikit.py, shared with
# src/polytrack/validation/{video,screen}.py so both sides of the Setup/Processing/
# Validation split follow one theme without a circular import (see
# uikit.py's module docstring). uikit.THEME is set once in main() below;
# everything else here reaches it indirectly through track_theme()/
# register_style(), which are themselves defined in uikit.py.
# ---------------------------------------------------------------------------

from polytrack import uikit
from polytrack.uikit import (
    PAL, ThemeManager, register_style, track_theme, rgba,
    _mono, _ui, BackgroundMixin, GlassPanel, PolyButton, ToggleSwitch,
    Segmented, Stepper, Slider, StatusPill, _style_field, _style_stepbtn,
    _style_console, app_stylesheet, _label, _eyebrow, form_row, PathPicker,
)

# ---------------------------------------------------------------------------
# Logo lockup
# ---------------------------------------------------------------------------

class LogoLockup(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        mark = QLabel("N")
        mf = _ui(20, bold=True)
        mark.setFont(mf)
        register_style(mark, lambda w: w.setStyleSheet(
            f"color:{PAL['yellow'].name()}; border:2px solid {PAL['yellow'].name()};"
            f"border-radius:8px; padding:1px 9px; background:transparent;"))
        lay.addWidget(mark)

        txt = QVBoxLayout(); txt.setSpacing(0)
        self._title = QLabel()
        self._title.setTextFormat(Qt.TextFormat.RichText)
        tf = _ui(17, bold=True)
        tf.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.5)
        self._title.setFont(tf)
        self._sub = QLabel(f"v{POLYTRACK_VERSION}")
        self._sub.setFont(_ui(9, bold=True))
        register_style(self, self._restyle)
        txt.addWidget(self._title)
        txt.addWidget(self._sub)
        lay.addLayout(txt)

    def _restyle(self, _w=None):
        self._title.setText(
            f"<span style='color:{PAL['text_pri'].name()}'>POLY</span>"
            f"<span style='color:{PAL['yellow'].name()}'>TRACK</span>")
        self._sub.setStyleSheet(f"color:{PAL['text_dim'].name()}; background:transparent;")


# ---------------------------------------------------------------------------
# Header stepper chip
# ---------------------------------------------------------------------------

class StepChip(QPushButton):

    def __init__(self, number: int, text: str, parent=None):
        super().__init__(parent)
        self.number = number
        self._text = text
        self._active = False
        self._done = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFont(_ui(11, bold=True))
        self.setFixedHeight(34)
        self.setStyleSheet("border:none; background:transparent;")
        track_theme(self)

    def set_state(self, active: bool, done: bool):
        self._active, self._done = active, done
        self.update()

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        return QSize(fm.horizontalAdvance(self._text) + 64, 34)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        if self._active:
            p.setBrush(QBrush(PAL["yellow"]))
            p.setPen(Qt.PenStyle.NoPen)
        else:
            bg = QColor(PAL["glass"])
            p.setBrush(QBrush(bg))
            p.setPen(QPen(PAL["border"], 1))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 17, 17)

        badge_col = PAL["ink"] if self._active else PAL["text_sec"]
        cr = QRectF(8, (self.height() - 20) / 2, 20, 20)
        if self._active:
            p.setBrush(QBrush(QColor(PAL["ink"])))
        else:
            p.setBrush(QBrush(PAL["yellow"] if self._done else QColor(PAL["border"])))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(cr)
        p.setPen(QPen(PAL["yellow"] if self._active else (PAL["ink"] if self._done else PAL["text_dim"])))
        p.setFont(_ui(10, bold=True))
        p.drawText(cr, Qt.AlignmentFlag.AlignCenter, "✓" if self._done else str(self.number))

        p.setPen(QPen(PAL["ink"] if self._active else PAL["text_sec"]))
        p.setFont(self.font())
        p.drawText(r.adjusted(34, 0, -10, 0),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._text)


class HeaderBar(QWidget):

    STEPS = ("Setup", "Processing", "Validation")

    def __init__(self, on_step, on_theme, parent=None):
        super().__init__(parent)
        self.setFixedHeight(64)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        track_theme(self)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(24, 12, 24, 12)
        lay.setSpacing(16)

        lay.addWidget(LogoLockup())
        lay.addSpacing(12)

        self.steps: list[StepChip] = []
        for i, name in enumerate(self.STEPS):
            if i:
                arrow = QLabel("→"); arrow.setFont(_ui(14, bold=True))
                register_style(arrow, lambda w: w.setStyleSheet(f"color:{PAL['text_dim'].name()};"))
                lay.addWidget(arrow)
            chip = StepChip(i + 1, name)
            # clicked emits a bool (checked state); idx=i binds the loop
            # variable at connect-time instead of by reference.
            chip.clicked.connect(lambda _checked=False, idx=i: on_step(idx))
            self.steps.append(chip)
            lay.addWidget(chip)

        lay.addStretch()

        self.run_pill = StatusPill("● no source folder set", tone="text_dim")
        lay.addWidget(self.run_pill)

        self.theme_seg = Segmented(["Auto", "Light", "Dark"], "Auto")
        self.theme_seg.setFixedWidth(180)
        self.theme_seg.changed.connect(lambda v: on_theme(v.lower()))
        lay.addWidget(self.theme_seg)

        self.set_stage(0)

    def set_stage(self, idx: int):
        for i, chip in enumerate(self.steps):
            chip.set_state(active=(i == idx), done=(i < idx))

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), PAL["bg1"])
        p.setPen(QPen(PAL["border"], 1))
        p.drawLine(0, self.height() - 1, self.width(), self.height() - 1)


# ---------------------------------------------------------------------------
# Stage 1 — Setup
# ---------------------------------------------------------------------------

# SCHEMA is config's single source of truth for which tier a field belongs
# to (see config/schema.py and docs/config-ux-plan.md §2); this lets the
# Setup screen honour that for every hand-written _add()/_bind() row
# without re-declaring it per row. Keyed by the field's own dotted path; a
# bound widget for a list element (e.g. include_zone_coord's 4 Steppers)
# falls back to the list's own path with the trailing index dropped, since
# schema declares those as one field.
_TIER_PATHS = {tuple(f.path): f.tier for f in SCHEMA}

# Rows the Setup screen owns that are NOT schema fields - the CLI run
# options (--skip-existing/--num-workers/--gpu-ids) have no YAML key, so
# they carry their tier here instead of via _TIER_PATHS.
_RUN_OPTION_TIERS = {
    "skip_existing": TIER_ESSENTIAL,
    "num_workers": TIER_TUNING,
    "gpu_ids": TIER_EXPERT,
}

# Most-visible-wins ordering, used when one row carries several bindings
# (a WxH pair whose two fields sit in different tiers renders at the more
# visible of the two - hiding half a composite control would be worse than
# showing one extra field).
_TIER_RANK = {TIER_ESSENTIAL: 0, TIER_TUNING: 1, TIER_EXPERT: 2}


def _tier_of_path(path: list) -> str:
    key = tuple(path)
    if key in _TIER_PATHS:
        return _TIER_PATHS[key]
    if key and isinstance(key[-1], int) and key[:-1] in _TIER_PATHS:
        return _TIER_PATHS[key[:-1]]
    return TIER_TUNING


def _is_advanced_path(path: list) -> bool:
    """Back-compat wrapper - "advanced" is now exactly the expert tier."""
    return _tier_of_path(path) == TIER_EXPERT


RAIL_SECTIONS = [
    ("A", "Input & Output", "Folders, device, video output"),
    ("B", "Insect Tracking", "Detection, motion model, zones"),
    ("C", "Detection Models", "YOLO/RF-DETR + foreground segmentation"),
    ("D", "Flower Tracking", "Pollination targets & shading"),
    ("E", "Stitching", "Offline tracklet reconstruction"),
]


class RailItem(QPushButton):

    def __init__(self, badge: str, title: str, desc: str, parent=None):
        super().__init__(parent)
        self.badge, self.title, self.desc = badge, title, desc
        self._active = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(58)
        self.setStyleSheet("border:none; background:transparent; text-align:left;")
        track_theme(self)

    def set_active(self, v: bool):
        self._active = v
        self.update()

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        if self._active:
            bg = QColor(PAL["yellow"]); bg.setAlpha(28)
            p.setBrush(QBrush(bg))
            p.setPen(QPen(PAL["border"], 1))
            p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 9, 9)
            p.setBrush(QBrush(PAL["yellow"]))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(0, 8, 3, self.height() - 16), 1.5, 1.5)

        br = QRectF(14, (self.height() - 26) / 2, 26, 26)
        p.setBrush(QBrush(PAL["yellow"] if self._active else QColor(PAL["border"])))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(br, 6, 6)
        p.setPen(QPen(PAL["ink"] if self._active else PAL["text_sec"]))
        p.setFont(_ui(11, bold=True))
        p.drawText(br, Qt.AlignmentFlag.AlignCenter, self.badge)

        p.setPen(QPen(PAL["text_pri"]))
        p.setFont(_ui(12, bold=True))
        p.drawText(QRectF(52, 8, self.width() - 60, 20),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.title)
        p.setPen(QPen(PAL["text_dim"]))
        p.setFont(_ui(9))
        p.drawText(QRectF(52, 30, self.width() - 60, 18),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.desc)


class AutoOrStepper(QWidget):
    """A Stepper plus an "Auto" toggle, bound as ONE control under the
    Setup screen's existing kind="num" binding - no new binding kind
    needed. value()/set_value() mirror Stepper's own interface (see
    uikit.py's Slider docstring for the established convention this
    follows), just returning/accepting the literal string "auto" when the
    toggle is on instead of a number.

    Used for insect_tracking.detector_properties.fgbg_detection.
    downscale_factor, which can choose its own reduction factor when set
    to "auto" - see docs/low-res-fgbg-plan.md.
    """

    def __init__(self, stepper: Stepper, parent=None):
        super().__init__(parent)
        self._stepper = stepper
        self._toggle = ToggleSwitch()
        self._toggle.toggled.connect(self._on_toggled)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(self._stepper)
        lay.addWidget(self._toggle)
        auto_label = _label("Auto", size=11, tone="text_dim")
        lay.addWidget(auto_label)
        lay.addStretch()

        self._on_toggled(self._toggle.isChecked())

    def _on_toggled(self, checked: bool):
        self._stepper.setEnabled(not checked)

    # ---- Stepper-compatible interface (see class docstring) ----
    def _on_edit(self):
        # Flushes the Stepper's own pending text-field edit - _collect()/
        # _read_widget_value() call this via hasattr() before reading
        # value(), exactly as they would on a plain Stepper.
        self._stepper._on_edit()

    def value(self):
        return "auto" if self._toggle.isChecked() else self._stepper.value()

    def set_value(self, v):
        is_auto = isinstance(v, str) and v.strip().lower() == "auto"
        self._toggle.setChecked(is_auto)
        if not is_auto:
            self._stepper.set_value(v)
        self._on_toggled(is_auto)


class SetupScreen(BackgroundMixin, QWidget):

    # Emitted whenever the Source folder's video count is (re)computed -
    # on load and on every edit - so PolytrackApp can reflect it in the
    # header pill instead of that pill being a permanent hardcoded guess.
    videoCountChanged = Signal(int)

    def __init__(self, on_continue, parent=None):
        super().__init__(parent)
        self._on_continue = on_continue
        self._config: dict = {}
        self._config_as_loaded: dict = {}
        self._config_path: str | None = None
        self._bindings: list[dict] = []
        self._zone_label: QLabel | None = None
        self._tags_label: QLabel | None = None
        self._flower_tags_label: QLabel | None = None
        # Section widget currently being populated by a _sec_*() builder -
        # set by _section_widget(), read by _bind() so every binding knows
        # which section's content widget it lives under. _collect_advanced_
        # rows() walks a bound control up to that widget to find the row
        # to hide, without needing every composite-row call site (zone
        # grids, resolution pairs, ...) to report its own row explicitly.
        self._current_section_widget: QWidget | None = None
        self._current_section_layout = None
        # Tier disclosure state (docs/config-ux-plan.md §2). _groups is
        # filled by _group(); _row_tiers/_extra_tiers and the per-section
        # _tuning_open map are resolved by _index_groups() once every
        # section has been built.
        self._groups: list[dict] = []
        self._row_tiers: dict[int, str] = {}
        self._row_paths: dict[int, set] = {}
        self._row_group_deps: dict[int, tuple] = {}
        self._extra_tiers: dict[int, str] = {}
        self._tuning_open: dict[int, bool] = {}
        self._tuning_rows: dict[int, QWidget] = {}
        self._show_expert = False
        self._detector_toggles: dict[str, ToggleSwitch] = {}
        self._fps_cache: dict[str, float | None] = {}
        self._build()
        self._autoload()

    # ---- construction ----
    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(24, 8, 24, 16)
        root.setSpacing(18)

        # Rail
        rail_panel = GlassPanel()
        rail_panel.setFixedWidth(228)
        rl = QVBoxLayout(rail_panel)
        rl.setContentsMargins(14, 18, 14, 18)
        rl.setSpacing(6)
        rl.addWidget(_eyebrow("Configuration"))
        rl.addSpacing(6)
        self._rail_items: list[RailItem] = []
        for i, (badge, title, desc) in enumerate(RAIL_SECTIONS):
            item = RailItem(badge, title, desc)
            item.clicked.connect(lambda _=False, idx=i: self._select_section(idx))
            self._rail_items.append(item)
            rl.addWidget(item)
        rl.addStretch()
        adv_row = QWidget()
        adv_h = QHBoxLayout(adv_row)
        adv_h.setContentsMargins(0, 0, 0, 0)
        adv_h.setSpacing(8)
        self._advanced_toggle = ToggleSwitch()
        self._advanced_toggle.toggled.connect(self._on_advanced_toggled)
        adv_h.addWidget(self._advanced_toggle)
        adv_h.addWidget(_label("Show advanced fields", size=11))
        adv_row.setToolTip(
            "Algorithm internals with tuned defaults. Changing one without "
            "ground truth to measure against usually makes tracking worse.")
        adv_h.addStretch()
        rl.addWidget(adv_row)
        root.addWidget(rail_panel)

        # Content + action bar
        right = QVBoxLayout()
        right.setSpacing(14)

        content_panel = GlassPanel()
        cv = QVBoxLayout(content_panel)
        cv.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget()
        cv.addWidget(self._stack)
        for builder in (self._sec_io, self._sec_insect, self._sec_models, self._sec_flower,
                        self._sec_stitching):
            self._stack.addWidget(self._scroll(builder()))
        self._index_groups()
        self._apply_tier_visibility()
        right.addWidget(content_panel, 1)

        # Action bar
        bar = GlassPanel()
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(18, 10, 18, 10)
        bl.setSpacing(12)
        self._file_lbl = _label("No config loaded", size=11, tone="text_sec")
        bl.addWidget(_eyebrow("Config"))
        bl.addWidget(self._file_lbl)
        self._valid_pill = StatusPill("checking…", tone="warn")
        bl.addWidget(self._valid_pill)
        bl.addStretch()
        load_btn = PolyButton("Load config", variant="ghost", small=True)
        new_btn = PolyButton("New template", variant="ghost", small=True)
        preset_btn = PolyButton("New from preset", variant="ghost", small=True)
        save_btn = PolyButton("Save config", variant="ghost", small=True)
        cont_btn = PolyButton("Continue to Processing  →", variant="primary")
        load_btn.clicked.connect(self._open_config)
        new_btn.clicked.connect(self._new_template)
        preset_btn.clicked.connect(self._new_from_preset)
        save_btn.clicked.connect(lambda: self._save_config())
        cont_btn.clicked.connect(self._continue)
        bl.addWidget(load_btn)
        bl.addWidget(new_btn)
        bl.addWidget(preset_btn)
        bl.addWidget(save_btn)
        bl.addWidget(cont_btn)
        right.addWidget(bar)

        root.addLayout(right, 1)
        self._select_section(0)

    def _scroll(self, inner: QWidget) -> QScrollArea:
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(inner)
        return sc

    def _section_widget(self, eyebrow: str, subtitle: str) -> tuple[QWidget, QVBoxLayout]:
        w = QWidget()
        w.setStyleSheet("background:transparent;")
        v = QVBoxLayout(w)
        v.setContentsMargins(28, 22, 28, 22)
        v.setSpacing(2)
        v.addWidget(_label(eyebrow, size=17, bold=True))
        v.addWidget(_label(subtitle, size=11, tone="text_dim"))
        v.addSpacing(10)

        # Per-section tuning disclosure (docs/config-ux-plan.md §2.1).
        # Sits above the first group so it reads as a control over the
        # whole section, and is added before any _group() call so the
        # layout slicing in _index_groups() never picks it up as group
        # content. Open by default: tuning fields are the ones a user is
        # expected to revisit after their first run.
        tuning_row = QWidget()
        th = QHBoxLayout(tuning_row)
        th.setContentsMargins(0, 0, 0, 6)
        th.setSpacing(8)
        tuning_toggle = ToggleSwitch(True)
        tuning_toggle.toggled.connect(
            lambda checked, sw=w: self._on_tuning_toggled(sw, checked))
        th.addWidget(tuning_toggle)
        th.addWidget(_label("Tuning options", size=11))
        th.addStretch()
        tuning_row.setToolTip(
            "Settings with sensible defaults that you may want to revisit "
            "after looking at your first run's output. Turn this off to see "
            "only what a run cannot start without.")
        v.addWidget(tuning_row)

        self._current_section_widget = w
        self._current_section_layout = v
        self._tuning_open[id(w)] = True
        self._tuning_rows[id(w)] = tuning_row
        return w, v

    def _group(self, layout: QVBoxLayout, title: str):
        """Start a new group, recording where in `layout` it begins.

        Everything added between this call and the next one belongs to the
        group: its own header chrome, any explanatory note, and its rows.
        _index_groups() slices the layout on those boundaries afterwards,
        so a group's contents are discovered rather than reported by each
        call site - the same reason _collect_rows_by_tier() walks parents
        instead of asking composite rows to register themselves."""
        spacer = QWidget()
        spacer.setFixedHeight(8)
        layout.addWidget(spacer)
        header = _eyebrow(title)
        layout.addWidget(header)
        chrome = [spacer, header]
        note_text = GROUP_NOTES.get(title)
        if note_text:
            note = _label(note_text, size=10, tone="text_dim")
            note.setWordWrap(True)
            layout.addWidget(note)
            chrome.append(note)
        self._groups.append({
            "title": title,
            "layout": layout,
            "section": self._current_section_widget,
            "start": layout.count() - len(chrome),   # the spacer's own index
            "chrome": chrome,
            "widgets": [],
        })

    def _hsep(self, layout: QVBoxLayout):
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFixedHeight(1)
        register_style(line, lambda w: w.setStyleSheet(f"background:{rgba(PAL['border'])}; border:none;"))
        layout.addWidget(line)

    # ---- binding registration ----
    def _bind(self, control, path, kind, opts=None, optional=False):
        self._bindings.append({
            "control": control, "path": path, "kind": kind, "opts": opts or {},
            "optional": optional, "populated_value": None,
            "section": self._current_section_widget,
            # The widget's own default, captured before any config is
            # loaded, so loading a config that omits the key restores it
            # instead of keeping the previously loaded config's value.
            "initial_checked": control.isChecked() if kind == "bool" else None,
        })
        return control

    def _add(self, layout, title, control, path, kind, opts=None, optional=False,
             desc=None):
        """Add one bound form row. The row's subtitle comes from that
        field's own schema.Field.help unless `desc` overrides it - see
        schema.help_for() for why the Setup screen no longer carries a
        second, independently-drifting copy of every description."""
        self._bind(control, path, kind, opts, optional=optional)
        layout.addWidget(
            form_row(title, desc if desc is not None else help_for(path), control))

    # ---- detector membership ----
    # insect_tracking.detectors is list membership over dl_detection /
    # fgbg_detection / secondary_verification (see insect_tracker.py's
    # detectors_in_use). Before this, only secondary_verification was
    # reachable from the Setup screen, so turning motion detection off -
    # the single biggest source of spurious tracks in windy footage -
    # meant hand-editing YAML. All three now share one binding kind,
    # distinguished by opts["value"].
    _DETECTOR_LABELS = {
        "dl_detection": "AI detector",
        "fgbg_detection": "Motion detection",
        "secondary_verification": "Second-opinion checking",
    }

    def _detector_toggle(self, member: str) -> ToggleSwitch:
        toggle = ToggleSwitch()
        self._detector_toggles[member] = toggle
        toggle.toggled.connect(
            lambda checked, m=member: self._on_detector_toggled(m, checked))
        return toggle

    def _enforce_last_detector(self, member: str, checked: bool) -> bool:
        """Revert an attempt to switch off the last remaining detector.

        Returns True if the toggle was reverted, so the caller knows to
        explain why. Kept free of any dialog so the rule itself is
        testable headlessly - a modal QMessageBox inside the signal
        handler blocks forever under QT_QPA_PLATFORM=offscreen."""
        if checked:
            return False
        if any(t.isChecked() for t in self._detector_toggles.values()):
            return False
        toggle = self._detector_toggles[member]
        toggle.blockSignals(True)
        toggle.setChecked(True)
        toggle.blockSignals(False)
        toggle.update()
        return True

    def _on_detector_toggled(self, member: str, checked: bool):
        """main.py refuses to run with an empty detectors list, so rather
        than letting the user save a config that cannot start, the last
        remaining detector simply will not switch off."""
        if not self._enforce_last_detector(member, checked):
            return
        QMessageBox.information(
            self, "At least one detector is required",
            f"{self._DETECTOR_LABELS[member]} is the only detection method still "
            "switched on, so it cannot be turned off.\n\nPolytrack needs at least "
            "one way of finding insects: the AI detector, motion detection, or both.")

    # ---- dependency evaluation (docs/config-ux-plan.md §4.3) ----
    def _widget_value(self, path):
        """Current value of a config path, read from the live widgets
        rather than from self._config, so dependencies react as the user
        edits instead of only on load/save.

        insect_tracking.detectors is the one path with several bindings -
        the three membership toggles - so it is rebuilt as a list here."""
        key = tuple(path)
        if key == ("insect_tracking", "detectors"):
            return [m for m, t in self._detector_toggles.items() if t.isChecked()]
        for b in self._bindings:
            if tuple(b["path"]) != key:
                continue
            ctrl, kind, opts = b["control"], b["kind"], b["opts"]
            try:
                if kind == "bool":
                    return ctrl.isChecked()
                if kind in ("seg", "seg_list"):
                    return ctrl.current()
                if kind == "seg_map_list":
                    return opts["map"][ctrl.current()]
                if kind in ("num", "num_list", "num_index"):
                    return ctrl.value()
                if kind == "path":
                    return ctrl.text().strip()
            except Exception:
                return None
        return None

    def _resolve_architecture(self, arch_path) -> str:
        """An architecture of "auto" is inferred from the model file's own
        extension at load time (see detection_backends.py's build_backend);
        mirror that here so an "auto" field still greys out the options
        that will not apply to the model actually selected."""
        arch = self._widget_value(arch_path)
        if arch in ("yolo", "rfdetr"):
            return arch
        model = self._widget_value(tuple(arch_path)[:-1] + ("model",)) or ""
        return "rfdetr" if str(model).lower().endswith(".pth") else "yolo"

    def _dep_holds(self, dep) -> bool:
        op = dep.op
        if op == "any_truthy":
            return any(bool(self._widget_value(p)) for p in dep.path)
        value = self._widget_value(dep.path)
        if op == "truthy":
            return bool(value)
        if op == "falsy":
            return not bool(value)
        if op == "eq":
            return value == dep.value
        if op == "ne":
            return value != dep.value
        if op == "contains":
            return isinstance(value, list) and dep.value in value
        if op == "not_contains":
            return not (isinstance(value, list) and dep.value in value)
        if op == "gte":
            try:
                return float(value) >= float(dep.value)
            except (TypeError, ValueError):
                return True
        if op == "arch_is":
            return self._resolve_architecture(dep.path) == dep.value
        return True

    def _deps_for_row(self, row: QWidget) -> tuple:
        """Every Dep that applies to a row: its own fields' FIELD_DEPS plus
        its group's GROUP_DEPS. A Dep that names a path the row itself is
        bound to is dropped, so a switch is never hidden by its own
        condition (wind_yolo_only lives inside the group it controls)."""
        own_paths = self._row_paths.get(id(row), frozenset())
        deps = []
        for path in own_paths:
            deps.extend(FIELD_DEPS.get(path, ()))
        deps.extend(self._row_group_deps.get(id(row), ()))
        return tuple(d for d in deps
                     if d.op == "any_truthy" or tuple(d.path) not in own_paths)

    def _row_dep_state(self, row: QWidget) -> tuple[bool, bool, str]:
        """(visible, enabled, reason) for one row under the current state.

        Every dep is evaluated, not just up to the first failure: hiding
        outranks greying, so a row that fails both a "hide" and a
        "disable" dep must disappear rather than linger greyed out. The
        concrete case is detect_shadows, which is greyed below a movement
        threshold of 127 AND hidden entirely when motion detection is off
        - short-circuiting on the first failure left it on screen."""
        disabled_reason = ""
        for dep in self._deps_for_row(row):
            if self._dep_holds(dep):
                continue
            if dep.mode != "disable":
                return False, True, ""
            if not disabled_reason:
                disabled_reason = dep.reason
        if disabled_reason:
            return True, False, disabled_reason
        return True, True, ""

    def _set_row_reason(self, row: QWidget, reason: str):
        """Show `reason` in place of a greyed row's help text, or restore
        the original help when `reason` is empty. A row built by something
        other than form_row (a composite pair) simply has no label to
        swap, so this is a no-op for it."""
        label = getattr(row, "desc_label", None)
        full = getattr(row, "desc_text", "")
        if label is None:
            row.setToolTip(reason or full)
            return
        # Restore the SHORT form, not the full help - the inline subtitle
        # only ever shows the first sentence (see uikit.form_row), and the
        # rest stays on the tooltip.
        wanted = reason or getattr(row, "desc_short", full)
        if label.text() != wanted:
            label.setText(wanted)
        row.setToolTip(reason or full)

    def _apply_dependencies(self):
        """Re-evaluate every row's dependencies and repaint. Called on load
        and whenever a bound control that something depends on changes."""
        self._apply_tier_visibility()

    def _row_widget_for(self, binding) -> QWidget | None:
        """The top-level row widget a binding lives in: walk the bound
        control up its parent chain to the direct child of its own section
        widget. Covers both a plain _add() row (where the bound control IS
        that child) and a composite row like a zone grid or a WxH pair
        (where it is nested a level or two deeper), with no per-call-site
        bookkeeping needed."""
        section = binding.get("section")
        if section is None:
            return None
        node = binding["control"]
        while node is not None and node.parentWidget() is not section:
            node = node.parentWidget()
        return node

    def _index_groups(self):
        """Resolve every group's widget list and every row's tier.

        Called once after all five sections are built. Each group owns the
        layout items from its own start index up to the next group's (or
        the end of that section's layout), so notes and non-schema rows are
        captured without any call site having to register them."""
        # 1. tier per row widget, most-visible-wins across its bindings,
        #    and the set of config paths each row is bound to (used by
        #    _deps_for_row to look up FIELD_DEPS and to spot a row that
        #    carries its own dependency's switch).
        for b in self._bindings:
            row = self._row_widget_for(b)
            if row is None:
                continue
            tier = _tier_of_path(b["path"])
            current = self._row_tiers.get(id(row))
            if current is None or _TIER_RANK[tier] < _TIER_RANK[current]:
                self._row_tiers[id(row)] = tier
            paths = self._row_paths.setdefault(id(row), set())
            path = tuple(b["path"])
            paths.add(path)
            # A row bound to one element of a list field (a WxH pair, a
            # zone grid) must also answer to the list's own path, which is
            # how FIELD_DEPS and GROUP_DEPS name it.
            if path and isinstance(path[-1], int):
                paths.add(path[:-1])
        # 2. slice each section's layout into its groups
        by_layout: dict[int, list[dict]] = {}
        for g in self._groups:
            by_layout.setdefault(id(g["layout"]), []).append(g)
        for groups in by_layout.values():
            groups.sort(key=lambda g: g["start"])
            layout = groups[0]["layout"]
            for i, g in enumerate(groups):
                end = groups[i + 1]["start"] if i + 1 < len(groups) else layout.count()
                for idx in range(g["start"], end):
                    item = layout.itemAt(idx)
                    w = item.widget() if item is not None else None
                    if w is not None and w not in g["chrome"]:
                        g["widgets"].append(w)
        # 3. every row inherits its group's dependencies
        for g in self._groups:
            deps = GROUP_DEPS.get(g["title"], ())
            if not deps:
                continue
            for w in g["widgets"]:
                self._row_group_deps[id(w)] = deps
        # 4. re-evaluate whenever anything a dependency reads changes
        self._connect_dependency_signals()

    def _connect_dependency_signals(self):
        """Hook every control some Dep reads, so the form reacts as the
        user edits rather than only when a config is loaded."""
        watched = set()
        for deps in list(GROUP_DEPS.values()) + list(FIELD_DEPS.values()):
            for d in deps:
                targets = d.path if d.op == "any_truthy" else (d.path,)
                watched.update(tuple(t) for t in targets)
        for b in self._bindings:
            if tuple(b["path"]) not in watched:
                continue
            ctrl = b["control"]
            for signal_name in ("toggled", "changed", "valueChanged", "textChanged"):
                signal = getattr(ctrl, signal_name, None)
                if signal is not None and hasattr(signal, "connect"):
                    signal.connect(lambda *_: self._apply_dependencies())
                    break

    def _tier_of_widget(self, w: QWidget) -> str:
        """A widget with no binding (an explanatory note, a CLI run-option
        row) is chrome: it follows its group rather than carrying a tier of
        its own, except for the three run-option rows named in
        _RUN_OPTION_TIERS."""
        explicit = self._extra_tiers.get(id(w))
        if explicit is not None:
            return explicit
        return self._row_tiers.get(id(w), "")

    def _visible_at(self, tier: str, section_open: bool) -> bool:
        if tier == TIER_ESSENTIAL:
            return True
        if tier == TIER_TUNING:
            return section_open
        if tier == TIER_EXPERT:
            return self._show_expert
        return True   # chrome - decided by its group

    def _apply_tier_visibility(self):
        """Show/hide every row and group header for the current state of
        the two disclosures. A group whose rows are all hidden hides its
        own header too, so the form never shows an empty heading."""
        for g in self._groups:
            section_open = self._tuning_open.get(id(g["section"]), True)
            any_visible = False
            chrome: list[QWidget] = []
            for w in g["widgets"]:
                tier = self._tier_of_widget(w)
                if not tier:
                    chrome.append(w)
                    continue
                dep_visible, dep_enabled, reason = self._row_dep_state(w)
                visible = dep_visible and self._visible_at(tier, section_open)
                w.setVisible(visible)
                w.setEnabled(dep_enabled)
                self._set_row_reason(w, "" if dep_enabled else reason)
                any_visible = any_visible or visible
            for w in chrome:
                w.setVisible(any_visible)
            for w in g["chrome"]:
                w.setVisible(any_visible)
        # A section with nothing at the tuning tier gets no disclosure -
        # an inert toggle that changes nothing on screen reads as broken.
        has_tuning: dict[int, bool] = {}
        for g in self._groups:
            key = id(g["section"])
            has_tuning[key] = has_tuning.get(key, False) or any(
                self._tier_of_widget(w) == TIER_TUNING for w in g["widgets"])
        for key, row in self._tuning_rows.items():
            row.setVisible(has_tuning.get(key, False))

    def _on_advanced_toggled(self, checked: bool):
        self._show_expert = bool(checked)
        self._apply_tier_visibility()

    def _on_tuning_toggled(self, section_widget, checked: bool):
        self._tuning_open[id(section_widget)] = bool(checked)
        self._apply_tier_visibility()

    # ---- Section A : Input & Output ----
    def _sec_io(self) -> QWidget:
        w, v = self._section_widget("Input & Output", "Folders, device, video output")

        self._group(v, "Folders")
        src = PathPicker(pick_dir=True)
        self._add(v, "Source folder", src,
                  ["directories", "source"], "path")
        src.edit.textChanged.connect(self._on_source_changed)
        out = PathPicker(pick_dir=True)
        self._add(v, "Output folder", out,
                  ["directories", "output"], "path")
        # Run option (not part of the YAML config) — controls the CLI flag.
        self._skip_existing = ToggleSwitch()
        skip_row = form_row(
            "Skip existing output",
            "Skip videos that already have an output folder (otherwise overwrite)",
            self._skip_existing)
        self._extra_tiers[id(skip_row)] = _RUN_OPTION_TIERS["skip_existing"]
        v.addWidget(skip_row)

        self._group(v, "Parallelism")
        # Also run options (not part of the YAML config) — main.py's
        # --num-workers/--gpu-ids. Distributes a directory of videos across
        # worker processes instead of one at a time; see main.py's module
        # docstring for why this uses idle GPU capacity well even on a
        # single GPU (FGBG only triggers a DL call on a fraction of frames).
        self._num_workers = Stepper(1, 1, 64, 1, unit="workers")
        workers_row = form_row(
            "Parallel workers",
            "Number of videos to process concurrently (1 = sequential, the current default)",
            self._num_workers)
        self._extra_tiers[id(workers_row)] = _RUN_OPTION_TIERS["num_workers"]
        v.addWidget(workers_row)
        self._gpu_ids = QLineEdit()
        self._gpu_ids.setFixedHeight(32)
        self._gpu_ids.setPlaceholderText("leave blank for the default device; e.g. 0,1,2,3")
        register_style(self._gpu_ids, _style_field)
        gpu_row = form_row(
            "GPU IDs",
            "Round-robin workers across these GPUs, e.g. 4 workers across \"0,1\" puts 2 "
            "workers per GPU. Leave blank to use Compute device above for every worker.",
            self._gpu_ids)
        self._extra_tiers[id(gpu_row)] = _RUN_OPTION_TIERS["gpu_ids"]
        v.addWidget(gpu_row)

        self._group(v, "Source")
        self._add(v, "Compressed video", ToggleSwitch(),
                  ["source", "compressed_video"], "bool")
        self._add(v, "Skip frames", ToggleSwitch(),
                  ["source", "skip_frames"], "bool")
        self._add(v, "Start frame",
                  Stepper(0, 0, 10_000_000, 1, unit="frames"),
                  ["source", "start_frame"], "num")
        self._add(v, "Compute device",
                  Segmented(["auto", "cpu", "cuda:0", "mps"]),
                  ["source", "device"], "seg")
        self._add(v, "Compression info CSV",
                  PathPicker(pick_dir=False, file_filter="CSV (*.csv)"),
                  ["source", "compression_info"], "path")

        self._group(v, "Output video")
        res = QWidget(); rh = QHBoxLayout(res); rh.setContentsMargins(0, 0, 0, 0); rh.setSpacing(8)
        sw = Stepper(1920, 16, 16000, 2, unit="px")
        sh = Stepper(1080, 16, 16000, 2, unit="px")
        rh.addWidget(sw); rh.addWidget(_label("×", size=13, tone="text_dim")); rh.addWidget(sh)
        self._bind(sw, ["output", "resolution", 0], "num_index")
        self._bind(sh, ["output", "resolution", 1], "num_index")
        v.addWidget(form_row("Resolution", help_for(["output", "resolution"]), res))
        self._add(v, "Codec",
                  Segmented(["mp4v", "avc1", "XVID", "MJPG"]), ["output", "codec"], "seg")
        self._add(v, "Save output video", ToggleSwitch(True),
                  ["output", "save"], "bool")
        self._add(v, "Show preview", ToggleSwitch(),
                  ["output", "show"], "bool")
        self._add(v, "Save insect snapshots", ToggleSwitch(True),
                  ["output", "save_insect_snapshots"], "bool")
        self._add(v, "Log level",
                  Segmented(["DEBUG", "INFO", "WARNING", "ERROR"], "INFO"), ["output", "log_level"], "seg")
        self._add(v, "Compressed time as filename",
                  ToggleSwitch(), ["output", "compressed_time_as_filename"], "bool")
        v.addStretch()
        return w

    # ---- Section B : Insect Tracking ----
    def _sec_insect(self) -> QWidget:
        w, v = self._section_widget("Insect Tracking", "Detection, motion model, zones")

        self._group(v, "Target classes")
        tags_row = QWidget(); tr = QHBoxLayout(tags_row); tr.setContentsMargins(0, 0, 0, 0); tr.setSpacing(8)
        self._tags_label = StatusPill("bee · class 0", tone="yellow")
        edit_tags = PolyButton("Edit", variant="ghost", small=True)
        edit_tags.clicked.connect(self._edit_tags)
        tr.addWidget(self._tags_label); tr.addWidget(edit_tags)
        # labels/classes are edited by a dedicated tags dialog, so this row
        # carries no binding for _index_groups() to read a tier from - tag it
        # explicitly or the whole "Target classes" group reads as chrome and
        # disappears along with its header.
        tags_form_row = form_row("Tracked labels", help_for(["insect_tracking", "labels"]), tags_row)
        self._extra_tiers[id(tags_form_row)] = TIER_ESSENTIAL
        v.addWidget(tags_form_row)

        self._group(v, "Algorithms")
        self._add(v, "Motion prediction",
                  Segmented(["ConstantVelocity", "Kalman", "EKF", "Switching"]),
                  ["insect_tracking", "prediction_method"], "seg_map_list",
                  {"map": {"ConstantVelocity": "ConstantVelocity",
                           "Kalman": "KalmanFilter", "EKF": "ExtendedKalmanFilter", "Switching": "Switching"}})
        self._add(v, "Track assignment", Segmented(["Hungarian", "ABP"]),
                  ["insect_tracking", "assignment_method"], "seg_map_list",
                  {"map": {"Hungarian": "HungarianMethod", "ABP": "ABP"}})

        self._group(v, "Detection & tracking")
        self._add(v, "Detection interval",
                  Stepper(300, 1, 100000, 10, unit="frames"),
                  ["insect_tracking", "detection_interval"], "num")
        self._add(v, "Reference width",
                  Stepper(1920, 16, 20000, 16, unit="px"),
                  ["insect_tracking", "reference_width"], "num", optional=True)
        self._add(v, "Reference frame rate",
                  Stepper(30.0, 0.1, 1000.0, 1.0, is_float=True, decimals=2, unit="fps"),
                  ["insect_tracking", "reference_fps"], "num", optional=True)
        self._add(v, "Follow through missed detections",
                  ToggleSwitch(), ["insect_tracking", "patch_flow"], "bool")
        self._add(v, "Detector rate for unverified tracks",
                  Stepper(1, 1, 1000, 1, unit="frames"), ["insect_tracking", "dl_unverified_interval"], "num")
        self._add(v, "Slow-frame warning",
                  Stepper(20.0, 0.0, 100000.0, 5.0, is_float=True, decimals=1, unit="s"),
                  ["insect_tracking", "slow_frame_warn_seconds"], "num")
        self._add(v, "Use weak detections to fill gaps",
                  ToggleSwitch(), ["insect_tracking", "lowconf_fill"], "bool")
        self._add(v, "Weak-detection distance",
                  Stepper(0.6, 0.1, 3.0, 0.1, is_float=True, decimals=2),
                  ["insect_tracking", "lowconf_fill_gate_scale"], "num")
        self._add(v, "Weak-detection limit",
                  Stepper(15, 1, 1000, 1, unit="frames"), ["insect_tracking", "lowconf_fill_max_frames"], "num")
        self._add(v, "Trim empty rows at a track's end",
                  ToggleSwitch(), ["insect_tracking", "trim_trailing_missing"], "bool")
        self._add(v, "Follow limit",
                  Stepper(5, 1, 100, 1, unit="frames"), ["insect_tracking", "patch_flow_max_frames"], "num")
        self._add(v, "Record track appearance",
                  ToggleSwitch(), ["insect_tracking", "track_appearance"], "bool")
        self._add(v, "Min track length",
                  Stepper(10, 1, 9999, 1, unit="frames"),
                  ["insect_tracking", "min_track_length"], "num")
        self._add(v, "Rejoin window",
                  Stepper(0, 0, 100000, 5, unit="frames"), ["insect_tracking", "online_relink_frames"], "num")
        self._add(v, "Max occlusions",
                  Stepper(60, 0, 9999, 1, unit="frames"),
                  ["insect_tracking", "max_occlusions"], "num")
        self._add(v, "Max occlusions on flower",
                  Stepper(150, 0, 9999, 1, unit="frames"),
                  ["insect_tracking", "max_occlusions_on_flower"], "num")
        self._add(v, "New-track distance",
                  Stepper(5, 0, 5000, 1, unit="px"),
                  ["insect_tracking", "new_track_distance_thresh"], "num")
        blob = QWidget(); bh = QHBoxLayout(blob); bh.setContentsMargins(0, 0, 0, 0); bh.setSpacing(8)
        bmin = Stepper(5, 0, 100000, 1, unit="px")
        bmax = Stepper(8000, 0, 1000000, 100, unit="px")
        bh.addWidget(bmin); bh.addWidget(_label("→", size=12, tone="text_dim")); bh.addWidget(bmax)
        self._bind(bmin, ["insect_tracking", "min_blob_area"], "num")
        self._bind(bmax, ["insect_tracking", "max_blob_area"], "num")
        v.addWidget(form_row("Blob area range", help_for(["insect_tracking", "blob_area_range"]), blob))
        self._add(v, "Jump distance (AI detector)",
                  Stepper(50, 0, 5000, 1, unit="px"),
                  ["insect_tracking", "jump_distance", 0], "num_index")
        self._add(v, "Jump distance (motion detection)",
                  Stepper(50, 0, 5000, 1, unit="px"),
                  ["insect_tracking", "jump_distance", 1], "num_index")
        self._add(v, "Boundary extension",
                  Stepper(2.5, 1.0, 20.0, 0.1, is_float=True, decimals=2),
                  ["insect_tracking", "insect_boundary_extension"], "num")
        self._add(v, "Compare real boxes",
                  ToggleSwitch(), ["insect_tracking", "overlap_use_boxes"], "bool")
        self._add(v, "IoU threshold",
                  Stepper(0.0, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  ["insect_tracking", "iou_threshold"], "num")
        self._add(v, "Record YOLO bbox",
                  ToggleSwitch(), ["insect_tracking", "record_yolo_bbox"], "bool")

        self._group(v, "Which tracks get saved")
        self._add(v, "Verified confidence ratio",
                  Slider(0.25, 0.0, 1.0, is_float=True, decimals=2,
                         display_fn=lambda v: f"{int(round(v * 100))}%"),
                  ["insect_tracking", "verified_confidence_ratio_threshold"], "num")
        self._add(v, "Stationary verified limit",
                  Stepper(6.0, 0.0, 5000.0, 0.5, is_float=True, decimals=1, unit="px"),
                  ["insect_tracking", "stationary_verified_max_displacement"], "num")
        self._add(v, "Static track limit",
                  Stepper(0.0, 0.0, 5000.0, 0.5, is_float=True, decimals=1, unit="px"),
                  ["insect_tracking", "stationary_verified_min_spread"], "num")
        self._add(v, "Static track window",
                  Stepper(0, 0, 100000, 10, is_float=False),
                  ["insect_tracking", "stationary_verified_spread_window"], "num")
        self._add(v, "Enable TRAIT scoring",
                  ToggleSwitch(), ["insect_tracking", "trait", "enabled"], "bool")
        self._add(v, "TRAIT threshold",
                  Stepper(0.53, 0.0, 1.0, 0.01, is_float=True, decimals=2),
                  ["insect_tracking", "trait", "threshold"], "num")
        trait_model_edit = QLineEdit()
        trait_model_edit.setFixedHeight(32)
        trait_model_edit.setPlaceholderText("leave blank to use the bundled model")
        register_style(trait_model_edit, _style_field)
        self._add(v, "TRAIT model path",
                  trait_model_edit, ["insect_tracking", "trait", "model_path"], "path",
                  optional=True)

        verifier_edit = QLineEdit()
        verifier_edit.setFixedHeight(32)
        verifier_edit.setPlaceholderText("leave blank to skip")
        register_style(verifier_edit, _style_field)
        self._add(v, "Track verifier model",
                  verifier_edit, ["insect_tracking", "verifier_model"], "path", optional=True)

        self._group(v, "Following an insect through a gap")
        self._add(v, "Missing rescue scale",
                  Stepper(1.5, 0.1, 20.0, 0.1, is_float=True, decimals=2),
                  ["insect_tracking", "missing_jump_scale"], "num")
        self._add(v, "Speed multiplier",
                  Stepper(2.0, 0.0, 10.0, 0.1, is_float=True, decimals=2),
                  ["insect_tracking", "gate_speed_multiplier"], "num")
        self._add(v, "Missing-frame growth",
                  Stepper(5.0, 0.0, 100.0, 1.0, is_float=True, decimals=1, unit="px"),
                  ["insect_tracking", "gate_missing_growth_px"], "num")
        self._add(v, "Growth cap",
                  Stepper(10, 0, 1000, 1, unit="frames"),
                  ["insect_tracking", "gate_missing_growth_cap_frames"], "num")
        self._add(v, "Gate ceiling",
                  Stepper(3.0, 1.0, 20.0, 0.5, is_float=True, decimals=2),
                  ["insect_tracking", "gate_max_multiplier"], "num")
        self._add(v, "DL rescue requires species match",
                  ToggleSwitch(True), ["insect_tracking", "dl_rescue_require_species_match"], "bool", optional=True)
        missing_scale_edit = QLineEdit()
        missing_scale_edit.setFixedHeight(32)
        missing_scale_edit.setPlaceholderText("leave blank to use Missing rescue scale for every class")
        register_style(missing_scale_edit, _style_field)
        self._add(v, "Missing rescue scale by class",
                  missing_scale_edit, ["insect_tracking", "missing_jump_scale_by_class"],
                  "num_csv_list", optional=True)

        self._group(v, "Starting a new track")
        self._add(v, "DL hits required",
                  Stepper(1, 1, 20, 1, unit="hits"),
                  ["insect_tracking", "new_track_min_hits_dl"], "num")
        self._add(v, "FGBG hits required",
                  Stepper(2, 1, 20, 1, unit="hits"),
                  ["insect_tracking", "new_track_min_hits_fgbg"], "num")
        self._add(v, "Activity hit growth",
                  Stepper(3.0, 0.0, 20.0, 0.5, is_float=True, decimals=2),
                  ["insect_tracking", "new_track_activity_hit_growth"], "num")
        self._add(v, "Direction-reversal limit",
                  Stepper(0.0, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  ["insect_tracking", "new_track_reversal_max"], "num")
        self._add(v, "Busy scene delays AI detections",
                  ToggleSwitch(), ["insect_tracking", "new_track_activity_applies_to_dl"], "bool")
        self._add(v, "Duplicate-track radius",
                  Stepper(0.0, 0.0, 5.0, 0.25, is_float=True, decimals=2),
                  ["insect_tracking", "new_track_suppress_scale"], "num")
        self._add(v, "Pending expiry",
                  Stepper(5, 1, 1000, 1, unit="frames"),
                  ["insect_tracking", "new_track_pending_expiry_frames"], "num")
        self._add(v, "Pending match distance",
                  Stepper(5, 0, 5000, 1, unit="px"),
                  ["insect_tracking", "new_track_pending_match_distance"], "num",
                  optional=True)
        self._add(v, "Pending speed multiplier",
                  Stepper(2.0, 0.0, 20.0, 0.1, is_float=True, decimals=2),
                  ["insect_tracking", "new_track_pending_speed_multiplier"], "num")
        self._add(v, "Pending max age",
                  Stepper(60, 1, 100000, 1, unit="frames"),
                  ["insect_tracking", "new_track_pending_max_age_frames"], "num",
                  optional=True)
        self._add(v, "Allow FGBG new tracks",
                  ToggleSwitch(True), ["insect_tracking", "allow_fgbg_new_tracks"], "bool", optional=True)

        self._group(v, "Kalman filter")
        self._add(v, "Initial covariance",
                  Stepper(1000.0, 1.0, 100000.0, 100.0, is_float=True, decimals=1),
                  ["insect_tracking", "kalman_initial_covariance"], "num", optional=True)
        self._add(v, "Process noise",
                  Stepper(0.1, 0.0, 100.0, 0.01, is_float=True, decimals=3),
                  ["insect_tracking", "kalman_process_noise"], "num", optional=True)
        self._add(v, "Observation noise",
                  Stepper(30.0, 0.0, 1000.0, 1.0, is_float=True, decimals=2),
                  ["insect_tracking", "kalman_observation_noise"], "num", optional=True)

        self._group(v, "Edge / compressed video")
        self._add(v, "Edge pixels",
                  Stepper(40, 0, 5000, 1, unit="px"),
                  ["insect_tracking", "edge_analysis", "edge_pixels"], "num")
        self._add(v, "Max edge occlusions",
                  Stepper(32, 0, 9999, 1, unit="frames"),
                  ["insect_tracking", "edge_analysis", "max_edge_occlusions"], "num")
        self._add(v, "Continuous edge analysis",
                  ToggleSwitch(), ["insect_tracking", "edge_analysis", "continious_analysis"], "bool")
        self._add(v, "Edge compressed time jump",
                  Stepper(100, 0, 1000000, 10, unit="frames"),
                  ["insect_tracking", "edge_analysis", "compressed_video_time_jump"], "num")

        self._group(v, "Spatial filtering - include zone")
        self._add(v, "Restrict tracking to a region", ToggleSwitch(),
                  ["insect_tracking", "spatial_filtering", "use_include_zone"], "bool")
        inc_zone = self._zone_grid(["insect_tracking", "spatial_filtering", "include_zone_coord"])
        v.addWidget(form_row("Include zone",
                             help_for(["insect_tracking", "spatial_filtering",
                                       "include_zone_coord"]), inc_zone))
        self._zone_label = _label("—", size=11, tone="text_dim")
        zrow = QWidget(); zl = QHBoxLayout(zrow); zl.setContentsMargins(0, 0, 0, 0)
        zl.addStretch(); zl.addWidget(self._zone_label)
        v.addWidget(zrow)

        self._group(v, "Spatial filtering - exclude zone")
        self._add(v, "Exclude a region",
                  ToggleSwitch(), ["insect_tracking", "spatial_filtering", "use_exclude_zone"], "bool")
        exc_zone = self._zone_grid(["insect_tracking", "spatial_filtering", "exclude_zone_coord"])
        v.addWidget(form_row("Exclude zone",
                             help_for(["insect_tracking", "spatial_filtering",
                                       "exclude_zone_coord"]), exc_zone))
        v.addStretch()
        return w

    def _zone_grid(self, path: list) -> QWidget:
        """A 2x2 grid of labelled Steppers for a 4-coordinate zone box.

        A single QHBoxLayout of 4 unit-suffixed Steppers ran ~985px wide -
        wider than the Setup content viewport (936px at the window's
        minimum size), forcing a horizontal scrollbar across the whole
        Insect Tracking section and clipping every control to its right.
        A 2x2 grid keeps each row to 2 Steppers (~460px)."""
        grid = QWidget()
        g = QGridLayout(grid)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(6)
        cells = (("x1", 0, 0), ("y1", 0, 2), ("x2", 1, 0), ("y2", 1, 2))
        for i, (lbl, row, col) in enumerate(cells):
            st = Stepper(0, 0, 100000, 1, unit="px")
            self._bind(st, path + [i], "num_index")
            g.addWidget(_label(lbl, size=10, tone="text_dim"), row, col)
            g.addWidget(st, row, col + 1)
        return grid

    # ---- Section C : Detection Models ----
    def _sec_models(self) -> QWidget:
        w, v = self._section_widget("Detection Models", "AI detector + motion detection")
        dlp = ["insect_tracking", "detector_properties", "dl_detection"]

        self._group(v, "Detection methods")
        self._add(v, "AI detector", self._detector_toggle("dl_detection"),
                  ["insect_tracking", "detectors"], "detector_toggle",
                  {"value": "dl_detection"},
                  desc="Finds the species you trained a model on. Accurate but the "
                       "slowest part of a run, so it sweeps only every few hundred "
                       "frames rather than continuously.")
        self._add(v, "Motion detection", self._detector_toggle("fgbg_detection"),
                  ["insect_tracking", "detectors"], "detector_toggle",
                  {"value": "fgbg_detection"},
                  desc="Finds anything that moves, including insects your model was "
                       "never trained on. Cheap enough to run on every frame, but on "
                       "its own it cannot tell an insect from a blowing leaf - switch "
                       "it off for very windy footage.")

        self._group(v, "Primary detector")
        self._add(v, "Model file",
                  PathPicker(pick_dir=False, file_filter="Model (*.pt *.onnx *.engine *.pth)"),
                  dlp + ["model"], "path")
        self._add(v, "Architecture",
                  Segmented(["auto", "yolo", "rfdetr"]),
                  dlp + ["architecture"], "seg")
        self._add(v, "Detection confidence",
                  Stepper(0.2, 0.0, 1.0, 0.05, is_float=True, decimals=3),
                  dlp + ["detection_confidence"], "num_list")
        self._add(v, "Confidence floor",
                  Stepper(0.001, 0.0, 1.0, 0.001, is_float=True, decimals=3),
                  dlp + ["detection_confidence_floor"], "num_list")
        dl_img = QWidget(); dih = QHBoxLayout(dl_img)
        dih.setContentsMargins(0, 0, 0, 0); dih.setSpacing(8)
        diw = Stepper(1024, 64, 8192, 32, unit="px")
        dih_ = Stepper(1024, 64, 8192, 32, unit="px")
        dih.addWidget(diw); dih.addWidget(_label("×", size=13, tone="text_dim"))
        dih.addWidget(dih_)
        self._bind(diw, dlp + ["image_size", 0], "num_index")
        self._bind(dih_, dlp + ["image_size", 1], "num_index")
        v.addWidget(form_row("Image size", help_for(dlp + ["image_size"]), dl_img))
        self._add(v, "Use FP16",
                  ToggleSwitch(), dlp + ["use_fp16"], "bool")
        self._add(v, "Motion-aware input",
                  ToggleSwitch(), dlp + ["motion_input"], "bool")
        self._add(v, "Native-resolution crops",
                  ToggleSwitch(), dlp + ["native_crops"], "bool")
        self._add(v, "Crop size",
                  Stepper(640, 64, 8192, 32, unit="px"), dlp + ["native_crop_size"], "num")
        self._add(v, "Max crops per frame",
                  Stepper(6, 1, 100, 1), dlp + ["native_crop_max"], "num")
        self._add(v, "Optimize for inference",
                  ToggleSwitch(), dlp + ["optimize_for_inference"], "bool")
        rfdetr_variant_edit = QLineEdit()
        rfdetr_variant_edit.setFixedHeight(32)
        rfdetr_variant_edit.setPlaceholderText("leave blank unless loading fails")
        register_style(rfdetr_variant_edit, _style_field)
        self._add(v, "RF-DETR variant",
                  rfdetr_variant_edit, dlp + ["rfdetr_variant"], "path", optional=True)
        self._add(v, "NMS IoU threshold",
                  Stepper(0.0, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  dlp + ["iou_threshold"], "num")
        self._add(v, "Class ID offset",
                  Stepper(0, 0, 100, 1), dlp + ["class_id_offset"], "num", optional=True)

        self._group(v, "Secondary verification")
        svp = ["insect_tracking", "detector_properties", "secondary_verification"]
        self._add(v, "Enable second-opinion checking", self._detector_toggle("secondary_verification"),
                  ["insect_tracking", "detectors"], "detector_toggle",
                  {"value": "secondary_verification"},
                  desc="Re-check every new detection with the second model below before "
                       "accepting it. Costs a second model load and slows processing.")
        self._add(v, "Model file",
                  PathPicker(pick_dir=False, file_filter="Model (*.pt *.onnx *.engine *.pth)"),
                  svp + ["model"], "path")
        self._add(v, "Architecture",
                  Segmented(["auto", "yolo", "rfdetr"]),
                  svp + ["architecture"], "seg")
        self._add(v, "Detection confidence",
                  Stepper(0.5, 0.0, 1.0, 0.05, is_float=True, decimals=3),
                  svp + ["detection_confidence"], "num_list")
        sec_rfdetr_variant_edit = QLineEdit()
        sec_rfdetr_variant_edit.setFixedHeight(32)
        sec_rfdetr_variant_edit.setPlaceholderText("leave blank unless loading fails")
        register_style(sec_rfdetr_variant_edit, _style_field)
        self._add(v, "RF-DETR variant",
                  sec_rfdetr_variant_edit, svp + ["rfdetr_variant"], "path", optional=True)
        self._add(v, "Black pixel threshold",
                  Stepper(0.5, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  svp + ["black_pixel_threshold"], "num")
        sec_img = QWidget(); sih = QHBoxLayout(sec_img); sih.setContentsMargins(0, 0, 0, 0); sih.setSpacing(8)
        siw = Stepper(640, 64, 8192, 32, unit="px")
        sih_ = Stepper(640, 64, 8192, 32, unit="px")
        sih.addWidget(siw); sih.addWidget(_label("×", size=13, tone="text_dim")); sih.addWidget(sih_)
        self._bind(siw, svp + ["image_size", 0], "num_index")
        self._bind(sih_, svp + ["image_size", 1], "num_index")
        v.addWidget(form_row("Image size", help_for(svp + ["image_size"]), sec_img))
        self._add(v, "Class ID offset",
                  Stepper(0, 0, 100, 1), svp + ["class_id_offset"], "num", optional=True)

        self._group(v, "Motion detection")
        fgp = ["insect_tracking", "detector_properties", "fgbg_detection"]
        self._add(v, "Method",
                  Segmented(["MOG2", "FrameDifference"]), fgp + ["model"], "seg_list")
        self._add(v, "Movement threshold",
                  Stepper(80, 0, 255, 1), fgp + ["movement_threshold"], "num")
        self._add(v, "Steady a shaking camera",
                  ToggleSwitch(), fgp + ["stabilise"], "bool")
        self._add(v, "Even out brightness steps",
                  ToggleSwitch(), fgp + ["normalise_illumination"], "bool")
        self._add(v, "MOG2 history",
                  Stepper(100, 1, 5000, 10, unit="frames"), fgp + ["mog2_history"], "num")
        self._add(v, "MOG2 variance threshold",
                  Stepper(100, 1, 1000, 5), fgp + ["mog2_var_threshold"], "num")
        self._add(v, "Dilate kernel size",
                  Stepper(4, 0, 64, 1, unit="px"), fgp + ["dilate_kernel_size"], "num")
        self._add(v, "Warmup frames",
                  Stepper(5, 0, 1000, 1, unit="frames"), fgp + ["warmup_frames"], "num")
        self._add(v, "Downscale factor",
                  AutoOrStepper(Stepper(1, 1, 8, 1)), fgp + ["downscale_factor"], "num")
        self._add(v, "Downscale ceiling (Auto)",
                  Stepper(3, 1, 8, 1), fgp + ["downscale_max"], "num")
        self._add(v, "Minimum processing height (Auto)",
                  Stepper(360, 1, 10000, 10, unit="px"), fgp + ["downscale_min_height"], "num")
        self._add(v, "Detection floor tolerance (Auto)",
                  Stepper(1.0, 1.0, 10.0, 0.1, is_float=True, decimals=2),
                  fgp + ["downscale_area_tolerance"], "num")
        self._add(v, "Double-check at full resolution",
                  ToggleSwitch(), fgp + ["refine_candidates_full_res"], "bool")
        self._add(v, "Double-check margin",
                  Stepper(16, 0, 500, 1, unit="px"), fgp + ["refine_roi_padding"], "num")
        self._add(v, "Detect shadows",
                  ToggleSwitch(), fgp + ["detect_shadows"], "bool")
        self._add(v, "Show FGBG debug window",
                  ToggleSwitch(), fgp + ["show"], "bool")
        self._add(v, "Clean detections",
                  ToggleSwitch(), fgp + ["clean_detections"], "bool")
        self._add(v, "Clean distance threshold",
                  Stepper(3.0, 0.0, 1000.0, 0.5, is_float=True, decimals=1, unit="px"),
                  fgp + ["clean_distance_thresh"], "num")
        self._add(v, "Clean area ratio threshold",
                  Stepper(0.25, 0.0, 5.0, 0.05, is_float=True, decimals=2),
                  fgp + ["clean_area_ratio_thresh"], "num")
        self._add(v, "Max FGBG candidates",
                  Stepper(500, 1, 100000, 10), fgp + ["max_fgbg_candidates"], "num")

        self._group(v, "Windy footage - automatic handling")
        self._add(v, "Baseline adaptation rate",
                  Stepper(0.05, 0.001, 1.0, 0.01, is_float=True, decimals=3),
                  fgp + ["activity_ema_alpha"], "num")
        self._add(v, "Activity gain",
                  Stepper(40.0, 0.0, 1000.0, 1.0, is_float=True, decimals=1),
                  fgp + ["activity_gain"], "num")
        self._add(v, "Activity scale ceiling",
                  Stepper(4.0, 1.0, 20.0, 0.5, is_float=True, decimals=2),
                  fgp + ["activity_scale_cap"], "num")
        self._add(v, "Thinning growth",
                  Stepper(1.5, 1.01, 5.0, 0.1, is_float=True, decimals=2),
                  fgp + ["candidate_thin_growth"], "num")
        self._add(v, "Thinning max steps",
                  Stepper(5, 1, 50, 1),
                  fgp + ["candidate_thin_max_steps"], "num")

        self._group(v, "Windy footage - strict mode")
        self._add(v, "Enable wind mode",
                  ToggleSwitch(), fgp + ["wind_yolo_only"], "bool")
        self._add(v, "Wind sensitivity (scene-wide)",
                  Slider(0.2, 0.05, 0.95, is_float=True, decimals=2, invert=True,
                         display_fn=lambda v: f"{100 - int(round(v * 100))}%"),
                  fgp + ["wind_min_cell_fraction"], "num")
        self._add(v, "Wind sensitivity (local clump)",
                  Slider(6, 2, 30, is_float=False, invert=True,
                         display_fn=lambda v: f"{100 - int(round((v - 2) / 28 * 100))}%"),
                  fgp + ["wind_cluster_blob_threshold"], "num")
        self._add(v, "FGBG rescue leniency",
                  Slider(0.5, 0.1, 1.0, is_float=True, decimals=2,
                         display_fn=lambda v: f"{int(round(v * 100))}%"),
                  fgp + ["wind_fallback_gate_scale"], "num")
        self._add(v, "Wind baseline window",
                  Stepper(300, 0, 100000, 50, unit="frames"), fgp + ["wind_baseline_frames"], "num")
        self._add(v, "Wind size check",
                  ToggleSwitch(), fgp + ["wind_size_check"], "bool")
        self._add(v, "Wind: calm areas keep tracking",
                  ToggleSwitch(), fgp + ["wind_local"], "bool")
        self._add(v, "Wind: blobs that make an area windy",
                  Stepper(3, 1, 100, 1, unit="blobs"), fgp + ["wind_local_cell_blobs"], "num")
        self._add(v, "Measure activity per area",
                  ToggleSwitch(), fgp + ["local_activity"], "bool")
        self._add(v, "Wind hold",
                  Stepper(10, 0, 1000, 1, unit="frames"), fgp + ["wind_hold_frames"], "num")
        self._add(v, "Excess blob margin",
                  Stepper(5, 0, 500, 1), fgp + ["wind_excess_blob_margin"], "num")
        self._add(v, "Dispersion grid size",
                  Stepper(8, 2, 32, 1), fgp + ["wind_dispersion_grid"], "num")

        v.addStretch()
        return w

    # ---- Section D : Flower Tracking ----
    def _sec_flower(self) -> QWidget:
        w, v = self._section_widget("Flower Tracking", "Pollination targets & shading")
        fdp = ["flower_tracking", "detector_properties"]

        self._group(v, "Tracking")
        self._add(v, "Track flowers",
                  ToggleSwitch(), ["flower_tracking", "track"], "bool")
        flower_tags_row = QWidget(); ftr = QHBoxLayout(flower_tags_row); ftr.setContentsMargins(0, 0, 0, 0); ftr.setSpacing(8)
        self._flower_tags_label = StatusPill("flower · class 0", tone="yellow")
        edit_flower_tags = PolyButton("Edit", variant="ghost", small=True)
        edit_flower_tags.clicked.connect(self._edit_flower_tags)
        ftr.addWidget(self._flower_tags_label); ftr.addWidget(edit_flower_tags)
        flower_tags_form_row = form_row(
            "Flower species", help_for(["flower_tracking", "labels"]), flower_tags_row)
        self._extra_tiers[id(flower_tags_form_row)] = TIER_ESSENTIAL
        v.addWidget(flower_tags_form_row)
        self._add(v, "Position source",
                  Segmented(["detection", "annotation"]), ["flower_tracking", "position_source"], "seg")
        self._add(v, "Annotation directory",
                  PathPicker(pick_dir=True), ["flower_tracking", "annotation_directory"], "path")
        self._add(v, "Model file",
                  PathPicker(pick_dir=False, file_filter="Model (*.pt *.onnx *.engine *.pth)"),
                  fdp + ["model"], "path")
        self._add(v, "Architecture",
                  Segmented(["auto", "yolo", "rfdetr"]),
                  fdp + ["architecture"], "seg")
        flower_rfdetr_variant_edit = QLineEdit()
        flower_rfdetr_variant_edit.setFixedHeight(32)
        flower_rfdetr_variant_edit.setPlaceholderText("leave blank unless loading fails")
        register_style(flower_rfdetr_variant_edit, _style_field)
        self._add(v, "RF-DETR variant",
                  flower_rfdetr_variant_edit, fdp + ["rfdetr_variant"], "path", optional=True)
        self._add(v, "Class ID offset",
                  Stepper(0, 0, 100, 1), fdp + ["class_id_offset"], "num", optional=True)
        self._add(v, "Detection confidence",
                  Stepper(0.1, 0.0, 1.0, 0.05, is_float=True, decimals=3),
                  fdp + ["detection_confidence"], "num")
        self._add(v, "Detection interval",
                  Stepper(4000, 1, 1000000, 100, unit="frames"),
                  ["flower_tracking", "detection_interval"], "num")
        flower_img = QWidget(); fih = QHBoxLayout(flower_img); fih.setContentsMargins(0, 0, 0, 0); fih.setSpacing(8)
        fiw = Stepper(1024, 64, 8192, 32, unit="px")
        fih_ = Stepper(1024, 64, 8192, 32, unit="px")
        fih.addWidget(fiw); fih.addWidget(_label("×", size=13, tone="text_dim")); fih.addWidget(fih_)
        self._bind(fiw, fdp + ["image_size", 0], "num_index")
        self._bind(fih_, fdp + ["image_size", 1], "num_index")
        v.addWidget(form_row("Image size", help_for(fdp + ["image_size"]), flower_img))
        self._add(v, "Use FP16",
                  ToggleSwitch(), fdp + ["use_fp16"], "bool")
        self._add(v, "NMS IoU threshold",
                  Stepper(0.95, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  fdp + ["iou_threshold"], "num")
        self._add(v, "Optimize for inference",
                  ToggleSwitch(), fdp + ["optimize_for_inference"], "bool")
        self._add(v, "Prediction method",
                  Segmented(["ConstantVelocity"]), ["flower_tracking", "prediction_method"], "seg")

        self._group(v, "Position smoothing")
        self._add(v, "Smoothing half-life",
                  Stepper(60.0, 0.0, 3600.0, 5.0, is_float=True, decimals=1, unit="s"),
                  ["flower_tracking", "flower_smoothing_half_life_seconds"], "num")
        self._add(v, "Match distance floor",
                  Stepper(40.0, 0.0, 5000.0, 5.0, is_float=True, decimals=1, unit="px"),
                  ["flower_tracking", "match_distance"], "num")
        self._add(v, "Match radius scale",
                  Stepper(2.0, 0.0, 20.0, 0.1, is_float=True, decimals=2),
                  ["flower_tracking", "match_radius_scale"], "num")

        self._group(v, "Visit detection")
        self._add(v, "Visit open dwell",
                  Stepper(0.3, 0.0, 60.0, 0.1, is_float=True, decimals=2, unit="s"),
                  ["flower_tracking", "visit_dwell_open_seconds"], "num")
        self._add(v, "Visit close dwell",
                  Stepper(0.5, 0.0, 60.0, 0.1, is_float=True, decimals=2, unit="s"),
                  ["flower_tracking", "visit_dwell_close_seconds"], "num")

        self._group(v, "Shading")
        self._add(v, "Output shape",
                  Segmented(["Circle", "Box"]), ["flower_tracking", "output_shape"], "seg")
        self._add(v, "Border extension",
                  Stepper(2.5, 0.1, 20.0, 0.1, is_float=True, decimals=2),
                  ["flower_tracking", "border_extension"], "num")
        self._add(v, "Mark insects on flower",
                  ToggleSwitch(True), ["flower_tracking", "mark_insects_on_flower"], "bool")
        self._add(v, "Show border extension",
                  ToggleSwitch(True), ["flower_tracking", "show_border_extension"], "bool")
        v.addStretch()
        return w

    # ---- Section E : Stitching ----
    def _sec_stitching(self) -> QWidget:
        w, v = self._section_widget("Stitching", "Offline tracklet reconstruction")
        note = _label(
            "Polytrack's online tracker fragments one insect's trajectory into several "
            "short tracklets whenever an occlusion or a run of missed detections outlasts "
            "Max occlusions (Insect Tracking). This block is read only by "
            "tools/stitch_tracks.py, run as a separate offline post-process after "
            "tracking - not by the online tracker itself.",
            size=10, tone="text_dim")
        note.setWordWrap(True)
        v.addWidget(note)

        self._group(v, "General")
        self._add(v, "Stitching enabled",
                  ToggleSwitch(), ["stitching", "enabled"], "bool")
        self._add(v, "Max gap frames",
                  Stepper(60, 1, 100000, 1, unit="frames"), ["stitching", "max_gap_frames"], "num")
        self._add(v, "Jump distance",
                  Stepper(35.0, 0.0, 5000.0, 1.0, is_float=True, decimals=1, unit="px"),
                  ["stitching", "jump_distance"], "num")
        self._add(v, "Species strict",
                  ToggleSwitch(True), ["stitching", "species_strict"], "bool")

        self._group(v, "Adaptive gate")
        self._add(v, "Speed multiplier",
                  Stepper(2.0, 0.0, 20.0, 0.1, is_float=True, decimals=2),
                  ["stitching", "gate_speed_multiplier"], "num")
        self._add(v, "Missing-frame growth",
                  Stepper(5.0, 0.0, 200.0, 1.0, is_float=True, decimals=1, unit="px"),
                  ["stitching", "gate_missing_growth_px"], "num")
        self._add(v, "Growth cap",
                  Stepper(10, 0, 1000, 1, unit="frames"),
                  ["stitching", "gate_missing_growth_cap_frames"], "num")
        self._add(v, "Gate ceiling",
                  Stepper(3.0, 1.0, 20.0, 0.5, is_float=True, decimals=2),
                  ["stitching", "gate_max_multiplier"], "num")

        self._group(v, "Plausibility ranking")
        self._add(v, "Heading hard cutoff",
                  Stepper(150.0, 0.0, 180.0, 5.0, is_float=True, decimals=1, unit="deg"),
                  ["stitching", "heading_max_deg"], "num")
        self._add(v, "Heading cost weight",
                  Stepper(2.0, 0.0, 50.0, 0.5, is_float=True, decimals=2),
                  ["stitching", "w_heading"], "num")
        self._add(v, "Appearance cost weight",
                  Stepper(0.0, 0.0, 50.0, 0.5, is_float=True, decimals=2),
                  ["stitching", "w_appearance"], "num")
        v.addStretch()
        return w

    # ---- section nav ----
    def _select_section(self, idx: int):
        self._stack.setCurrentIndex(idx)
        for i, item in enumerate(self._rail_items):
            item.set_active(i == idx)

    # ---- config IO ----
    def _autoload(self):
        candidates = []
        cfg_dir = Path(__file__).resolve().parents[2] / "config"
        candidates += sorted((cfg_dir / "sites").glob("*.yaml")) if (cfg_dir / "sites").exists() else []
        # example.yaml (a real, fully-populated config with placeholder paths)
        # is a better first-run default than default.yaml (which is mostly
        # REPLACE_WITH_... placeholders) once there's no site config yet.
        if (cfg_dir / "example.yaml").exists():
            candidates.append(cfg_dir / "example.yaml")
        if (cfg_dir / "default.yaml").exists():
            candidates.append(cfg_dir / "default.yaml")
        if candidates:
            self._load_config(str(candidates[0]))
        else:
            self._refresh_validity()

    def _open_config(self):
        cfg_dir = Path(__file__).resolve().parents[2] / "config"
        start_dir = self._config_path or str((cfg_dir / "sites") if (cfg_dir / "sites").exists() else cfg_dir)
        path, _ = QFileDialog.getOpenFileName(
            self, "Load config", start_dir, "YAML files (*.yaml *.yml)")
        if not path:
            return
        self._load_config(path)

    def _load_config(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                self._config = yaml.safe_load(fh) or {}
        except Exception as exc:
            QMessageBox.critical(self, "Load error", str(exc))
            return
        self._config_path = path
        self._config_as_loaded = copy.deepcopy(self._config)
        self._file_lbl.setText(os.path.basename(path))
        self._populate()
        self._refresh_validity()

    def _read_widget_value(self, ctrl, kind, opts):
        """The value _collect() would currently write for this binding -
        shared between _collect() (the real write) and _populate() (which
        snapshots it right after loading, so _collect() can tell an
        optional field the user never touched from one they set to a
        value that happens to match its widget's own display default)."""
        if hasattr(ctrl, "_on_edit"):
            ctrl._on_edit()
        if kind == "bool":
            return bool(ctrl.isChecked())
        if kind == "seg":
            return ctrl.current()
        if kind == "seg_list":
            return [ctrl.current()]
        if kind == "seg_map_list":
            return [opts["map"][ctrl.current()]]
        if kind in ("num", "num_index"):
            return ctrl.value()
        if kind == "num_list":
            return [ctrl.value()]
        if kind == "path":
            return ctrl.text().strip()
        if kind == "num_csv_list":
            txt = ctrl.text().strip()
            if not txt:
                return None
            try:
                return [float(x.strip()) for x in txt.split(",") if x.strip()]
            except ValueError:
                return txt  # left as-is; _collect()'s try/except reports it
        return None  # detector_toggle: never optional, not read via this path

    def _populate(self):
        cfg = self._config
        for b in self._bindings:
            ctrl, path, kind, opts = b["control"], b["path"], b["kind"], b["opts"]
            val = get_path(cfg, path)
            try:
                if kind == "bool":
                    if val is not None:
                        ctrl.setChecked(bool(val))
                    elif b.get("initial_checked") is not None:
                        ctrl.setChecked(b["initial_checked"])
                elif kind == "seg":
                    if val is not None:
                        ctrl.set_current(str(val))
                elif kind == "seg_list":
                    cv = val[0] if isinstance(val, list) and val else val
                    if cv is not None:
                        ctrl.set_current(str(cv))
                elif kind == "seg_map_list":
                    cv = val[0] if isinstance(val, list) and val else val
                    inv = {v: k for k, v in opts["map"].items()}
                    ctrl.set_current(inv.get(cv, ctrl.current()))
                elif kind == "num":
                    if val is not None:
                        ctrl.set_value(val)
                elif kind == "num_list":
                    cv = val[0] if isinstance(val, list) and val else val
                    if cv is not None:
                        ctrl.set_value(cv)
                elif kind == "num_index":
                    if val is not None:
                        ctrl.set_value(val)
                elif kind == "path":
                    text = str(val) if val else ""
                    ctrl.setText(text)
                    # A long absolute path overflows its fixed-width field
                    # either way; showing the start (its own parent/drive)
                    # rather than the tail is what actually differentiates
                    # two sibling paths like a source and output folder
                    # that share a long common suffix, and a tooltip gives
                    # the rest on hover.
                    edit = getattr(ctrl, "edit", ctrl)
                    edit.setToolTip(text)
                    edit.setCursorPosition(0)
                elif kind == "num_csv_list":
                    ctrl.setText(", ".join(str(x) for x in val) if isinstance(val, list) else "")
                elif kind == "detector_toggle":
                    dets = get_path(cfg, ["insect_tracking", "detectors"]) or []
                    ctrl.setChecked(opts["value"] in dets)
            except Exception:
                pass
            if b["optional"]:
                try:
                    b["populated_value"] = self._read_widget_value(ctrl, kind, opts)
                except Exception:
                    b["populated_value"] = None
        self._refresh_tags()
        self._refresh_flower_tags()
        self._refresh_zone()
        self._on_source_changed(get_path(cfg, ["directories", "source"]) or "")

    def _collect(self) -> list[str]:
        cfg = self._config
        errors = []
        for b in self._bindings:
            ctrl, path, kind, opts = b["control"], b["path"], b["kind"], b["opts"]
            try:
                if hasattr(ctrl, "_on_edit"):
                    ctrl._on_edit()
                if b["optional"] and get_path(self._config_as_loaded, path) is None:
                    # Was absent when this config was loaded (or this is a
                    # brand-new template - _config_as_loaded is {} then, so
                    # every optional field starts "absent" until touched).
                    # Only write it if the user actually changed it from
                    # what _populate() displayed - see docs/refactor-plan.md
                    # §3.3 for the bug this prevents: every bound widget's
                    # value used to be written unconditionally, so loading
                    # a config that correctly omitted e.g.
                    # new_track_pending_match_distance and pressing Save
                    # would materialise that widget's constructor default
                    # (5px) in its place - 7-14x tighter than the tuned
                    # jump_distance[0]-based default the code actually
                    # falls back to when the key is genuinely absent.
                    current = self._read_widget_value(ctrl, kind, opts)
                    if current == b["populated_value"]:
                        continue
                if kind == "bool":
                    set_path(cfg, path, bool(ctrl.isChecked()))
                elif kind == "seg":
                    set_path(cfg, path, ctrl.current())
                elif kind == "seg_list":
                    set_path(cfg, path, [ctrl.current()])
                elif kind == "seg_map_list":
                    set_path(cfg, path, [opts["map"][ctrl.current()]])
                elif kind == "num":
                    set_path(cfg, path, ctrl.value())
                elif kind == "num_list":
                    set_path(cfg, path, [ctrl.value()])
                elif kind == "num_index":
                    set_path(cfg, path, ctrl.value())
                elif kind == "path":
                    set_path(cfg, path, ctrl.text().strip())
                elif kind == "num_csv_list":
                    current = self._read_widget_value(ctrl, kind, opts)
                    if current is not None:
                        set_path(cfg, path, current)
                elif kind == "detector_toggle":
                    member = opts["value"]
                    dets = get_path(cfg, ["insect_tracking", "detectors"])
                    if not isinstance(dets, list):
                        dets = []
                    has = member in dets
                    if ctrl.isChecked() and not has:
                        dets.append(member)
                    elif not ctrl.isChecked() and has:
                        dets = [d for d in dets if d != member]
                    set_path(cfg, ["insect_tracking", "detectors"], dets)
            except Exception as exc:
                errors.append(f"{'.'.join(map(str, path))}: {exc}")
        return errors

    def current_config(self) -> dict:
        """The config dict as Setup's widgets currently reflect it. Used
        by PolytrackApp to prefill ValidationScreen's path pickers when
        the user navigates straight to Validation without having started
        a run this session (PolytrackApp._config is still None then)."""
        errors = self._collect()
        if errors:
            QMessageBox.warning(self, "Config warning", "Some fields could not be read:\n" + "\n".join(errors[:8]))
        return self._config

    def apply_changes(self, changes: list) -> None:
        """Writes Validation's approved ConfigChange list into the config
        dict and refreshes the widgets to show it - called by
        PolytrackApp._apply_config_changes, then navigates here so the
        user reviews the change before pressing Save themselves (this
        method never writes to disk).

        Order matters: set_path must be followed by _populate(), not
        _save_config() or any path that starts with _collect(). _collect()
        overwrites self._config from the *current widget values* - if it
        ran first, it would silently discard the change this method just
        made, since the widgets don't know about it yet. _populate() is
        the read-from-config direction, so it's the one that makes the
        applied change visible instead of erasing it.
        """
        for change in changes:
            set_path(self._config, change.path, change.proposed)
        self._populate()
        self._refresh_validity()

    def _refresh_tags(self):
        labels = get_path(self._config, ["insect_tracking", "labels"]) or []
        classes = get_path(self._config, ["insect_tracking", "classes"]) or []
        parts = []
        for i, lab in enumerate(labels):
            cls = classes[i] if i < len(classes) else "?"
            parts.append(f"{lab} · class {cls}")
        if self._tags_label:
            self._tags_label.set_tone("yellow", "  |  ".join(parts) if parts else "none")

    def _refresh_zone(self):
        coord = get_path(self._config, ["insect_tracking", "spatial_filtering", "include_zone_coord"]) or []
        if self._zone_label:
            if len(coord) >= 4:
                self._zone_label.setText(f"{coord[0]}, {coord[1]}  →  {coord[2]}, {coord[3]}")
            else:
                self._zone_label.setText("not set")

    @staticmethod
    def _video_count_for(source: str) -> int:
        """Same folder scan ProcessingScreen._build_queue() uses to size
        the job queue, so the header pill's count actually matches what a
        run will process instead of being a hardcoded guess."""
        if not source:
            return 0
        p = Path(source)
        if p.is_file():
            return 1 if p.suffix in VIDEO_SUFFIXES else 0
        if not p.is_dir():
            return 0
        count = sum(1 for v in p.iterdir() if v.suffix in VIDEO_SUFFIXES)
        if count == 0:
            count = sum(1 for v in p.rglob("*") if v.suffix in VIDEO_SUFFIXES)
        return count

    def _on_source_changed(self, text: str):
        self.videoCountChanged.emit(self._video_count_for(text.strip()))
        self._refresh_frame_hints(text.strip())

    # ---- frames -> seconds hints (docs/config-ux-plan.md §3.5) ----
    def _probe_fps(self, source: str) -> float | None:
        """Frame rate of the first video under `source`, or None.

        "detection_interval: 300" means nothing until it says "10 s at
        30 fps". Cached per source path because this is called from a
        textChanged signal, and opening a video file on every keystroke
        would make the field unusable."""
        source = (source or "").strip()
        if not source:
            return None
        if source in self._fps_cache:
            return self._fps_cache[source]
        fps = None
        try:
            import cv2   # imported lazily: pulling OpenCV in at module
                          # import would slow every UI start for a hint
            path = Path(source).expanduser()
            video = path
            if path.is_dir():
                video = next((p for p in sorted(path.iterdir())
                              if p.suffix in VIDEO_SUFFIXES), None)
            if video is not None and video.is_file():
                cap = cv2.VideoCapture(str(video))
                try:
                    value = cap.get(cv2.CAP_PROP_FPS)
                finally:
                    cap.release()
                if value and 0 < value < 1000:
                    fps = float(value)
        except Exception:
            fps = None
        self._fps_cache[source] = fps
        return fps

    @staticmethod
    def _duration_hint(frames: float, fps: float) -> str:
        seconds = frames / fps
        if seconds < 1:
            return f"about {seconds * 1000:.0f} ms at {fps:.0f} fps"
        if seconds < 90:
            return f"about {seconds:.1f} s at {fps:.0f} fps"
        return f"about {seconds / 60:.1f} min at {fps:.0f} fps"

    def _refresh_frame_hints(self, source: str):
        """Append a real-time equivalent to every frame-counted row, so a
        frame count reads as a duration without the user doing the sum."""
        fps = self._probe_fps(source)
        for b in self._bindings:
            ctrl = b["control"]
            if unit_for(b["path"]) != "frames":
                continue
            row = self._row_widget_for(b)
            if row is None or getattr(row, "desc_label", None) is None:
                continue
            base = getattr(row, "desc_base", None)
            if base is None:
                base = row.desc_short
                row.desc_base = base
            try:
                frames = float(ctrl.value())
            except Exception:
                frames = 0.0
            if fps and frames > 0:
                row.desc_short = f"{base} ({self._duration_hint(frames, fps)})"
            else:
                row.desc_short = base
        self._apply_dependencies()

    def current_video_count(self) -> int:
        return self._video_count_for(get_path(self._config, ["directories", "source"]) or "")

    def _edit_tags(self):
        labels = get_path(self._config, ["insect_tracking", "labels"]) or []
        classes = get_path(self._config, ["insect_tracking", "classes"]) or []
        lab_txt, ok = QInputDialog.getText(self, "Tracked labels",
                                           "Comma-separated labels:", text=", ".join(map(str, labels)))
        if not ok:
            return
        cls_txt, ok = QInputDialog.getText(self, "Tracked classes",
                                           "Comma-separated class IDs:", text=", ".join(map(str, classes)))
        if not ok:
            return
        new_labels = [s.strip() for s in lab_txt.split(",") if s.strip()]
        new_classes = []
        for s in cls_txt.split(","):
            s = s.strip()
            if s:
                try:
                    new_classes.append(int(s))
                except ValueError:
                    new_classes.append(s)
        set_path(self._config, ["insect_tracking", "labels"], new_labels)
        set_path(self._config, ["insect_tracking", "classes"], new_classes)
        self._refresh_tags()

    def _refresh_flower_tags(self):
        labels = get_path(self._config, ["flower_tracking", "labels"]) or []
        classes = get_path(self._config, ["flower_tracking", "classes"]) or []
        parts = []
        for i, lab in enumerate(labels):
            cls = classes[i] if i < len(classes) else "?"
            parts.append(f"{lab} · class {cls}")
        if self._flower_tags_label:
            self._flower_tags_label.set_tone("yellow", "  |  ".join(parts) if parts else "none")

    def _edit_flower_tags(self):
        labels = get_path(self._config, ["flower_tracking", "labels"]) or []
        classes = get_path(self._config, ["flower_tracking", "classes"]) or []
        lab_txt, ok = QInputDialog.getText(self, "Flower species",
                                           "Comma-separated labels:", text=", ".join(map(str, labels)))
        if not ok:
            return
        cls_txt, ok = QInputDialog.getText(self, "Flower classes",
                                           "Comma-separated class IDs:", text=", ".join(map(str, classes)))
        if not ok:
            return
        new_labels = [s.strip() for s in lab_txt.split(",") if s.strip()]
        new_classes = []
        for s in cls_txt.split(","):
            s = s.strip()
            if s:
                try:
                    new_classes.append(int(s))
                except ValueError:
                    new_classes.append(s)
        set_path(self._config, ["flower_tracking", "labels"], new_labels)
        set_path(self._config, ["flower_tracking", "classes"], new_classes)
        self._refresh_flower_tags()

    def _refresh_validity(self) -> bool:
        required = ["directories", "source", "output", "insect_tracking", "flower_tracking"]
        ok = bool(self._config) and all(k in self._config for k in required)
        self._valid_pill.set_tone("ok" if ok else "err", "valid" if ok else "invalid")
        return ok

    def _save_config(self, path: str | None = None) -> str | None:
        errors = self._collect()
        if errors:
            QMessageBox.warning(self, "Save warning", "Some fields could not be saved:\n" + "\n".join(errors[:8]))
            return None
        if path is None:
            path = self._config_path
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save config", str(Path.home()), "YAML files (*.yaml *.yml)")
            if not path:
                return None
        path = _normalise_yaml_save_path(path)
        try:
            _write_yaml_atomic(path, self._config)
        except Exception as exc:
            QMessageBox.critical(self, "Save error", str(exc))
            return None
        self._config_path = path
        self._file_lbl.setText(os.path.basename(path))
        self._refresh_validity()
        self._valid_pill.set_tone("ok", "saved")
        QMessageBox.information(self, "Config saved", f"Saved config to:\n{path}")
        # The modal above blocks until acknowledged, so by the time it
        # returns "saved" has been seen - revert to a live validity read
        # rather than leaving the pill permanently claiming "saved" even
        # after the user edits a field again.
        self._refresh_validity()
        return path

    @staticmethod
    def _config_dir() -> Path:
        return Path(__file__).resolve().parents[2] / "config"

    def _preset_sources(self) -> list[tuple[str, Path]]:
        """Real configs on this machine that make a sensible starting
        point, most general first (docs/config-ux-plan.md §4.3).

        These are discovered, never invented: config/sites/ is a
        gitignored directory of the operator's own tuned deployments, so
        what is offered here differs per machine and no fabricated
        "typical windy orchard" numbers are shipped."""
        cfg_dir = self._config_dir()
        found: list[tuple[str, Path]] = []
        if (cfg_dir / "example.yaml").exists():
            found.append(("Example - a complete, annotated real-world config",
                          cfg_dir / "example.yaml"))
        for sub in ("presets", "sites"):
            d = cfg_dir / sub
            if not d.exists():
                continue
            for path in sorted(d.glob("*.yaml")):
                found.append((f"{sub}/{path.stem}", path))
        return found

    def _new_from_preset(self):
        """Start from a config that already works, rather than from
        placeholders - the user then only has to change paths and models."""
        presets = self._preset_sources()
        if not presets:
            QMessageBox.information(
                self, "No presets available",
                "No starting configs were found in config/example.yaml, "
                "config/presets/ or config/sites/.\n\nUse New template for a blank "
                "config with placeholder paths.")
            return
        labels = [label for label, _ in presets]
        choice, ok = QInputDialog.getItem(
            self, "New config from preset",
            "Start from which config? Its tracking settings are copied; you then "
            "change the folders and model files to your own.",
            labels, 0, False)
        if not ok or not choice:
            return
        src = dict(presets)[choice]
        self._new_config_from(src, "New config from preset")

    def _new_config_from(self, src: Path | None, dialog_title: str):
        cfg_dir = self._config_dir()
        dest, _ = QFileDialog.getSaveFileName(
            self, dialog_title, str(cfg_dir / "sites"), "YAML files (*.yaml *.yml)")
        if not dest:
            return
        dest = _normalise_yaml_save_path(dest)
        try:
            if src and src.exists():
                with open(src) as fh:
                    data = yaml.safe_load(fh) or {}
            else:
                data = {"directories": {"source": "", "output": ""}}
            _write_yaml_atomic(dest, data)
        except Exception as exc:
            QMessageBox.critical(self, "Template error", str(exc))
            return
        self._load_config(dest)

    def _new_template(self):
        """A blank template, always seeded from config/default.yaml.

        This used to seed from `next(config/sites/*.yaml)` - whichever
        site config happened to sort first - so "New template" silently
        handed a new user another deployment's tuned thresholds and paths
        with no indication of where they came from. Starting from someone
        else's config is now a deliberate choice via New from preset."""
        cfg_dir = self._config_dir()
        src = cfg_dir / "default.yaml"
        self._new_config_from(src if src.exists() else None, "New config template")


    def _preview_windows_on(self) -> list[str]:
        """The two settings that open an on-screen window during a run
        (docs/config-ux-plan.md §4.5). Both need a display, and neither
        works once main.py is dispatched with more than one worker."""
        on = []
        if get_path(self._config, ["output", "show"]):
            on.append("Show preview")
        if get_path(self._config, ["insect_tracking", "detector_properties",
                                    "fgbg_detection", "show"]):
            on.append("Show FGBG debug window")
        return on

    def _confirm_preview_windows(self) -> bool:
        """Warn before starting a parallel run with a preview window on -
        every worker would try to open its own, which fails outright on a
        headless machine. Returns False if the user chose to go back."""
        if self._num_workers.value() <= 1:
            return True
        windows = self._preview_windows_on()
        if not windows:
            return True
        answer = QMessageBox.warning(
            self, "Preview windows with parallel workers",
            f"{' and '.join(windows)} is switched on, and this run uses "
            f"{self._num_workers.value()} parallel workers.\n\nEvery worker opens its "
            "own window, which will fail on a machine with no display and is unusable "
            "even on one with a display.\n\nStart the run anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def _continue(self):
        if not self._refresh_validity():
            QMessageBox.warning(self, "Invalid config", "Config is missing required sections.")
            return
        errors = self._collect()
        if errors:
            QMessageBox.warning(self, "Invalid config", "Some fields could not be read:\n" + "\n".join(errors[:8]))
            return
        if not self._confirm_preview_windows():
            return
        # write working run config
        fd, run_path = tempfile.mkstemp(suffix=".yaml", prefix="polytrack_run_")
        os.close(fd)
        _write_yaml_atomic(run_path, self._config)
        self._on_continue(run_path, self._config, self._skip_existing.isChecked(),
                           self._num_workers.value(), self._gpu_ids.text().strip())


# ---------------------------------------------------------------------------
# Stage 2 — Processing
# ---------------------------------------------------------------------------

VIDEO_SUFFIXES = (".avi", ".mp4", ".h264", ".MTS", ".mov")


def _normalise_yaml_save_path(path: str) -> str:
    target = Path(path).expanduser()
    if target.suffix.lower() not in {".yaml", ".yml"}:
        target = target.with_suffix(".yaml")
    return str(target)


def _write_yaml_atomic(path: str, data: dict) -> None:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        suffix=target.suffix or ".yaml",
        prefix=f".{target.stem}.",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, default_flow_style=False, allow_unicode=True, sort_keys=False)
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


class StatCard(GlassPanel):

    def __init__(self, value: str, label: str, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 12, 16, 12)
        v.setSpacing(2)
        self.value = QLabel(value)
        self.value.setFont(_mono(20, bold=True))
        register_style(self.value, lambda w: w.setStyleSheet(f"color:{PAL['text_pri'].name()};"))
        v.addWidget(self.value)
        v.addWidget(_eyebrow(label))

    def set_value(self, text: str):
        self.value.setText(text)


class StatusDot(QWidget):
    """Small status dot.  state: done / running / queued / failed."""

    def __init__(self, state="queued", parent=None):
        super().__init__(parent)
        self.state = state
        self._phase = 0.0
        self.setFixedSize(14, 14)
        track_theme(self)

    def set_state(self, state):
        self.state = state
        self.update()

    def set_phase(self, ph):
        self._phase = ph
        if self.state == "running":
            self.update()

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        col = {"done": PAL["ok"], "running": PAL["yellow"], "queued": PAL["text_dim"],
               "failed": PAL["err"]}[self.state]
        if self.state == "running":
            halo = QColor(col); halo.setAlpha(int(60 + 50 * self._phase))
            p.setBrush(QBrush(halo)); p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(0, 0, 14, 14))
            p.setBrush(QBrush(col)); p.drawEllipse(QRectF(3.5, 3.5, 7, 7))
        else:
            p.setBrush(QBrush(col)); p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(3, 3, 8, 8))


def _style_progress(w: QWidget):
    w.setStyleSheet(f"""
        QProgressBar {{ background:{rgba(PAL['field'])}; border:1px solid {rgba(PAL['border'])};
                        border-radius:5px; height:8px; text-align:center; }}
        QProgressBar::chunk {{ background:{PAL['yellow'].name()}; border-radius:5px; }}""")


class JobRow(QWidget):

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self.state = "queued"
        self.tracks = 0
        self.ratio = 0.0
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(6)
        top = QHBoxLayout(); top.setSpacing(10)
        self.dot = StatusDot("queued")
        top.addWidget(self.dot)
        col = QVBoxLayout(); col.setSpacing(1)
        self.name_lbl = QLabel(name)
        self.name_lbl.setFont(_mono(11, bold=True))
        register_style(self.name_lbl, lambda w: w.setStyleSheet(f"color:{PAL['text_pri'].name()};"))
        self.sub_lbl = QLabel("queued")
        self.sub_lbl.setFont(_ui(9))
        register_style(self.sub_lbl, lambda w: w.setStyleSheet(f"color:{PAL['text_dim'].name()};"))
        col.addWidget(self.name_lbl); col.addWidget(self.sub_lbl)
        top.addLayout(col, 1)
        self.pct_lbl = QLabel("—")
        self.pct_lbl.setFont(_mono(10, bold=True))
        register_style(self.pct_lbl, lambda w: w.setStyleSheet(f"color:{PAL['text_sec'].name()};"))
        top.addWidget(self.pct_lbl)
        v.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        register_style(self.bar, _style_progress)
        v.addWidget(self.bar)
        register_style(self, self._restyle)

    def _restyle(self, _w=None):
        if self.state == "running":
            bg = QColor(PAL["yellow"]); bg.setAlpha(22)
            self.setStyleSheet(f"background:{rgba(bg)}; border-radius:9px;")
        elif self.state == "failed":
            bg = QColor(PAL["err"]); bg.setAlpha(22)
            self.setStyleSheet(f"background:{rgba(bg)}; border-radius:9px;")
        else:
            self.setStyleSheet("background:transparent; border-radius:9px;")

    def set_state(self, state):
        self.state = state
        self.dot.set_state(state)
        self._restyle()

    def set_ratio(self, ratio: float):
        self.ratio = max(0.0, min(1.0, ratio))
        self.bar.setValue(int(self.ratio * 1000))
        self.pct_lbl.setText(f"{self.ratio * 100:.0f}%")

    def set_sub(self, text: str):
        self.sub_lbl.setText(text)


class ProcessingScreen(BackgroundMixin, QWidget):

    # Emitted when the user clicks "Validation ->"; PolytrackApp routes
    # this to _goto_stage(2) rather than ProcessingScreen navigating
    # directly, since it doesn't own the QStackedWidget.
    openValidationRequested = Signal()
    # Emitted from _on_finished so PolytrackApp can reflect the outcome in
    # the header (e.g. the run_pill tone) without ProcessingScreen reaching
    # into HeaderBar directly.
    runFinished = Signal(int)

    _RE_PCT = re.compile(r"\]\s*([\d.]+)%")
    _RE_SAVED = re.compile(r"(\d+)\s+saved tracks")
    _RE_FLOWERS = re.compile(r"(\d+)\s+flowers")
    _RE_FPS = re.compile(r"Processing FPS:\s*([\d.]+)")
    _RE_FRAMES = re.compile(r"(\d+)/(\d+)\s+frames")
    _RE_FINISHED = re.compile(r"Tracking finished for\s+(.+?)\s*\|")
    _RE_SKIP = re.compile(r"Skipping\s+(.+?)\s+\(output directory exists\)")
    # main.py prints this identically from the sequential loop and from
    # each parallel worker on an unhandled per-video exception - it's the
    # only failure signal available (RE_FINISHED never fires for that
    # video, so without this its row would sit at "running"/"queued"
    # forever instead of showing the failure).
    _RE_FAILED = re.compile(r"^\[\d+/\d+\]\s+FAILED:\s+(.+?):\s")
    # Only the per-frame progress line matches this AND carries a "]NN%" -
    # used to keep it out of the console (it's already reflected in the
    # job queue and stat cards) without also hiding "Tracking finished",
    # "FAILED", or plain log lines that happen to start with a filename.
    _RE_PROGRESS_LINE = re.compile(r"^\S.*?\s+\[")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self._stitch_process: QProcess | None = None
        self._config: dict = {}
        self._config_path: str | None = None
        self._frame_pipe: str | None = None
        self._frame_timer: QTimer | None = None
        self._last_frame_mtime = 0.0
        self._rows: list[JobRow] = []
        self._total = 0
        self._parallel = False
        self._last_active_row: JobRow | None = None
        self._start_time = 0.0
        self._show_preview = False
        self._paused = False
        self._build()

        self._pulse = QTimer(self)
        self._pulse.timeout.connect(self._tick_pulse)
        self._pulse.start(60)
        self._pulse_phase = 0.0
        self._eta_timer = QTimer(self)
        self._eta_timer.timeout.connect(self._tick_eta)
        self._eta_timer.start(1000)

    # ---- construction ----
    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 8, 24, 16)
        root.setSpacing(14)

        # stat strip
        strip = QHBoxLayout(); strip.setSpacing(12)
        self.card_job = StatCard("0%", "Whole job")
        self.card_cur = StatCard("0 / 0", "Videos completed")
        self.card_fps = StatCard("—", "Throughput  fps")
        self.card_tracks = StatCard("0", "Saved tracks")
        self.card_eta = StatCard("—", "Est. remaining")
        for c in (self.card_job, self.card_cur, self.card_fps, self.card_tracks, self.card_eta):
            strip.addWidget(c, 1)
        root.addLayout(strip)

        # whole-job progress
        jobpanel = GlassPanel()
        jl = QVBoxLayout(jobpanel)
        jl.setContentsMargins(18, 12, 18, 12)
        jl.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(_eyebrow("Whole-job progress"))
        head.addStretch()
        self.job_sub = _label("video 0 of 0 · 00:00 elapsed", size=10, tone="text_dim")
        head.addWidget(self.job_sub)
        jl.addLayout(head)
        self.job_bar = QProgressBar()
        self.job_bar.setRange(0, 1000); self.job_bar.setValue(0)
        self.job_bar.setTextVisible(False); self.job_bar.setFixedHeight(10)
        register_style(self.job_bar, _style_progress)
        jl.addWidget(self.job_bar)
        root.addWidget(jobpanel)

        # body
        body = QHBoxLayout(); body.setSpacing(16)

        # left: queue
        left = GlassPanel()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(16, 14, 16, 14)
        ll.setSpacing(8)
        qh = QHBoxLayout()
        qh.addWidget(_eyebrow("Job queue"))
        qh.addStretch()
        qh.addWidget(_label("per-video", size=9, tone="text_dim"))
        ll.addLayout(qh)
        self._queue_scroll = QScrollArea()
        self._queue_scroll.setWidgetResizable(True)
        self._queue_inner = QWidget()
        self._queue_inner.setStyleSheet("background:transparent;")
        self._queue_layout = QVBoxLayout(self._queue_inner)
        self._queue_layout.setContentsMargins(0, 0, 6, 0)
        self._queue_layout.setSpacing(4)
        self._queue_layout.addStretch()
        self._queue_scroll.setWidget(self._queue_inner)
        ll.addWidget(self._queue_scroll, 1)

        ctrl = QHBoxLayout(); ctrl.setSpacing(8)
        self.pause_btn = PolyButton("❚❚ Pause", variant="ghost", small=True)
        self.stop_btn = PolyButton("■ Stop", variant="danger", small=True)
        self.review_btn = PolyButton("Validation →", variant="ghost", small=True)
        # Both start disabled - this screen is reachable from the header
        # stepper with no run active, and a clickable-looking Pause/Stop
        # next to an all-zero dashboard reads as a stuck run rather than
        # an idle one.
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.review_btn.setEnabled(False)
        self.review_btn.setToolTip("Review this run's tracked output in the Validation step")
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.stop_btn.clicked.connect(self._stop)
        self.review_btn.clicked.connect(self.openValidationRequested.emit)
        ctrl.addWidget(self.pause_btn)
        ctrl.addWidget(self.stop_btn)
        ctrl.addWidget(self.review_btn)
        ctrl.addStretch()
        self.elapsed_lbl = _label("00:00 / —", size=10, tone="text_sec")
        ctrl.addWidget(self.elapsed_lbl)
        ll.addLayout(ctrl)
        body.addWidget(left, 2)

        # right: preview + console
        right = QVBoxLayout(); right.setSpacing(12)
        self._preview = PreviewWidget()
        right.addWidget(self._preview, 3)

        console_panel = GlassPanel()
        cl = QVBoxLayout(console_panel)
        cl.setContentsMargins(16, 12, 16, 12)
        cl.setSpacing(8)
        ch = QHBoxLayout()
        ch.addWidget(_eyebrow("Console · live output"))
        ch.addStretch()
        self.log_chip = StatusPill("log_level —", tone="info")
        ch.addWidget(self.log_chip)
        cl.addLayout(ch)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setFont(_mono(10))
        # Per-frame progress lines are filtered out of the console (see
        # _RE_PROGRESS_LINE / _on_stdout) since they're already reflected
        # in the job queue and stat cards, but a long run still produces
        # plenty of genuine log lines - cap the document so it can't grow
        # without bound over a multi-hour batch.
        self.console.document().setMaximumBlockCount(4000)
        register_style(self.console, _style_console)
        cl.addWidget(self.console, 1)
        right.addWidget(console_panel, 2)
        body.addLayout(right, 3)

        root.addLayout(body, 1)

    def _tick_pulse(self):
        import math
        self._pulse_phase = (self._pulse_phase + 0.08) % 1.0
        val = (math.sin(self._pulse_phase * 2 * math.pi) + 1) / 2
        for r in self._rows:
            if r.state == "running":
                r.dot.set_phase(val)
        if self._show_preview:
            self._preview.set_rec(val > 0.5)

    def _tick_eta(self):
        if self._process and self._process.state() != QProcess.ProcessState.NotRunning:
            elapsed = time.time() - self._start_time
            ratio = self._whole_ratio()
            eta = (elapsed * (1 - ratio) / ratio) if ratio > 0.02 else 0
            self.card_eta.set_value(f"~{_fmt_time(eta)}" if eta else "—")
            self.elapsed_lbl.setText(f"{_fmt_time(elapsed)} / ~{_fmt_time(eta) if eta else '—'}")
            running = sum(1 for r in self._rows if r.state == "running")
            done = sum(1 for r in self._rows if r.state == "done")
            if self._parallel:
                status = f"{running} running, {done} done of {self._total}"
            else:
                status = f"video {max(1, done + running)} of {self._total}"
            self.job_sub.setText(f"{status} · {_fmt_time(elapsed)} elapsed")

    # ---- run lifecycle ----
    def start_run(self, config_path: str, config: dict, skip_existing: bool = False,
                   num_workers: int = 1, gpu_ids: str = ""):
        self._config_path = config_path
        self._config = config
        self._parallel = bool(num_workers and num_workers > 1)
        # --frame-pipe is one shared file path; every parallel worker would
        # write JPEGs to it concurrently and corrupt each other's frames,
        # so live preview only makes sense (and is only requested here)
        # with a single worker.
        want_preview = bool(get_path(config, ["output", "show"]))
        self._show_preview = want_preview and not self._parallel
        self.review_btn.setEnabled(bool(get_path(config, ["directories", "output"])))
        log_level = get_path(config, ["output", "log_level"]) or "INFO"
        self.log_chip.set_tone("info", f"log_level {log_level}")
        self.console.clear()
        self._build_queue()
        self._last_active_row = None
        self._paused = False
        self.pause_btn.setText("❚❚ Pause")
        self._start_time = time.time()

        # Run as `python -m polytrack.main` (not a bare script path) so the
        # subprocess resolves `polytrack.*` imports correctly regardless of
        # whether the package is pip-installed - the PYTHONPATH prepend
        # below covers the not-installed dev case; an editable install
        # makes it redundant but harmless.
        args = ["-m", "polytrack.main", "--config", config_path,
                "--skip-existing" if skip_existing else "--override-output"]
        if self._parallel:
            args += ["--num-workers", str(num_workers)]
            if gpu_ids.strip():
                args += ["--gpu-ids", gpu_ids.strip()]

        self._preview.set_enabled(self._show_preview)
        if want_preview and self._parallel:
            self._log("[INFO] Live preview disabled: not supported with more than 1 parallel worker.", "warn")
        if self._show_preview:
            fd, self._frame_pipe = tempfile.mkstemp(suffix=".jpg", prefix="polytrack_frame_")
            os.close(fd)
            args += ["--frame-pipe", self._frame_pipe]
            self._frame_timer = QTimer(self)
            self._frame_timer.timeout.connect(self._poll_frame)
            self._frame_timer.start(66)

        src_dir = str(Path(__file__).resolve().parents[1])
        env = QProcessEnvironment.systemEnvironment()
        existing_pythonpath = env.value("PYTHONPATH", "")
        env.insert("PYTHONPATH", src_dir + (os.pathsep + existing_pythonpath if existing_pythonpath else ""))

        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.setProcessEnvironment(env)
        self._process.setWorkingDirectory(src_dir)
        self._process.readyRead.connect(self._on_stdout)
        self._process.finished.connect(self._on_finished)
        self._process.errorOccurred.connect(
            lambda err: self._log(f"[ERROR] QProcess: {err}", "err"))

        self._log("[INFO] Launching python -m polytrack.main", "info")
        self._log(f"[INFO] Config: {config_path}", "text_dim")
        self.stop_btn.setEnabled(True)
        self.pause_btn.setEnabled(True)
        if self._total and not self._parallel:
            self._set_running(0)
        self._update_whole()
        self._process.start(sys.executable, args)

    def _build_queue(self):
        for r in self._rows:
            r.setParent(None)
            r.deleteLater()
        self._rows.clear()
        source = get_path(self._config, ["directories", "source"]) or ""
        videos = []
        sp = Path(source)
        if sp.is_dir():
            videos = sorted(str(v.name) for v in sp.iterdir() if v.suffix in VIDEO_SUFFIXES)
            if not videos:
                videos = sorted(str(v.name) for v in sp.rglob("*") if v.suffix in VIDEO_SUFFIXES)
        elif sp.is_file():
            videos = [sp.name]
        if not videos:
            videos = ["(no videos found)"]
        self._total = len([v for v in videos if v != "(no videos found)"])
        for name in videos:
            row = JobRow(name)
            self._rows.append(row)
            self._queue_layout.insertWidget(self._queue_layout.count() - 1, row)
        self.card_cur.set_value(f"0 / {self._total}")

    def _row_by_name(self, name: str) -> JobRow | None:
        for r in self._rows:
            if r.name == name or Path(r.name).name == Path(name).name:
                return r
        return None

    def _set_running(self, idx: int):
        """Sequential-mode only: exactly one row is ever "running" at a
        time, in queue order, so advancing to idx safely implies every
        earlier row finished and every later one hasn't started. Parallel
        mode has N rows genuinely running at once, so it marks each row's
        own transition individually instead of calling this (see _parse())."""
        for i, r in enumerate(self._rows):
            if i < idx:
                if r.state != "done":
                    r.set_state("done"); r.set_ratio(1.0)
            elif i == idx:
                r.set_state("running")
                r.set_sub("tracking · 0 tracks")
            else:
                r.set_state("queued")

    def _on_stdout(self):
        if not self._process:
            return
        raw = bytes(self._process.readAll()).decode("utf-8", errors="replace")
        for line in re.split(r"[\r\n]+", raw):
            line = line.strip()
            if not line:
                continue
            self._parse(line)
            # Per-frame progress lines are already reflected in the job
            # queue/stat cards; logging them too is what turns a 30-minute
            # video (one line per 30 frames) into ~1,800 console lines
            # that bury the INFO/WARNING/ERROR lines around them.
            if not self._RE_PROGRESS_LINE.match(line):
                self._log_line(line)

    def _parse(self, line: str):
        msk = self._RE_SKIP.search(line)
        if msk:
            stem = msk.group(1).strip()
            for r in self._rows:
                if Path(r.name).stem == stem and r.state != "done":
                    idx = self._rows.index(r)
                    r.set_state("done"); r.set_ratio(1.0); r.set_sub("skipped · output exists")
                    if not self._parallel and idx + 1 < len(self._rows):
                        self._set_running(idx + 1)
                    break
            self._update_whole()
            return

        m = self._RE_FINISHED.search(line)
        if m:
            row = self._row_by_name(m.group(1))
            if row:
                idx = self._rows.index(row)
                row.set_state("done"); row.set_ratio(1.0)
                row.set_sub(f"done · {row.tracks} tracks")
                if not self._parallel and idx + 1 < len(self._rows):
                    self._set_running(idx + 1)
            self._update_whole()
            return

        mfail = self._RE_FAILED.search(line)
        if mfail:
            row = self._row_by_name(mfail.group(1).strip())
            if row:
                idx = self._rows.index(row)
                was_running = row.state == "running"
                row.set_state("failed")
                row.set_sub("failed - see console" if was_running else "failed before starting")
                if not self._parallel and idx + 1 < len(self._rows):
                    self._set_running(idx + 1)
            self._update_whole()
            return

        # per-frame progress line begins with the video name
        head = self._RE_PROGRESS_LINE.match(line)
        if head:
            row = self._row_by_name(line.split("[", 1)[0].strip())
            if row and row.state not in ("done", "failed"):
                idx = self._rows.index(row)
                if row.state != "running":
                    if self._parallel:
                        row.set_state("running")
                        row.set_sub("tracking · 0 tracks")
                    else:
                        self._set_running(idx)
                mp = self._RE_PCT.search(line)
                if mp:
                    row.set_ratio(float(mp.group(1)) / 100.0)
                    self._last_active_row = row
                ms = self._RE_SAVED.search(line)
                if ms:
                    row.tracks = int(ms.group(1))
                    self.card_tracks.set_value(str(row.tracks))
                    row.set_sub(f"tracking · {row.tracks} tracks")
                self._update_whole()

        mf = self._RE_FRAMES.search(line)
        if mf and self._show_preview:
            self._preview.set_frame_info(int(mf.group(1)), int(mf.group(2)))
        mfps = self._RE_FPS.search(line)
        if mfps:
            fps = float(mfps.group(1))
            self.card_fps.set_value(f"{fps:.1f}")
            self._preview.set_fps(fps)

    def _whole_ratio(self) -> float:
        """Sum of each row's own progress (1.0 done, its live ratio while
        running, 0 otherwise) over the total - this is accurate for both
        sequential and parallel runs without needing a separate "how many
        finished so far" counter, which in parallel mode main.py can't
        actually provide: the "Completed n/m" line it prints per video
        names that video's original queue position, not a running count
        of finished videos, since videos don't finish in that order under
        more than one worker."""
        if not self._total:
            return 0.0
        total_progress = 0.0
        for r in self._rows:
            if r.state == "done":
                total_progress += 1.0
            elif r.state == "running":
                total_progress += r.ratio
        return min(1.0, total_progress / self._total)

    def _update_whole(self):
        r = self._whole_ratio()
        self.job_bar.setValue(int(r * 1000))
        self.card_job.set_value(f"{r * 100:.0f}%")
        done = sum(1 for row in self._rows if row.state == "done")
        self.card_cur.set_value(f"{done} / {self._total}")
        if self._show_preview and self._last_active_row is not None:
            self._preview.set_filename(self._last_active_row.name)

    def _log_line(self, line: str):
        if re.search(r"\bERROR\b|error", line):
            tone = "err"
        elif re.search(r"\bWARN", line) or "warning" in line.lower():
            tone = "warn"
        elif re.search(r"\bOK\b|finished|complete", line, re.I):
            tone = "ok"
        elif "INFO" in line:
            tone = "info"
        else:
            tone = "text_sec"
        self._log(line, tone)

    def _log(self, text: str, tone: str = "text_sec"):
        col = PAL.get(tone, PAL["text_sec"])
        self.console.append(f'<span style="color:{col.name()};">{text}</span>')
        self.console.moveCursor(QTextCursor.MoveOperation.End)

    def _poll_frame(self):
        if not self._frame_pipe or not Path(self._frame_pipe).exists():
            return
        try:
            mtime = Path(self._frame_pipe).stat().st_mtime
        except OSError:
            return
        if mtime <= self._last_frame_mtime:
            return
        self._last_frame_mtime = mtime
        pix = QPixmap(self._frame_pipe)
        if not pix.isNull():
            self._preview.set_pixmap(pix)

    @staticmethod
    def _send_signal(pid: int, sig) -> None:
        """Signal the whole process group, not just this pid. main.py
        makes itself its own process-group leader before spawning any
        ProcessPoolExecutor workers (see its cli_main()), so with >1
        worker this is what actually reaches every worker instead of
        just the top-level python -m polytrack.main process - os.kill()
        alone left workers running (and un-pausable) under --num-workers."""
        if hasattr(os, "killpg"):
            try:
                os.killpg(pid, sig)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        os.kill(pid, sig)

    def _toggle_pause(self):
        if not self._process or self._process.state() == QProcess.ProcessState.NotRunning:
            return
        pid = int(self._process.processId())
        if not pid:
            return
        try:
            if self._paused:
                self._send_signal(pid, signal.SIGCONT)
                self.pause_btn.setText("❚❚ Pause")
                self._log("[INFO] Resumed.", "info")
            else:
                self._send_signal(pid, signal.SIGSTOP)
                self.pause_btn.setText("▶ Resume")
                self._log("[INFO] Paused.", "warn")
            self._paused = not self._paused
        except (ProcessLookupError, PermissionError, OSError) as exc:
            self._log(f"[WARN] Pause unsupported: {exc}", "warn")
            self.pause_btn.setVisible(False)

    def _stop(self):
        if self._process and self._process.state() != QProcess.ProcessState.NotRunning:
            pid = int(self._process.processId())
            if self._paused:
                try:
                    self._send_signal(pid, signal.SIGCONT)
                except OSError:
                    pass
                self._paused = False
            # SIGINT (not terminate()'s SIGTERM) so main.py's KeyboardInterrupt
            # handler runs: it saves in-progress tracks and releases the output
            # VideoWriter before exiting. SIGTERM/SIGKILL skip that entirely and
            # leave the output mp4 truncated/unplayable.
            self._log("[WARN] Stopping… saving in-progress tracks and finalizing output video.", "warn")
            try:
                self._send_signal(pid, signal.SIGINT)
            except OSError:
                pass
            if not self._process.waitForFinished(8000):
                self._log("[WARN] Process did not stop gracefully; terminating.", "warn")
                self._process.terminate()
                if not self._process.waitForFinished(3000):
                    self._process.kill()

    def _on_finished(self, exit_code: int, _status):
        if self._frame_timer:
            self._frame_timer.stop(); self._frame_timer = None
        for r in self._rows:
            if r.state in ("running", "queued"):
                was_running = r.state == "running"
                if exit_code == 0:
                    # Process exited cleanly but this row never reported
                    # its own completion line (e.g. a plain successful
                    # exit that raced the last stdout read) - trust the
                    # process's own exit code over a stale row state.
                    r.set_state("done"); r.set_ratio(1.0)
                    r.set_sub(f"done · {r.tracks} tracks")
                else:
                    r.set_state("failed")
                    r.set_sub("interrupted" if was_running else "not started")
        self._update_whole()
        self.stop_btn.setEnabled(False)
        self.pause_btn.setEnabled(False)
        failed = sum(1 for r in self._rows if r.state == "failed")
        if exit_code == 0 and not failed:
            self._log("[OK] Processing complete.", "ok")
        elif exit_code == 0:
            self._log(f"[WARN] Processing finished with {failed} failed video(s) - see above.", "warn")
        else:
            self._log(f"[ERROR] Exited with code {exit_code}.", "err")
        if exit_code == 0 and get_path(self._config, ["stitching", "enabled"]):
            self._run_stitching(exit_code)
        else:
            self._cleanup_tmp()
            self.runFinished.emit(exit_code)

    def _run_stitching(self, run_exit_code: int):
        """Post-run offline reconstruction (see Stitching section / phase 6
        of docs/refactor-plan.md): tools/stitch_tracks.py reconnects
        tracklets the online tracker left fragmented after occlusion
        timeouts, writing to <output>/stitched without touching the raw
        output. Runs only when stitching.enabled is set and the tracking
        run itself succeeded."""
        tracks_dir = get_path(self._config, ["directories", "output"])
        if not tracks_dir or not Path(tracks_dir).is_dir():
            self._log("[WARN] Stitching enabled but no output directory to stitch; skipping.", "warn")
            self._cleanup_tmp()
            self.runFinished.emit(run_exit_code)
            return
        script = Path(__file__).resolve().parents[2] / "tools" / "stitch_tracks.py"
        self._log(f"[INFO] Stitching enabled - reconstructing tracklets in {tracks_dir}", "info")
        self._stitch_process = QProcess(self)
        self._stitch_process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._stitch_process.readyReadStandardOutput.connect(
            lambda: self._log(bytes(self._stitch_process.readAllStandardOutput()).decode(errors="replace").rstrip(), "text_dim"))

        def _finish(code, _status):
            if code == 0:
                self._log("[OK] Stitching complete.", "ok")
            else:
                self._log(f"[WARN] Stitching exited with code {code} - raw output is untouched.", "warn")
            self._cleanup_tmp()
            self.runFinished.emit(run_exit_code)

        self._stitch_process.finished.connect(_finish)
        self._stitch_process.errorOccurred.connect(
            lambda err: self._log(f"[ERROR] Stitching QProcess: {err}", "err"))
        args = [str(script), tracks_dir]
        if self._config_path:
            args += ["--config", self._config_path]
        self._stitch_process.start(sys.executable, args)

    def _cleanup_tmp(self):
        # self._config_path is the mkstemp run-config SetupScreen._continue
        # wrote for this run (not the user's own config file) - it was
        # never cleaned up before, leaking one temp YAML per run.
        for tmp in (self._frame_pipe, self._config_path):
            if tmp and Path(tmp).exists():
                try:
                    os.unlink(tmp)
                except OSError:
                    pass


class PreviewWidget(GlassPanel):
    """16:9 live preview with HUD overlay."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._enabled = False
        self._rec = False
        self._fps = 0.0
        self._filename = ""
        self._frame = 0
        self._total = 0
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 10, 10, 10)
        self._video = QLabel()
        self._video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video.setMinimumHeight(180)
        self._video.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        register_style(self._video, lambda w: w.setStyleSheet(
            f"background:#05050C; border-radius:8px; color:{PAL['text_dim'].name()};"))
        self._video.setText("preview disabled (output.show)")
        v.addWidget(self._video, 1)
        self.setMinimumHeight(220)

    def set_enabled(self, on: bool):
        self._enabled = on
        if not on:
            self._video.setText("preview disabled (output.show)")
            self._video.setPixmap(QPixmap())
        else:
            self._video.setText("waiting for first frame…")
        self.update()

    def set_pixmap(self, pix: QPixmap):
        if not self._enabled:
            return
        scaled = pix.scaled(self._video.size(), Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation)
        self._video.setPixmap(scaled)

    def set_rec(self, on):
        if on != self._rec:
            self._rec = on
            self.update()

    def set_fps(self, fps): self._fps = fps; self.update()
    def set_filename(self, name): self._filename = name; self.update()

    def set_frame_info(self, frame, total):
        self._frame, self._total = frame, total
        self.update()

    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        if not self._enabled:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        m = 18
        # REC dot + label
        if self._rec:
            p.setBrush(QBrush(PAL["err"])); p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(m, m, 9, 9))
        p.setPen(QPen(PAL["text_pri"]))
        p.setFont(_mono(9, bold=True))
        p.drawText(QRectF(m + 14, m - 4, 80, 16), Qt.AlignmentFlag.AlignVCenter, "REC")
        # FPS top-right
        p.drawText(QRectF(self.width() - 120, m - 4, 100, 16),
                   Qt.AlignmentFlag.AlignRight, f"{self._fps:.1f} FPS")
        # filename bottom-left, frame counter bottom-right
        p.setPen(QPen(PAL["text_sec"]))
        if self._filename:
            p.drawText(QRectF(m, self.height() - m - 14, self.width() - 2 * m, 16),
                       Qt.AlignmentFlag.AlignLeft, Path(self._filename).name)
        if self._total:
            p.drawText(QRectF(m, self.height() - m - 14, self.width() - 2 * m, 16),
                       Qt.AlignmentFlag.AlignRight, f"f {self._frame} / {self._total}")


def _fmt_time(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class PolytrackApp(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Polytrack")
        self.resize(1240, 820)
        self.setMinimumSize(1040, 700)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header = HeaderBar(self._goto_stage, self._set_theme)
        root.addWidget(self.header)

        self.stack = QStackedWidget()
        self.setup = SetupScreen(self._on_continue)
        self.processing = ProcessingScreen()
        self.validation = ValidationScreen()
        self.stack.addWidget(self.setup)
        self.stack.addWidget(self.processing)
        self.stack.addWidget(self.validation)
        root.addWidget(self.stack, 1)

        self.processing.openValidationRequested.connect(lambda: self._goto_stage(2))
        self.processing.runFinished.connect(self._on_run_finished)
        self.validation.configChangeRequested.connect(self._apply_config_changes)
        self.setup.videoCountChanged.connect(self._on_video_count_changed)

        # Cached here (rather than reached for via self.setup._config)
        # because ValidationScreen needs a config snapshot to prefill its
        # path pickers even before any run has started this session -
        # see SetupScreen.current_config() for that case.
        self._config: dict | None = None
        self._config_path: str | None = None

        # SetupScreen ran its own _autoload() inside __init__(), before the
        # signal connect above existed, so its first emission was missed -
        # pull the count directly once now to cover that startup case.
        self._on_video_count_changed(self.setup.current_video_count())

        self._goto_stage(0)

    def _on_video_count_changed(self, count: int):
        if count <= 0:
            self.header.run_pill.set_tone("text_dim", "● no videos found")
        elif count == 1:
            self.header.run_pill.set_tone("text_dim", "● 1 video detected")
        else:
            self.header.run_pill.set_tone("text_dim", f"● {count} videos detected")

    def closeEvent(self, event):  # noqa: N802
        proc = self.processing._process
        if proc is not None and proc.state() != QProcess.ProcessState.NotRunning:
            resp = QMessageBox.question(
                self, "Processing in progress",
                "A tracking run is still in progress. Stop it and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if resp != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            # Not terminate()/kill(): _stop() sends SIGINT so main.py's
            # handler saves in-progress tracks and finalizes the output
            # video before the process actually exits.
            self.processing._stop()
        event.accept()

    def _goto_stage(self, idx: int):
        if idx == 2:
            self.validation.sync_from_config(self._config or self.setup.current_config())
        self.stack.setCurrentIndex(idx)
        self.header.set_stage(idx)

    def _on_continue(self, config_path: str, config: dict, skip_existing: bool = False,
                      num_workers: int = 1, gpu_ids: str = ""):
        self._config_path = config_path
        self._config = config
        self._goto_stage(1)
        self.header.run_pill.set_tone("warn", "● running")
        self.processing.start_run(config_path, config, skip_existing, num_workers, gpu_ids)

    def _on_run_finished(self, exit_code: int):
        failed = sum(1 for r in self.processing._rows if r.state == "failed")
        if exit_code != 0:
            self.header.run_pill.set_tone("err", "● run failed")
        elif failed:
            self.header.run_pill.set_tone("warn", f"● run complete - {failed} failed")
        else:
            self.header.run_pill.set_tone("ok", "● run complete")

    def _apply_config_changes(self, changes: list):
        self.setup.apply_changes(changes)
        self._goto_stage(0)

    def _set_theme(self, mode: str):
        if uikit.THEME:
            uikit.THEME.set_mode(mode)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Polytrack")
    app.setOrganizationName("Polytrack")

    # Module attribute, not a local rebind: track_theme()/register_style()
    # in uikit.py (and every widget across polytrack_ui.py and
    # src/polytrack/validation/{video,screen}.py that calls them) read uikit.THEME
    # at call-time, so this assignment must land on the module itself -
    # `from uikit import THEME` here would only capture the pre-app None.
    uikit.THEME = ThemeManager(app)
    uikit.THEME.apply()

    window = PolytrackApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
