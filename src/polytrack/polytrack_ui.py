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
        self._sub = QLabel("v5.0")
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

        self.run_pill = StatusPill("● 4 videos detected", tone="text_dim")
        self.run_pill.set_tone("text_dim", "● 4 videos detected")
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


class SetupScreen(BackgroundMixin, QWidget):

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
        self._runtime_lbl = _label("—", size=11, bold=True, tone="yellow")
        rl.addWidget(_eyebrow("Estimated runtime"))
        rl.addWidget(self._runtime_lbl)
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
        save_btn = PolyButton("Save config", variant="ghost", small=True)
        cont_btn = PolyButton("Continue to Processing  →", variant="primary")
        load_btn.clicked.connect(self._open_config)
        new_btn.clicked.connect(self._new_template)
        save_btn.clicked.connect(lambda: self._save_config())
        cont_btn.clicked.connect(self._continue)
        bl.addWidget(load_btn)
        bl.addWidget(new_btn)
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
        return w, v

    def _group(self, layout: QVBoxLayout, title: str):
        layout.addSpacing(8)
        layout.addWidget(_eyebrow(title))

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
        })
        return control

    def _add(self, layout, title, desc, control, path, kind, opts=None, optional=False):
        self._bind(control, path, kind, opts, optional=optional)
        layout.addWidget(form_row(title, desc, control))

    # ---- Section A : Input & Output ----
    def _sec_io(self) -> QWidget:
        w, v = self._section_widget("Input & Output", "Folders, device, video output")

        self._group(v, "Folders")
        src = PathPicker(pick_dir=True)
        self._add(v, "Source folder", "Directory containing input videos", src,
                  ["directories", "source"], "path")
        out = PathPicker(pick_dir=True)
        self._add(v, "Output folder", "Where Polytrack writes results", out,
                  ["directories", "output"], "path")
        # Run option (not part of the YAML config) — controls the CLI flag.
        self._skip_existing = ToggleSwitch()
        v.addWidget(form_row(
            "Skip existing output",
            "Skip videos that already have an output folder (otherwise overwrite)",
            self._skip_existing))

        self._group(v, "Parallelism")
        # Also run options (not part of the YAML config) — main.py's
        # --num-workers/--gpu-ids. Distributes a directory of videos across
        # worker processes instead of one at a time; see main.py's module
        # docstring for why this uses idle GPU capacity well even on a
        # single GPU (FGBG only triggers a DL call on a fraction of frames).
        self._num_workers = Stepper(1, 1, 64, 1, unit="workers")
        v.addWidget(form_row(
            "Parallel workers",
            "Number of videos to process concurrently (1 = sequential, the current default)",
            self._num_workers))
        self._gpu_ids = QLineEdit()
        self._gpu_ids.setFixedHeight(32)
        self._gpu_ids.setPlaceholderText("leave blank for the default device; e.g. 0,1,2,3")
        register_style(self._gpu_ids, _style_field)
        v.addWidget(form_row(
            "GPU IDs",
            "Round-robin workers across these GPUs, e.g. 4 workers across \"0,1\" puts 2 "
            "workers per GPU. Leave blank to use Compute device above for every worker.",
            self._gpu_ids))

        self._group(v, "Source")
        self._add(v, "Compressed video", "Input video is compressed", ToggleSwitch(),
                  ["source", "compressed_video"], "bool")
        self._add(v, "Skip frames", "Process only alternate frames", ToggleSwitch(),
                  ["source", "skip_frames"], "bool")
        self._add(v, "Start frame", "Skip ahead and begin processing at this frame number (1-indexed); 0 starts from the beginning",
                  Stepper(0, 0, 10_000_000, 1, unit="frames"),
                  ["source", "start_frame"], "num")
        self._add(v, "Compute device", "Inference device",
                  Segmented(["auto", "cpu", "cuda:0", "mps"]),
                  ["source", "device"], "seg")
        self._add(v, "Compression info CSV", "Sidecar CSV path, if Compressed video is on",
                  PathPicker(pick_dir=False, file_filter="CSV (*.csv)"),
                  ["source", "compression_info"], "path")

        self._group(v, "Output video")
        res = QWidget(); rh = QHBoxLayout(res); rh.setContentsMargins(0, 0, 0, 0); rh.setSpacing(8)
        sw = Stepper(1920, 16, 16000, 2, unit="px")
        sh = Stepper(1080, 16, 16000, 2, unit="px")
        rh.addWidget(sw); rh.addWidget(_label("×", size=13, tone="text_dim")); rh.addWidget(sh)
        self._bind(sw, ["output", "resolution", 0], "num_index")
        self._bind(sh, ["output", "resolution", 1], "num_index")
        v.addWidget(form_row("Resolution", "Output width × height", res))
        self._add(v, "Codec", "FourCC codec for output video",
                  Segmented(["mp4v", "avc1", "XVID", "MJPG"]), ["output", "codec"], "seg")
        self._add(v, "Save output video", "Write annotated video to disk", ToggleSwitch(True),
                  ["output", "save"], "bool")
        self._add(v, "Show preview", "Display frames during processing", ToggleSwitch(),
                  ["output", "show"], "bool")
        self._add(v, "Save insect snapshots", "Per-insect crops for verification", ToggleSwitch(True),
                  ["output", "save_insect_snapshots"], "bool")
        self._add(v, "Log level", "Console / file logging verbosity",
                  Segmented(["DEBUG", "INFO", "WARNING", "ERROR"], "INFO"), ["output", "log_level"], "seg")
        self._add(v, "Compressed time as filename", "Use compressed-video time as filenames for insect detections",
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
        v.addWidget(form_row("Tracked labels", "Insect classes from the detection model", tags_row))

        self._group(v, "Algorithms")
        self._add(v, "Motion prediction", "Model used to predict the next position",
                  Segmented(["ConstantVelocity", "Kalman", "EKF"]),
                  ["insect_tracking", "prediction_method"], "seg_map_list",
                  {"map": {"ConstantVelocity": "ConstantVelocity",
                           "Kalman": "KalmanFilter", "EKF": "ExtendedKalmanFilter"}})
        self._add(v, "Track assignment", "Detection → track association",
                  Segmented(["Hungarian", "ABP"]),
                  ["insect_tracking", "assignment_method"], "seg_map_list",
                  {"map": {"Hungarian": "HungarianMethod", "ABP": "ABP"}})

        self._group(v, "Detection & tracking")
        self._add(v, "Detection interval", "Frames between full re-detections",
                  Stepper(300, 1, 100000, 10, unit="frames"),
                  ["insect_tracking", "detection_interval"], "num")
        self._add(v, "Min track length", "Discard tracks shorter than this",
                  Stepper(10, 1, 9999, 1, unit="frames"),
                  ["insect_tracking", "min_track_length"], "num")
        self._add(v, "Max occlusions", "Frames an insect may stay hidden",
                  Stepper(60, 0, 9999, 1, unit="frames"),
                  ["insect_tracking", "max_occlusions"], "num")
        self._add(v, "Max occlusions on flower", "Frames an insect may stay hidden while on a flower",
                  Stepper(150, 0, 9999, 1, unit="frames"),
                  ["insect_tracking", "max_occlusions_on_flower"], "num")
        self._add(v, "New-track distance", "Suppress new tracks near existing ones",
                  Stepper(5, 0, 5000, 1, unit="px"),
                  ["insect_tracking", "new_track_distance_thresh"], "num")
        blob = QWidget(); bh = QHBoxLayout(blob); bh.setContentsMargins(0, 0, 0, 0); bh.setSpacing(8)
        bmin = Stepper(5, 0, 100000, 1, unit="px")
        bmax = Stepper(8000, 0, 1000000, 100, unit="px")
        bh.addWidget(bmin); bh.addWidget(_label("→", size=12, tone="text_dim")); bh.addWidget(bmax)
        self._bind(bmin, ["insect_tracking", "min_blob_area"], "num")
        self._bind(bmax, ["insect_tracking", "max_blob_area"], "num")
        v.addWidget(form_row("Blob area range", "Min / max foreground blob size", blob))
        self._add(v, "Jump distance", "Max px an insect moves between frames",
                  Stepper(50, 0, 5000, 1, unit="px"),
                  ["insect_tracking", "jump_distance", 0], "num_index")
        self._add(v, "Boundary extension", "Scale factor to extend the boundary around detected insects",
                  Stepper(2.5, 1.0, 20.0, 0.1, is_float=True, decimals=2),
                  ["insect_tracking", "insect_boundary_extension"], "num")
        self._add(v, "IoU threshold", "IoU threshold for validating insect detections",
                  Stepper(0.0, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  ["insect_tracking", "iou_threshold"], "num")
        self._add(v, "Record YOLO bbox", "Also save normalized YOLO-format bbox columns in the insect CSV",
                  ToggleSwitch(), ["insect_tracking", "record_yolo_bbox"], "bool")

        self._group(v, "Track verification")
        verify_note = _label(
            "A saved track is marked verified once at least this fraction of its detected "
            "frames are DL detections - regardless of whether it started as an FGBG blob or "
            "a DL detection. Below the bar it's \"DL unverified\" (some DL evidence, not enough); "
            "with no DL evidence at all it's \"FGBG only\".", size=10, tone="text_dim")
        verify_note.setWordWrap(True)
        v.addWidget(verify_note)
        self._add(v, "Verified confidence ratio", "Fraction of a track's dl+fgbg evidence that must be DL (confidence >= detection_confidence_floor) for it to count as verified, once it has at least one hit at the full detection_confidence gate",
                  Slider(0.25, 0.0, 1.0, is_float=True, decimals=2,
                         display_fn=lambda v: f"{int(round(v * 100))}%"),
                  ["insect_tracking", "verified_confidence_ratio_threshold"], "num")
        self._add(v, "Stationary verified limit", "Save 100% DL tracks below this displacement as unverified",
                  Stepper(6.0, 0.0, 5000.0, 0.5, is_float=True, decimals=1, unit="px"),
                  ["insect_tracking", "stationary_verified_max_displacement"], "num")
        self._add(v, "Enable TRAIT scoring", "Score every saved track with TRAIT, a trajectory-shape insect classifier (informational only)",
                  ToggleSwitch(), ["insect_tracking", "trait", "enabled"], "bool")
        self._add(v, "TRAIT threshold", "Score >= threshold => \"insect\" (matches TRAIT's own tuned threshold)",
                  Stepper(0.53, 0.0, 1.0, 0.01, is_float=True, decimals=2),
                  ["insect_tracking", "trait", "threshold"], "num")
        trait_model_edit = QLineEdit()
        trait_model_edit.setFixedHeight(32)
        trait_model_edit.setPlaceholderText("leave blank to use the bundled model")
        register_style(trait_model_edit, _style_field)
        self._add(v, "TRAIT model path", "Defaults to the bundled model (models/trait/xgboost_prauc.ubj) if unset",
                  trait_model_edit, ["insect_tracking", "trait", "model_path"], "path",
                  optional=True)

        self._group(v, "Adaptive association gate")
        self._add(v, "Missing rescue scale", "Multiplier for the relaxed second-pass association on missing tracks",
                  Stepper(1.5, 0.1, 20.0, 0.1, is_float=True, decimals=2),
                  ["insect_tracking", "missing_jump_scale"], "num")
        self._add(v, "Speed multiplier", "Widens the gate per px/frame of a track's recent speed",
                  Stepper(2.0, 0.0, 10.0, 0.1, is_float=True, decimals=2),
                  ["insect_tracking", "gate_speed_multiplier"], "num")
        self._add(v, "Missing-frame growth", "Gate widens by this much per consecutive missed frame",
                  Stepper(5.0, 0.0, 100.0, 1.0, is_float=True, decimals=1, unit="px"),
                  ["insect_tracking", "gate_missing_growth_px"], "num")
        self._add(v, "Growth cap", "Missing-frame growth stops increasing beyond this many frames",
                  Stepper(10, 0, 1000, 1, unit="frames"),
                  ["insect_tracking", "gate_missing_growth_cap_frames"], "num")
        self._add(v, "Gate ceiling", "Adaptive gate can never exceed this multiple of jump distance",
                  Stepper(3.0, 1.0, 20.0, 0.5, is_float=True, decimals=2),
                  ["insect_tracking", "gate_max_multiplier"], "num")
        self._add(v, "DL rescue requires species match",
                  "When a missing track is rescued by a DL detection at the relaxed gate, "
                  "require the detection's class to match the track's own species",
                  ToggleSwitch(True), ["insect_tracking", "dl_rescue_require_species_match"], "bool", optional=True)
        missing_scale_edit = QLineEdit()
        missing_scale_edit.setFixedHeight(32)
        missing_scale_edit.setPlaceholderText("leave blank to use Missing rescue scale for every class")
        register_style(missing_scale_edit, _style_field)
        self._add(v, "Missing rescue scale by class",
                  "Optional per-class override of Missing rescue scale above, comma-separated "
                  "in the same order as Tracked labels (e.g. a fast-flying species can get a "
                  "wider rescue gate than the rest without loosening it globally)",
                  missing_scale_edit, ["insect_tracking", "missing_jump_scale_by_class"],
                  "num_csv_list", optional=True)

        self._group(v, "New-track persistence")
        self._add(v, "DL hits required", "Consecutive sightings before a DL-detected candidate becomes a track",
                  Stepper(1, 1, 20, 1, unit="hits"),
                  ["insect_tracking", "new_track_min_hits_dl"], "num")
        self._add(v, "FGBG hits required", "Consecutive sightings before an FGBG-only candidate becomes a track",
                  Stepper(2, 1, 20, 1, unit="hits"),
                  ["insect_tracking", "new_track_min_hits_fgbg"], "num")
        self._add(v, "Activity hit growth", "Extra hits required per unit of scene activity above calm",
                  Stepper(3.0, 0.0, 20.0, 0.5, is_float=True, decimals=2),
                  ["insect_tracking", "new_track_activity_hit_growth"], "num")
        self._add(v, "Pending expiry", "Drop a candidate not re-matched within this many frames",
                  Stepper(5, 1, 1000, 1, unit="frames"),
                  ["insect_tracking", "new_track_pending_expiry_frames"], "num")
        self._add(v, "Pending match distance",
                  "Distance to match a new detection to a pending candidate. Leave "
                  "unset to default to Jump distance (DL) above - a much wider gate "
                  "than this widget's own display value, tuned for a real insect's "
                  "actual speed rather than for suppressing near-duplicate candidates.",
                  Stepper(5, 0, 5000, 1, unit="px"),
                  ["insect_tracking", "new_track_pending_match_distance"], "num",
                  optional=True)
        self._add(v, "Pending speed multiplier",
                  "Further widens the pending-match gate by a candidate's own observed "
                  "speed between hits, so a fast-moving candidate keeps matching its own "
                  "pending entry instead of spawning duplicates",
                  Stepper(2.0, 0.0, 20.0, 0.1, is_float=True, decimals=2),
                  ["insect_tracking", "new_track_pending_speed_multiplier"], "num")
        self._add(v, "Pending max age",
                  "Optional hard cap (frames since first sighting) on how long a pending "
                  "candidate may keep accumulating hits before it expires outright",
                  Stepper(60, 1, 100000, 1, unit="frames"),
                  ["insect_tracking", "new_track_pending_max_age_frames"], "num",
                  optional=True)
        self._add(v, "Allow FGBG new tracks",
                  "Whether an FGBG-only sighting (no DL evidence at all) may start a new "
                  "pending candidate",
                  ToggleSwitch(True), ["insect_tracking", "allow_fgbg_new_tracks"], "bool", optional=True)

        self._group(v, "Kalman filter (advanced)")
        kalman_note = _label("Only used when Motion prediction above is set to Kalman or EKF.", size=10, tone="text_dim")
        v.addWidget(kalman_note)
        self._add(v, "Initial covariance", "Starting position uncertainty for a new filter",
                  Stepper(1000.0, 1.0, 100000.0, 100.0, is_float=True, decimals=1),
                  ["insect_tracking", "kalman_initial_covariance"], "num", optional=True)
        self._add(v, "Process noise", "How much the filter trusts its own motion model",
                  Stepper(0.1, 0.0, 100.0, 0.01, is_float=True, decimals=3),
                  ["insect_tracking", "kalman_process_noise"], "num", optional=True)
        self._add(v, "Observation noise", "How much the filter trusts each new detection",
                  Stepper(30.0, 0.0, 1000.0, 1.0, is_float=True, decimals=2),
                  ["insect_tracking", "kalman_observation_noise"], "num", optional=True)

        self._group(v, "Edge / compressed video (advanced)")
        self._add(v, "Compressed time jump", "Time jump after which edge insects are re-evaluated (compressed video)",
                  Stepper(100, 0, 1000000, 10, unit="frames"),
                  ["insect_tracking", "compressed_video_time_jump"], "num")
        self._add(v, "Edge pixels", "Pixels from the frame edge considered a border case",
                  Stepper(40, 0, 5000, 1, unit="px"),
                  ["insect_tracking", "edge_analysis", "edge_pixels"], "num")
        self._add(v, "Max edge occlusions", "Max occlusion frames near the frame edge",
                  Stepper(32, 0, 9999, 1, unit="frames"),
                  ["insect_tracking", "edge_analysis", "max_edge_occlusions"], "num")
        self._add(v, "Continuous edge analysis", "Enable continuous analysis of edge insects",
                  ToggleSwitch(), ["insect_tracking", "edge_analysis", "continious_analysis"], "bool")
        self._add(v, "Edge compressed time jump", "Time jump for edge re-evaluation, compressed-video variant",
                  Stepper(100, 0, 1000000, 10, unit="frames"),
                  ["insect_tracking", "edge_analysis", "compressed_video_time_jump"], "num")

        self._group(v, "Spatial filtering — include zone")
        self._add(v, "Restrict tracking to a region", "x1, y1 → x2, y2 in source pixels",
                  ToggleSwitch(), ["insect_tracking", "spatial_filtering", "use_include_zone"], "bool")
        inc_zone = QWidget(); iz = QHBoxLayout(inc_zone); iz.setContentsMargins(0, 0, 0, 0); iz.setSpacing(6)
        for i, lbl in enumerate(("x1", "y1", "x2", "y2")):
            st = Stepper(0, 0, 100000, 1, unit="px")
            self._bind(st, ["insect_tracking", "spatial_filtering", "include_zone_coord", i], "num_index")
            iz.addWidget(_label(lbl, size=10, tone="text_dim")); iz.addWidget(st)
        v.addWidget(form_row("Include zone", "Only track insects inside this box", inc_zone))
        self._zone_label = _label("—", size=11, tone="text_dim")
        zrow = QWidget(); zl = QHBoxLayout(zrow); zl.setContentsMargins(0, 0, 0, 0)
        zl.addStretch(); zl.addWidget(self._zone_label)
        v.addWidget(zrow)

        self._group(v, "Spatial filtering — exclude zone (advanced)")
        self._add(v, "Exclude a region", "Ignore insects inside this box",
                  ToggleSwitch(), ["insect_tracking", "spatial_filtering", "use_exclude_zone"], "bool")
        exc_zone = QWidget(); ez = QHBoxLayout(exc_zone); ez.setContentsMargins(0, 0, 0, 0); ez.setSpacing(6)
        for i, lbl in enumerate(("x1", "y1", "x2", "y2")):
            st = Stepper(0, 0, 100000, 1, unit="px")
            self._bind(st, ["insect_tracking", "spatial_filtering", "exclude_zone_coord", i], "num_index")
            ez.addWidget(_label(lbl, size=10, tone="text_dim")); ez.addWidget(st)
        v.addWidget(form_row("Exclude zone", "x1, y1 → x2, y2 in source pixels", exc_zone))
        v.addStretch()
        return w

    # ---- Section C : Detection Models ----
    def _sec_models(self) -> QWidget:
        w, v = self._section_widget("Detection Models", "YOLO/RF-DETR + foreground segmentation")
        dlp = ["insect_tracking", "detector_properties", "dl_detection"]

        self._group(v, "Primary detector")
        self._add(v, "Model file", "Path to the primary model weights (.pt/.onnx/.engine for YOLO, .pth for RF-DETR)",
                  PathPicker(pick_dir=False, file_filter="Model (*.pt *.onnx *.engine *.pth)"),
                  dlp + ["model"], "path")
        self._add(v, "Architecture", "Detection backend - Auto infers it from the model file's extension",
                  Segmented(["auto", "yolo", "rfdetr"]),
                  dlp + ["architecture"], "seg")
        self._add(v, "Detection confidence", "Minimum confidence for valid detections",
                  Stepper(0.2, 0.0, 1.0, 0.05, is_float=True, decimals=3),
                  dlp + ["detection_confidence"], "num_list")
        self._add(v, "Confidence floor", "Inference floor below which detections are dropped",
                  Stepper(0.001, 0.0, 1.0, 0.001, is_float=True, decimals=3),
                  dlp + ["detection_confidence_floor"], "num_list")
        self._add(v, "Image size", "Inference image width",
                  Stepper(1024, 64, 8192, 32, unit="px"),
                  dlp + ["image_size", 0], "num_index")
        self._add(v, "Use FP16", "Half-precision inference on CUDA GPUs",
                  ToggleSwitch(), dlp + ["use_fp16"], "bool")
        self._add(v, "Optimize for inference", "RF-DETR only: trace/compile the model once at load for faster inference. Ignored on the YOLO backend",
                  ToggleSwitch(), dlp + ["optimize_for_inference"], "bool")
        rfdetr_variant_edit = QLineEdit()
        rfdetr_variant_edit.setFixedHeight(32)
        rfdetr_variant_edit.setPlaceholderText("leave blank unless loading fails")
        register_style(rfdetr_variant_edit, _style_field)
        self._add(v, "RF-DETR variant", "nano/small/medium/base/large - only needed if this checkpoint's own metadata doesn't already say (loading fails with \"Could not infer model class\")",
                  rfdetr_variant_edit, dlp + ["rfdetr_variant"], "path", optional=True)
        self._add(v, "NMS IoU threshold", "Ultralytics only - RF-DETR ignores this",
                  Stepper(0.0, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  dlp + ["iou_threshold"], "num")
        self._add(v, "Class ID offset",
                  "Some checkpoints (e.g. Roboflow-exported COCO) come out with every real "
                  "detection shifted one class id above what Tracked class IDs expects. "
                  "Set to 1 to compensate.",
                  Stepper(0, 0, 100, 1), dlp + ["class_id_offset"], "num", optional=True)

        self._group(v, "Secondary verification")
        svp = ["insect_tracking", "detector_properties", "secondary_verification"]
        self._add(v, "Enable", "Validate new detections with a 2nd model", ToggleSwitch(),
                  ["insect_tracking", "detectors_secondary_verification"], "detector_toggle")
        self._add(v, "Model file", "Path to the secondary model weights (.pt/.onnx/.engine for YOLO, .pth for RF-DETR)",
                  PathPicker(pick_dir=False, file_filter="Model (*.pt *.onnx *.engine *.pth)"),
                  svp + ["model"], "path")
        self._add(v, "Architecture", "Detection backend - Auto infers it from the model file's extension",
                  Segmented(["auto", "yolo", "rfdetr"]),
                  svp + ["architecture"], "seg")
        self._add(v, "Detection confidence", "Confidence for the primary class",
                  Stepper(0.5, 0.0, 1.0, 0.05, is_float=True, decimals=3),
                  svp + ["detection_confidence"], "num_list")
        sec_rfdetr_variant_edit = QLineEdit()
        sec_rfdetr_variant_edit.setFixedHeight(32)
        sec_rfdetr_variant_edit.setPlaceholderText("leave blank unless loading fails")
        register_style(sec_rfdetr_variant_edit, _style_field)
        self._add(v, "RF-DETR variant", "nano/small/medium/base/large - only needed if this checkpoint's own metadata doesn't already say (loading fails with \"Could not infer model class\")",
                  sec_rfdetr_variant_edit, svp + ["rfdetr_variant"], "path", optional=True)
        self._add(v, "Black pixel threshold", "Fraction of black pixels in a crop above which it's rejected",
                  Stepper(0.5, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  svp + ["black_pixel_threshold"], "num")
        sec_img = QWidget(); sih = QHBoxLayout(sec_img); sih.setContentsMargins(0, 0, 0, 0); sih.setSpacing(8)
        siw = Stepper(640, 64, 8192, 32, unit="px")
        sih_ = Stepper(640, 64, 8192, 32, unit="px")
        sih.addWidget(siw); sih.addWidget(_label("×", size=13, tone="text_dim")); sih.addWidget(sih_)
        self._bind(siw, svp + ["image_size", 0], "num_index")
        self._bind(sih_, svp + ["image_size", 1], "num_index")
        v.addWidget(form_row("Image size", "Inference width × height", sec_img))
        self._add(v, "Class ID offset", "See the primary detector's Class ID offset note",
                  Stepper(0, 0, 100, 1), svp + ["class_id_offset"], "num", optional=True)

        self._group(v, "Foreground segmentation")
        fgp = ["insect_tracking", "detector_properties", "fgbg_detection"]
        self._add(v, "Method", "Background / foreground model",
                  Segmented(["MOG2", "FrameDifference"]), fgp + ["model"], "seg_list")
        self._add(v, "Movement threshold", "Intensity threshold for motion",
                  Stepper(80, 0, 255, 1), fgp + ["movement_threshold"], "num")
        self._add(v, "Dilate kernel size", "Kernel size for blob dilation",
                  Stepper(4, 0, 64, 1, unit="px"), fgp + ["dilate_kernel_size"], "num")
        self._add(v, "Warmup frames", "MOG2 background warmup",
                  Stepper(5, 0, 1000, 1, unit="frames"), fgp + ["warmup_frames"], "num")
        self._add(v, "Downscale factor", "Downscale the frame before FGBG (1 = no downscale)",
                  Stepper(1, 1, 32, 1), fgp + ["downscale_factor"], "num")
        self._add(v, "Detect shadows",
                  "MOG2 shadow detection. Only meaningful if Movement threshold >= 127 - "
                  "below that, shadow pixels already pass as foreground either way",
                  ToggleSwitch(), fgp + ["detect_shadows"], "bool")
        self._add(v, "Show FGBG debug window", "Display the raw FGBG mask during processing",
                  ToggleSwitch(), fgp + ["show"], "bool")
        self._add(v, "Clean detections",
                  "Remove FGBG blobs that closely track a previous-frame blob's position/area "
                  "(likely static noise, not an insect)",
                  ToggleSwitch(), fgp + ["clean_detections"], "bool")
        self._add(v, "Clean distance threshold", "Max centroid drift (px) still counted as the same static blob",
                  Stepper(3.0, 0.0, 1000.0, 0.5, is_float=True, decimals=1, unit="px"),
                  fgp + ["clean_distance_thresh"], "num")
        self._add(v, "Clean area ratio threshold", "Max relative area change still counted as the same static blob",
                  Stepper(0.25, 0.0, 5.0, 0.05, is_float=True, decimals=2),
                  fgp + ["clean_area_ratio_thresh"], "num")
        self._add(v, "Max FGBG candidates",
                  "Above this count, thin gracefully rather than discarding every FGBG "
                  "detection for the frame",
                  Stepper(500, 1, 100000, 10), fgp + ["max_fgbg_candidates"], "num")

        self._group(v, "Wind robustness (adaptive)")
        wind_note = _label("Reuses the foreground mask to detect gusts and thin candidates gracefully instead of dropping every FGBG detection.", size=10, tone="text_dim")
        wind_note.setWordWrap(True)
        v.addWidget(wind_note)
        self._add(v, "Baseline adaptation rate", "How quickly the 'normal' scene-activity baseline adapts",
                  Stepper(0.05, 0.001, 1.0, 0.01, is_float=True, decimals=3),
                  fgp + ["activity_ema_alpha"], "num")
        self._add(v, "Activity gain", "Converts activity above baseline into a gate/hit-count multiplier",
                  Stepper(40.0, 0.0, 1000.0, 1.0, is_float=True, decimals=1),
                  fgp + ["activity_gain"], "num")
        self._add(v, "Activity scale ceiling", "Maximum multiplier applied during a gust",
                  Stepper(4.0, 1.0, 20.0, 0.5, is_float=True, decimals=2),
                  fgp + ["activity_scale_cap"], "num")
        self._add(v, "Thinning growth", "Per-step area-threshold growth when thinning excess candidates",
                  Stepper(1.5, 1.01, 5.0, 0.1, is_float=True, decimals=2),
                  fgp + ["candidate_thin_growth"], "num")
        self._add(v, "Thinning max steps", "Max thinning steps before keeping only the largest candidates",
                  Stepper(5, 1, 50, 1),
                  fgp + ["candidate_thin_max_steps"], "num")

        self._group(v, "Wind mode (YOLO-first, confident FGBG fallback)")
        wind_mode_note = _label(
            "When a frame's FGBG blobs look like wind-blown foliage - either scene-wide sway "
            "(blobs spread across the frame) or a localized clump (many blobs packed densely "
            "into one area, e.g. a single rustling bush) - YOLO gets first look at every "
            "tracked insect that frame. A track YOLO misses can still be rescued by FGBG, but "
            "only if the match lands very close to where the track was predicted to be - "
            "loose/ambiguous FGBG matches are dropped instead of creating spurious tracks.",
            size=10, tone="text_dim")
        wind_mode_note.setWordWrap(True)
        v.addWidget(wind_mode_note)
        self._add(v, "Enable wind mode", "Give YOLO first look on a high-clutter frame, with a confidence-gated FGBG fallback",
                  ToggleSwitch(), fgp + ["wind_yolo_only"], "bool")
        self._add(v, "Wind sensitivity (scene-wide)", "Higher = calls it wind sooner (blobs need to cover less of the frame); lower = requires blobs spread very widely first",
                  Slider(0.2, 0.05, 0.95, is_float=True, decimals=2, invert=True,
                         display_fn=lambda v: f"{100 - int(round(v * 100))}%"),
                  fgp + ["wind_min_cell_fraction"], "num")
        self._add(v, "Wind sensitivity (local clump)", "Higher = calls it wind sooner (fewer blobs need to pack into one area); lower = requires a denser clump first",
                  Slider(6, 2, 30, is_float=False, invert=True,
                         display_fn=lambda v: f"{100 - int(round((v - 2) / 28 * 100))}%"),
                  fgp + ["wind_cluster_blob_threshold"], "num")
        self._add(v, "FGBG rescue leniency", "How close an FGBG blob must land to a YOLO-missed track's predicted position to trust it as a rescue, as a fraction of the normal FGBG jump gate. Higher = more tracks rescued but more risk of trusting wind noise; lower = stricter, more likely to lose the track instead",
                  Slider(0.5, 0.1, 1.0, is_float=True, decimals=2,
                         display_fn=lambda v: f"{int(round(v * 100))}%"),
                  fgp + ["wind_fallback_gate_scale"], "num")
        self._add(v, "Excess blob margin", "Wind requires FGBG blob count to exceed tracked insects by more than this",
                  Stepper(5, 0, 500, 1), fgp + ["wind_excess_blob_margin"], "num")
        self._add(v, "Dispersion grid size", "Frame is split into an NxN grid to measure how spread out/dense blobs are",
                  Stepper(8, 2, 32, 1), fgp + ["wind_dispersion_grid"], "num")

        v.addStretch()
        return w

    # ---- Section D : Flower Tracking ----
    def _sec_flower(self) -> QWidget:
        w, v = self._section_widget("Flower Tracking", "Pollination targets & shading")
        fdp = ["flower_tracking", "detector_properties"]

        self._group(v, "Tracking")
        self._add(v, "Track flowers", "Enable flower detection & shading",
                  ToggleSwitch(), ["flower_tracking", "track"], "bool")
        flower_tags_row = QWidget(); ftr = QHBoxLayout(flower_tags_row); ftr.setContentsMargins(0, 0, 0, 0); ftr.setSpacing(8)
        self._flower_tags_label = StatusPill("flower · class 0", tone="yellow")
        edit_flower_tags = PolyButton("Edit", variant="ghost", small=True)
        edit_flower_tags.clicked.connect(self._edit_flower_tags)
        ftr.addWidget(self._flower_tags_label); ftr.addWidget(edit_flower_tags)
        v.addWidget(form_row("Flower species", "One or more flower classes from the detection model - each gets its own colour in the output video once more than one is set", flower_tags_row))
        self._add(v, "Position source", "detection = trained model, annotation = manual YOLO-format .txt files",
                  Segmented(["detection", "annotation"]), ["flower_tracking", "position_source"], "seg")
        self._add(v, "Annotation directory", "Folder of YOLO-format .txt files (used when position source is annotation)",
                  PathPicker(pick_dir=True), ["flower_tracking", "annotation_directory"], "path")
        self._add(v, "Model file", "Path to the flower detection model (.pt/.onnx/.engine for YOLO, .pth for RF-DETR)",
                  PathPicker(pick_dir=False, file_filter="Model (*.pt *.onnx *.engine *.pth)"),
                  fdp + ["model"], "path")
        self._add(v, "Architecture", "Detection backend - Auto infers it from the model file's extension",
                  Segmented(["auto", "yolo", "rfdetr"]),
                  fdp + ["architecture"], "seg")
        flower_rfdetr_variant_edit = QLineEdit()
        flower_rfdetr_variant_edit.setFixedHeight(32)
        flower_rfdetr_variant_edit.setPlaceholderText("leave blank unless loading fails")
        register_style(flower_rfdetr_variant_edit, _style_field)
        self._add(v, "RF-DETR variant", "nano/small/medium/base/large - only needed if this checkpoint's own metadata doesn't already say (loading fails with \"Could not infer model class\")",
                  flower_rfdetr_variant_edit, fdp + ["rfdetr_variant"], "path", optional=True)
        self._add(v, "Class ID offset", "See the insect primary detector's Class ID offset note",
                  Stepper(0, 0, 100, 1), fdp + ["class_id_offset"], "num", optional=True)
        self._add(v, "Detection confidence", "Minimum confidence for valid detections",
                  Stepper(0.1, 0.0, 1.0, 0.05, is_float=True, decimals=3),
                  fdp + ["detection_confidence"], "num")
        self._add(v, "Detection interval", "Frames between flower detection updates",
                  Stepper(4000, 1, 1000000, 100, unit="frames"),
                  ["flower_tracking", "detection_interval"], "num")
        flower_img = QWidget(); fih = QHBoxLayout(flower_img); fih.setContentsMargins(0, 0, 0, 0); fih.setSpacing(8)
        fiw = Stepper(1024, 64, 8192, 32, unit="px")
        fih_ = Stepper(1024, 64, 8192, 32, unit="px")
        fih.addWidget(fiw); fih.addWidget(_label("×", size=13, tone="text_dim")); fih.addWidget(fih_)
        self._bind(fiw, fdp + ["image_size", 0], "num_index")
        self._bind(fih_, fdp + ["image_size", 1], "num_index")
        v.addWidget(form_row("Image size", "Inference width × height", flower_img))
        self._add(v, "Use FP16", "Half-precision inference on CUDA-capable GPUs",
                  ToggleSwitch(), fdp + ["use_fp16"], "bool")
        self._add(v, "NMS IoU threshold",
                  "Ultralytics only - RF-DETR ignores this for inference (same-class box "
                  "merging still runs on either backend's output)",
                  Stepper(0.95, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  fdp + ["iou_threshold"], "num")
        self._add(v, "Optimize for inference", "RF-DETR only: trace/compile the model once at load",
                  ToggleSwitch(), fdp + ["optimize_for_inference"], "bool")
        self._add(v, "Prediction method", "Algorithm for predicting flower position between detections",
                  Segmented(["ConstantVelocity"]), ["flower_tracking", "prediction_method"], "seg")

        self._group(v, "Position smoothing")
        smoothing_note = _label("Flowers can drift between re-detections (wind, sun tracking); a time-adaptive smoother is used instead of the raw last detection.", size=10, tone="text_dim")
        smoothing_note.setWordWrap(True)
        v.addWidget(smoothing_note)
        self._add(v, "Smoothing half-life", "Time for a new detection to close half the gap to the smoothed position",
                  Stepper(60.0, 0.0, 3600.0, 5.0, is_float=True, decimals=1, unit="s"),
                  ["flower_tracking", "flower_smoothing_half_life_seconds"], "num")
        self._add(v, "Match distance floor", "Minimum association gate for a flower with no recorded radius yet",
                  Stepper(40.0, 0.0, 5000.0, 5.0, is_float=True, decimals=1, unit="px"),
                  ["flower_tracking", "match_distance"], "num")
        self._add(v, "Match radius scale", "Association gate grows with a flower's own last-known radius",
                  Stepper(2.0, 0.0, 20.0, 0.1, is_float=True, decimals=2),
                  ["flower_tracking", "match_radius_scale"], "num")

        self._group(v, "Visit detection")
        visit_note = _label("A visit is confirmed after the open dwell and only ends after the close dwell, so jitter can't create or fragment visits.", size=10, tone="text_dim")
        visit_note.setWordWrap(True)
        v.addWidget(visit_note)
        self._add(v, "Visit open dwell", "Time inside a flower's radius required to confirm a visit",
                  Stepper(0.3, 0.0, 60.0, 0.1, is_float=True, decimals=2, unit="s"),
                  ["flower_tracking", "visit_dwell_open_seconds"], "num")
        self._add(v, "Visit close dwell", "Time outside a flower's radius required to end a visit",
                  Stepper(0.5, 0.0, 60.0, 0.1, is_float=True, decimals=2, unit="s"),
                  ["flower_tracking", "visit_dwell_close_seconds"], "num")

        self._group(v, "Shading")
        self._add(v, "Output shape", "How flower areas are shaded",
                  Segmented(["Circle", "Box"]), ["flower_tracking", "output_shape"], "seg")
        self._add(v, "Border extension", "Scale factor to extend flower boundaries",
                  Stepper(2.5, 0.1, 20.0, 0.1, is_float=True, decimals=2),
                  ["flower_tracking", "border_extension"], "num")
        self._add(v, "Mark insects on flower", "Mark insect positions inside flower radius",
                  ToggleSwitch(True), ["flower_tracking", "mark_insects_on_flower"], "bool")
        self._add(v, "Show border extension", "Draw the extended border (not just the flower's own radius) in the output video",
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
        self._add(v, "Stitching enabled", "Automatically run tools/stitch_tracks.py after a successful run (desktop UI only - the CLI/headless path never reads this)",
                  ToggleSwitch(), ["stitching", "enabled"], "bool")
        self._add(v, "Max gap frames", "Longest tracklet-to-tracklet gap worth even considering",
                  Stepper(60, 1, 100000, 1, unit="frames"), ["stitching", "max_gap_frames"], "num")
        self._add(v, "Jump distance", "Base association distance (px, gap of 0 frames)",
                  Stepper(35.0, 0.0, 5000.0, 1.0, is_float=True, decimals=1, unit="px"),
                  ["stitching", "jump_distance"], "num")
        self._add(v, "Species strict", "Forbid linking two DL-confirmed tracklets of different species",
                  ToggleSwitch(True), ["stitching", "species_strict"], "bool")

        self._group(v, "Adaptive gate")
        self._add(v, "Speed multiplier", "Gate growth per px/frame of a tracklet's own exit speed",
                  Stepper(2.0, 0.0, 20.0, 0.1, is_float=True, decimals=2),
                  ["stitching", "gate_speed_multiplier"], "num")
        self._add(v, "Missing-frame growth", "Gate growth per frame of the gap being bridged",
                  Stepper(5.0, 0.0, 200.0, 1.0, is_float=True, decimals=1, unit="px"),
                  ["stitching", "gate_missing_growth_px"], "num")
        self._add(v, "Growth cap", "Gap-length contribution to the gate stops growing beyond this",
                  Stepper(10, 0, 1000, 1, unit="frames"),
                  ["stitching", "gate_missing_growth_cap_frames"], "num")
        self._add(v, "Gate ceiling", "Hard ceiling on the gate, as a multiple of jump distance",
                  Stepper(3.0, 1.0, 20.0, 0.5, is_float=True, decimals=2),
                  ["stitching", "gate_max_multiplier"], "num")

        self._group(v, "Plausibility ranking")
        self._add(v, "Heading hard cutoff", "Hard reject beyond this angle between a tracklet's exit heading and the candidate link",
                  Stepper(150.0, 0.0, 180.0, 5.0, is_float=True, decimals=1, unit="deg"),
                  ["stitching", "heading_max_deg"], "num")
        self._add(v, "Heading cost weight", "Soft per-degree cost weight - the main plausibility ranking signal",
                  Stepper(2.0, 0.0, 50.0, 0.5, is_float=True, decimals=2),
                  ["stitching", "w_heading"], "num")
        self._add(v, "Appearance cost weight", "Extra cost weight for an optional appearance/crop-similarity term",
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
                    ctrl.setText(str(val) if val else "")
                elif kind == "num_csv_list":
                    ctrl.setText(", ".join(str(x) for x in val) if isinstance(val, list) else "")
                elif kind == "detector_toggle":
                    dets = get_path(cfg, ["insect_tracking", "detectors"]) or []
                    ctrl.setChecked("secondary_verification" in dets)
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
                    dets = get_path(cfg, ["insect_tracking", "detectors"])
                    if not isinstance(dets, list):
                        dets = []
                    has = "secondary_verification" in dets
                    if ctrl.isChecked() and not has:
                        dets.append("secondary_verification")
                    elif not ctrl.isChecked() and has:
                        dets = [d for d in dets if d != "secondary_verification"]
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
        return path

    def _new_template(self):
        cfg_dir = Path(__file__).resolve().parents[2] / "config"
        src = next((cfg_dir / "sites").glob("*.yaml"), None) if (cfg_dir / "sites").exists() else None
        if src is None and (cfg_dir / "example.yaml").exists():
            src = cfg_dir / "example.yaml"
        if src is None and (cfg_dir / "default.yaml").exists():
            src = cfg_dir / "default.yaml"
        dest, _ = QFileDialog.getSaveFileName(
            self, "New config template", str(cfg_dir / "sites"), "YAML files (*.yaml *.yml)")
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

    def _continue(self):
        if not self._refresh_validity():
            QMessageBox.warning(self, "Invalid config", "Config is missing required sections.")
            return
        errors = self._collect()
        if errors:
            QMessageBox.warning(self, "Invalid config", "Some fields could not be read:\n" + "\n".join(errors[:8]))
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
    """Small status dot.  state: done / running / queued."""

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
        col = {"done": PAL["ok"], "running": PAL["yellow"], "queued": PAL["text_dim"]}[self.state]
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
        else:
            self.setStyleSheet("background:transparent; border-radius:9px;")

    def set_state(self, state):
        self.state = state
        self.dot.set_state(state)
        self._restyle()

    def set_ratio(self, ratio: float):
        self.bar.setValue(int(max(0.0, min(1.0, ratio)) * 1000))
        self.pct_lbl.setText(f"{ratio * 100:.0f}%")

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
    _RE_ACTIVE = re.compile(r"(\d+)\s+active tracks")
    _RE_SAVED = re.compile(r"(\d+)\s+saved tracks")
    _RE_FLOWERS = re.compile(r"(\d+)\s+flowers")
    _RE_FPS = re.compile(r"Processing FPS:\s*([\d.]+)")
    _RE_FRAMES = re.compile(r"(\d+)/(\d+)\s+frames")
    _RE_COMPLETED = re.compile(r"Completed\s+(\d+)/(\d+)\s+videos")
    _RE_FINISHED = re.compile(r"Tracking finished for\s+(.+?)\s*\|")
    _RE_SKIP = re.compile(r"Skipping\s+(.+?)\s+\(output directory exists\)")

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
        self._done_count = 0
        self._cur_index = 0
        self._cur_ratio = 0.0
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
        self.card_cur = StatCard("0 / 0", "Current video")
        self.card_fps = StatCard("—", "Throughput  fps")
        self.card_tracks = StatCard("0", "Insect tracks")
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
        self.log_chip = StatusPill("log_level INFO", tone="info")
        ch.addWidget(self.log_chip)
        cl.addLayout(ch)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setFont(_mono(10))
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
            self.job_sub.setText(f"video {max(1, self._cur_index)} of {self._total} · {_fmt_time(elapsed)} elapsed")

    # ---- run lifecycle ----
    def start_run(self, config_path: str, config: dict, skip_existing: bool = False,
                   num_workers: int = 1, gpu_ids: str = ""):
        self._config_path = config_path
        self._config = config
        self._show_preview = bool(get_path(config, ["output", "show"]))
        self.review_btn.setEnabled(bool(get_path(config, ["directories", "output"])))
        self.console.clear()
        self._build_queue()
        self._done_count = 0
        self._cur_index = 0
        self._cur_ratio = 0.0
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
        if num_workers and num_workers > 1:
            args += ["--num-workers", str(num_workers)]
            if gpu_ids.strip():
                args += ["--gpu-ids", gpu_ids.strip()]

        self._preview.set_enabled(self._show_preview)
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
        if self._total:
            self._set_running(0)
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
        self._cur_index = idx + 1
        for i, r in enumerate(self._rows):
            if i < idx:
                if r.state != "done":
                    r.set_state("done"); r.set_ratio(1.0)
            elif i == idx:
                r.set_state("running")
                r.set_sub("tracking · 0 tracks")
            else:
                r.set_state("queued")
        self.card_cur.set_value(f"{self._cur_index} / {self._total}")

    def _on_stdout(self):
        if not self._process:
            return
        raw = bytes(self._process.readAll()).decode("utf-8", errors="replace")
        for line in re.split(r"[\r\n]+", raw):
            line = line.strip()
            if not line:
                continue
            self._parse(line)
            self._log_line(line)

    def _parse(self, line: str):
        msk = self._RE_SKIP.search(line)
        if msk:
            stem = msk.group(1).strip()
            for r in self._rows:
                if Path(r.name).stem == stem and r.state != "done":
                    idx = self._rows.index(r)
                    r.set_state("done"); r.set_ratio(1.0); r.set_sub("skipped · output exists")
                    self._done_count = max(self._done_count, idx + 1)
                    if idx + 1 < len(self._rows):
                        self._set_running(idx + 1)
                    break
            self._cur_ratio = 0.0
            self._update_whole()
            return

        m = self._RE_FINISHED.search(line)
        if m:
            row = self._row_by_name(m.group(1))
            if row:
                idx = self._rows.index(row)
                row.set_state("done"); row.set_ratio(1.0)
                row.set_sub(f"done · {row.tracks} tracks")
                self._done_count = max(self._done_count, idx + 1)
                if idx + 1 < len(self._rows):
                    self._set_running(idx + 1)
            self._cur_ratio = 0.0
            self._update_whole()
            return

        mc = self._RE_COMPLETED.search(line)
        if mc:
            self._done_count = int(mc.group(1))
            self._update_whole()
            return

        # per-frame progress line begins with the video name
        head = re.match(r"^(\S.*?)\s+\[", line)
        if head:
            row = self._row_by_name(head.group(1))
            if row and row.state != "done":
                idx = self._rows.index(row)
                if row.state != "running":
                    self._set_running(idx)
                mp = self._RE_PCT.search(line)
                if mp:
                    self._cur_ratio = float(mp.group(1)) / 100.0
                    row.set_ratio(self._cur_ratio)
                ms = self._RE_SAVED.search(line)
                ma = self._RE_ACTIVE.search(line)
                if ms:
                    row.tracks = int(ms.group(1))
                    self.card_tracks.set_value(str(row.tracks))
                    row.set_sub(f"tracking · {row.tracks} tracks")
                if ma:
                    self.card_tracks.set_value(ma.group(1))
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
        if not self._total:
            return 0.0
        return min(1.0, (self._done_count + self._cur_ratio) / self._total)

    def _update_whole(self):
        r = self._whole_ratio()
        self.job_bar.setValue(int(r * 1000))
        self.card_job.set_value(f"{r * 100:.0f}%")
        if self._rows and self._cur_index:
            cur = self._rows[min(self._cur_index - 1, len(self._rows) - 1)]
            self._preview.set_filename(cur.name)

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

    def _toggle_pause(self):
        if not self._process or self._process.state() == QProcess.ProcessState.NotRunning:
            return
        pid = int(self._process.processId())
        if not pid:
            return
        try:
            if self._paused:
                os.kill(pid, signal.SIGCONT)
                self.pause_btn.setText("❚❚ Pause")
                self._log("[INFO] Resumed.", "info")
            else:
                os.kill(pid, signal.SIGSTOP)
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
                    os.kill(pid, signal.SIGCONT)
                except OSError:
                    pass
                self._paused = False
            # SIGINT (not terminate()'s SIGTERM) so main.py's KeyboardInterrupt
            # handler runs: it saves in-progress tracks and releases the output
            # VideoWriter before exiting. SIGTERM/SIGKILL skip that entirely and
            # leave the output mp4 truncated/unplayable.
            self._log("[WARN] Stopping… saving in-progress tracks and finalizing output video.", "warn")
            try:
                os.kill(pid, signal.SIGINT)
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
            if r.state == "running":
                r.set_state("done"); r.set_ratio(1.0)
                r.set_sub(f"done · {r.tracks} tracks")
        self._done_count = self._total
        self._cur_ratio = 0.0
        self._update_whole()
        self.job_bar.setValue(1000); self.card_job.set_value("100%")
        self.stop_btn.setEnabled(False)
        if exit_code == 0:
            self._log("[OK] Processing complete.", "ok")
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

        # Cached here (rather than reached for via self.setup._config)
        # because ValidationScreen needs a config snapshot to prefill its
        # path pickers even before any run has started this session -
        # see SetupScreen.current_config() for that case.
        self._config: dict | None = None
        self._config_path: str | None = None

        self._goto_stage(0)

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
        if exit_code == 0:
            self.header.run_pill.set_tone("ok", "● run complete")
        else:
            self.header.run_pill.set_tone("err", "● run failed")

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
