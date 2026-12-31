"""ValidationScreen: the third stage of the desktop app.

Loads the tracks under a "Tracks" folder (normally the run's output folder)
and the matching videos, and lists them in a review queue sorted by combined
confidence, by uncertainty, or at random, with filters for DL-verified,
DL-unverified and FGBG-only tracks. The selected track plays as a cropped
clip with its path drawn on top. Each track can be labelled insect or not
insect (keys J/1 and L/2, Ctrl+Z to undo, Space to play or pause, arrow keys
to move through the queue); labels are appended to
``<tracks>/<tracks name>-annotations.csv``.

"Evaluate & tune" reports how well the tracker's signals match the labels
and proposes threshold changes that can be applied to the Setup config.
"Create dataset" exports a YOLO training dataset from the labelled tracks.

All widgets follow the app theme through uikit; pandas and cv2 are used only
through validation.tracks and validation.video.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QHBoxLayout, QListWidget, QListWidgetItem, QProgressBar, QSizePolicy,
    QSlider, QSpinBox, QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

from polytrack.app.parts import TickBox
from polytrack.uikit import (
    PAL, BackgroundMixin, GlassPanel, PathPicker, PolyButton, Segmented,
    StatusPill, _eyebrow, _label, _style_console, _style_field, form_row, register_style, track_theme,
)
from polytrack.validation.dataset import DatasetResult, generate_yolo_dataset
from polytrack.validation.discovery import (
    append_label, default_labels_path, discover_verification_rows,
    match_labels, rewrite_labels_compact, write_human_label_to_info,
)
from polytrack.validation.evaluate import DEFAULT_MIN_RECALL, evaluate
from polytrack.validation.feedback import ConfigChange, propose_config_changes
from polytrack.validation.scoring import DEFAULT_WEIGHTS, SortMode, combined_confidence, sort_rows
from polytrack.validation.tracks import compute_track_key, find_video_for_csv, load_track_csv, track_points_by_frame
from polytrack.validation.video import VideoOverlayWidget

_SETTINGS_ORG, _SETTINGS_APP = "Polytrack", "PolytrackUI"
_SORT_LABELS = ["Confidence", "Uncertain", "Random"]
_SORT_BY_LABEL = {"Confidence": SortMode.CONFIDENCE, "Uncertain": SortMode.UNCERTAIN, "Random": SortMode.RANDOM}


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


class FiltersPanel(QWidget):
    """DL-evidence category filters + minimum combined-confidence floor,
    restyled onto uikit's vocabulary (checkbox rows via form_row, no bare
    HTML <b> labels)."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(_eyebrow("Track filters"))

        self.chk_verified = TickBox("Confirmed")
        self.chk_unverified = TickBox("Recognised now and then")
        self.chk_fgbg = TickBox("Movement only")
        for chk in (self.chk_verified, self.chk_unverified, self.chk_fgbg):
            chk.setChecked(True)
            chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            chk.stateChanged.connect(lambda _: self.changed.emit())
            lay.addWidget(chk)

    @property
    def allowed_categories(self) -> set[str]:
        allowed = set()
        if self.chk_verified.isChecked():
            allowed.add("verified")
        if self.chk_unverified.isChecked():
            allowed.add("dl_unverified")
        if self.chk_fgbg.isChecked():
            allowed.add("fgbg")
        return allowed


def _format_confusion(label: str, metrics: dict) -> str:
    def _fmt3(v):
        return "-" if v is None else f"{v:.3f}"
    return (f"  {label:<26} n={metrics['n']}  precision={_fmt3(metrics['precision'])}  "
            f"recall={_fmt3(metrics['recall'])}  f1={_fmt3(metrics['f1'])}")


def _format_report(result: dict, min_recall: float) -> str:
    lines = [
        f"Tracks: {result['total_tracks']}   Labelled: {result['labeled_tracks']} "
        f"({_format_pct(result.get('coverage'))} coverage) "
        f"[{result.get('labeled_insect', '-')} insect / {result.get('labeled_not_insect', '-')} not_insect]",
        "",
    ]
    if "error" in result:
        lines.append(result["error"])
        return "\n".join(lines)

    lines.append("Predictor performance against your labels:")
    lines.append(_format_confusion("verified (DL-confirmed) flag", result["verified_flag"]))
    for score_key, out_key, display in (
        ("trait_score", "trait_score_sweep", "trait_score >= threshold"),
        ("dl_confirmed_ratio", "dl_confirmed_ratio_sweep", "dl_confirmed_ratio >= threshold"),
    ):
        sweep = result.get(out_key)
        if not sweep:
            lines.append(f"  {display:<26} unavailable (no tracks have this feature)")
            continue
        best = result.get(f"{out_key}_best_at_min_recall")
        if best is None:
            lines.append(f"  {display:<26} no threshold reaches recall >= {min_recall:.2f} in this data")
        else:
            lines.append(f"  {display:<26} best threshold={best['threshold']:.3f} at recall >= {min_recall:.2f}:")
            lines.append(_format_confusion("  ->", best))
    return "\n".join(lines)


def _format_pct(value) -> str:
    return "-" if value is None else f"{value:.1%}"


class EvaluateDialog(QDialog):
    """Shows evaluate.evaluate()'s report and lets the user pick which of
    feedback.propose_config_changes()'s proposals to apply. Never touches
    the config itself - Apply just emits `applied` with the checked
    subset; the caller (ValidationScreen._open_evaluate_dialog) routes
    that up to PolytrackApp, which owns the actual write (see
    ConfigChange's docstring for why)."""

    applied = Signal(list)   # list[ConfigChange]

    def __init__(self, result: dict, changes: list[ConfigChange], min_recall: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Evaluate & tune")
        self.resize(640, 480)
        self._changes = changes
        self._checks: list[QCheckBox] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        report = QTextEdit()
        report.setReadOnly(True)
        register_style(report, _style_console)
        report.setPlainText(_format_report(result, min_recall))
        lay.addWidget(report, 1)

        lay.addWidget(_eyebrow("Proposed config changes"))
        if not changes:
            lay.addWidget(_label("No changes proposed - either nothing beats the current signal, "
                                  "or there isn't enough labelled data yet.", size=11, tone="text_dim"))
        for change in changes:
            chk = TickBox(f"{change.label}: {change.current!r} → {change.proposed!r}")
            chk.setChecked(True)
            chk.setToolTip(change.rationale)
            self._checks.append(chk)
            lay.addWidget(chk)
            lay.addWidget(_label(change.rationale, size=10, tone="text_dim"))

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = PolyButton("Close", variant="ghost", small=True)
        close_btn.clicked.connect(self.reject)
        btn_row.addWidget(close_btn)
        self.apply_btn = PolyButton("Apply selected →", variant="primary", small=True)
        self.apply_btn.setEnabled(bool(changes))
        self.apply_btn.clicked.connect(self._on_apply)
        btn_row.addWidget(self.apply_btn)
        lay.addLayout(btn_row)

    def _on_apply(self):
        selected = [c for c, chk in zip(self._changes, self._checks) if chk.isChecked()]
        self.applied.emit(selected)
        self.accept()


class _DatasetSignals(QObject):
    progress = Signal(int, int)   # done, total
    finished = Signal(object)     # DatasetResult
    failed = Signal(str)


class _DatasetWorker(QRunnable):
    """Runs dataset.generate_yolo_dataset() off the GUI thread - decoding
    and writing a few hundred frames would otherwise freeze the whole app
    for the duration, same rationale as video.py's _PrefetchWorker.
    cancel() just flips a flag the worker's should_cancel callback polls
    between frames; there's no hard-stop of an in-flight cv2 read."""

    def __init__(self, insect_rows: list[dict], output_dir: Path, sample_rate: int, videos_dir: Path):
        super().__init__()
        self.signals = _DatasetSignals()
        self._insect_rows = insect_rows
        self._output_dir = output_dir
        self._sample_rate = sample_rate
        self._videos_dir = videos_dir
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            result = generate_yolo_dataset(
                self._insect_rows, self._output_dir, self._sample_rate, self._videos_dir,
                progress_callback=lambda done, total: self.signals.progress.emit(done, total),
                should_cancel=lambda: self._cancelled,
            )
        except Exception as exc:  # background thread - surface it, don't crash silently
            self.signals.failed.emit(str(exc))
            return
        self.signals.finished.emit(result)


def _style_progress(w: QWidget):
    w.setStyleSheet(f"""
        QProgressBar {{ background:{PAL['field'].name()}; border:1px solid {PAL['border'].name()};
                        border-radius:5px; height:8px; text-align:center; }}
        QProgressBar::chunk {{ background:{PAL['accent'].name()}; border-radius:5px; }}""")


class CreateDatasetDialog(QDialog):
    """Samples frames from every insect-labelled track's source video into
    a YOLO images/ + labels/ dataset (see dataset.generate_yolo_dataset's
    docstring for how bounding boxes are derived and how the sample rate
    applies). Generation runs on a QThreadPool worker; Generate doubles as
    Cancel while a job is in flight."""

    def __init__(self, insect_rows: list[dict], videos_dir: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Create YOLO dataset")
        self.resize(480, 300)
        self._insect_rows = insect_rows
        self._videos_dir = videos_dir
        self._worker: _DatasetWorker | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        lay.addWidget(_label(
            f"{len(insect_rows)} insect-labelled track(s) will be sampled into images + YOLO labels.",
            size=11, tone="text_dim"))

        lay.addWidget(_eyebrow("Output folder"))
        self.output_picker = PathPicker(pick_dir=True)
        lay.addWidget(self.output_picker)

        rate_row = QHBoxLayout()
        rate_row.addWidget(_label("Sample every", size=11))
        self.rate_spin = QSpinBox()
        self.rate_spin.setRange(1, 1000)
        self.rate_spin.setValue(1)
        register_style(self.rate_spin, _style_field)
        rate_row.addWidget(self.rate_spin)
        rate_row.addWidget(_label("frame(s)  (1 = every detected frame, 5 = 1 in 5, ...)",
                                   size=11, tone="text_dim"))
        rate_row.addStretch()
        lay.addLayout(rate_row)

        lay.addStretch()

        self.status_pill = StatusPill("Ready", tone="text_dim")
        lay.addWidget(self.status_pill)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        register_style(self.progress, _style_progress)
        lay.addWidget(self.progress)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.close_btn = PolyButton("Close", variant="ghost", small=True)
        self.close_btn.clicked.connect(self._on_close)
        btn_row.addWidget(self.close_btn)
        self.generate_btn = PolyButton("Generate →", variant="primary", small=True)
        self.generate_btn.clicked.connect(self._on_generate_clicked)
        btn_row.addWidget(self.generate_btn)
        lay.addLayout(btn_row)

    def _on_generate_clicked(self):
        if self._worker is not None:
            self._worker.cancel()
            self.status_pill.set_tone("warn", "Cancelling...")
            return

        out_text = self.output_picker.text().strip()
        if not out_text:
            self.status_pill.set_tone("err", "Set an output folder first.")
            return
        if not self._insect_rows:
            self.status_pill.set_tone("err", "No insect-labelled tracks to export.")
            return

        self.generate_btn.setText("Cancel")
        self.close_btn.setEnabled(False)
        self.status_pill.set_tone("info", "Generating...")
        self.progress.setRange(0, 0)  # indeterminate until the worker reports a real total

        worker = _DatasetWorker(list(self._insect_rows), Path(out_text), self.rate_spin.value(), self._videos_dir)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker
        QThreadPool.globalInstance().start(worker)

    def _on_progress(self, done: int, total: int):
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        self.status_pill.set_tone("info", f"Generating... {done} / {total}")

    def _on_finished(self, result: DatasetResult):
        self._worker = None
        self.generate_btn.setText("Generate →")
        self.close_btn.setEnabled(True)
        self.progress.setRange(0, 1)
        self.progress.setValue(0 if result.cancelled else 1)
        tone = "warn" if (result.cancelled or result.errors) else "ok"
        state = "Cancelled" if result.cancelled else "Done"
        self.status_pill.set_tone(tone, (
            f"{state}: {result.images_written} image(s) from {result.tracks_used} track(s) across "
            f"{result.videos_used} video(s) - {result.skipped_no_bbox} skipped (no bbox), "
            f"{result.skipped_no_video} skipped (video not found)"
        ))

    def _on_failed(self, message: str):
        self._worker = None
        self.generate_btn.setText("Generate →")
        self.close_btn.setEnabled(True)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status_pill.set_tone("err", f"Failed: {message}")

    def _on_close(self):
        if self._worker is not None:
            self._worker.cancel()
        self.reject()

    def closeEvent(self, event):  # noqa: N802
        if self._worker is not None:
            self._worker.cancel()
        super().closeEvent(event)


class ValidationScreen(BackgroundMixin, QWidget):

    # Emitted whenever a track is labelled or undone, purely for
    # PolytrackApp/tests to observe activity - not required for the
    # screen's own operation.
    labelApplied = Signal(str, str)   # file, label
    # Emitted when the user approves changes in the Evaluate & tune dialog.
    # PolytrackApp routes this to SetupScreen.apply_changes rather than
    # ValidationScreen writing to the config itself, since Setup owns the
    # config dict and its widgets (see PolytrackApp._apply_config_changes).
    configChangeRequested = Signal(list)   # list[ConfigChange]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._settings = QSettings(_SETTINGS_ORG, _SETTINGS_APP)

        self.tracks_dir: Path | None = None
        self.videos_dir: Path | None = None
        self.labels_path: Path | None = None
        self.rows: list[dict] = []
        self.labels: dict[str, dict] = {}
        # Labels in the file that fit no current track; kept when it is rewritten.
        self._orphan_labels: list[dict] = []
        self.candidates: list[dict] = []
        self.current_row: dict | None = None
        self.history: list[dict] = []
        # The config changes would be proposed against - not necessarily
        # the config the evaluated run used (see feedback.py's docstring):
        # a user can validate an old run's output against whatever config
        # is currently open in Setup. Set by sync_from_config.
        self._config: dict = {}

        self._seek_was_playing = False
        self._sort_mode = SortMode.CONFIDENCE
        self._weights = DEFAULT_WEIGHTS
        self._uncertainty_threshold = 0.53
        self._random_seed = self._settings.value("validation/random_seed", 0, type=int)

        self._build()
        self.video_widget.set_outline_color_from_qcolor(PAL["accent"])
        track_theme(self)  # re-derive the outline colour on theme change
        self._apply_theme_colors()

    # ---- construction ----

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        # top strip: path pickers + reload + status
        top = GlassPanel()
        tl = QHBoxLayout(top)
        tl.setContentsMargins(14, 10, 14, 10)
        tl.setSpacing(16)
        tl.addWidget(_label("Tracks", size=11, bold=True))
        self.tracks_picker = PathPicker(pick_dir=True)
        tl.addWidget(self.tracks_picker, 2)
        tl.addWidget(_label("Videos", size=11, bold=True))
        self.videos_picker = PathPicker(pick_dir=True)
        tl.addWidget(self.videos_picker, 2)
        self.reload_btn = PolyButton("↻ Reload", variant="ghost", small=True)
        self.reload_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reload_btn.clicked.connect(self._reload)
        tl.addWidget(self.reload_btn)
        self.status_pill = StatusPill("0 / 0 labelled", tone="text_dim")
        tl.addWidget(self.status_pill)
        root.addWidget(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # queue panel
        queue_panel = GlassPanel()
        ql = QVBoxLayout(queue_panel)
        ql.setContentsMargins(14, 12, 14, 12)
        ql.setSpacing(8)
        ql.addWidget(_eyebrow("Queue"))
        sort_row = QHBoxLayout()
        sort_row.addWidget(_label("Sort", size=10, tone="text_dim"))
        self.sort_seg = Segmented(_SORT_LABELS, "Confidence")
        self.sort_seg.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sort_seg.changed.connect(self._on_sort_changed)
        sort_row.addWidget(self.sort_seg)
        ql.addLayout(sort_row)
        self.filters_panel = FiltersPanel()
        self.filters_panel.changed.connect(self._rebuild_candidates)
        ql.addWidget(self.filters_panel)
        self.queue_list = QListWidget()
        self.queue_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.queue_list.currentRowChanged.connect(self._on_queue_selection_changed)
        register_style(self.queue_list, self._style_list)
        ql.addWidget(self.queue_list, 1)
        splitter.addWidget(queue_panel)

        # playback panel
        playback_panel = GlassPanel()
        pl = QVBoxLayout(playback_panel)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(8)
        pl.addWidget(_eyebrow("Playback"))
        self.video_widget = VideoOverlayWidget()
        self.video_widget.loadFinished.connect(self._on_video_load_finished)
        pl.addWidget(self.video_widget, 1)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setEnabled(False)
        self.seek_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.video_widget.rangeChanged.connect(self._on_video_range_changed)
        self.video_widget.frameChanged.connect(self._on_video_frame_changed)
        self.seek_slider.sliderPressed.connect(self._on_seek_pressed)
        self.seek_slider.sliderReleased.connect(self._on_seek_released)
        self.seek_slider.valueChanged.connect(self._on_seek_value_changed)
        pl.addWidget(self.seek_slider)

        transport = QHBoxLayout()
        self.play_btn = PolyButton("▶ Play", variant="ghost", small=True)
        self.play_btn.clicked.connect(self.video_widget.toggle)
        self.speed_seg = Segmented(["0.25x", "0.5x", "1x", "2x"], "0.5x")
        self.speed_seg.changed.connect(self._on_speed_changed)
        self.chk_outline = TickBox("Outline")
        self.chk_outline.toggled.connect(self.video_widget.set_show_outline)
        self.chk_spotlight = TickBox("Spotlight")
        self.chk_spotlight.toggled.connect(self.video_widget.set_show_spotlight)
        self.chk_loop = TickBox("Loop")
        self.chk_loop.setChecked(True)
        self.chk_loop.toggled.connect(self.video_widget.set_loop_enabled)
        for w in (self.play_btn, self.speed_seg, self.chk_outline, self.chk_spotlight, self.chk_loop):
            transport.addWidget(w)
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        transport.addStretch()
        pl.addLayout(transport)
        splitter.addWidget(playback_panel)

        # track metadata panel
        meta_panel = GlassPanel()
        ml = QVBoxLayout(meta_panel)
        ml.setContentsMargins(14, 12, 14, 12)
        ml.setSpacing(4)
        ml.addWidget(_eyebrow("Track"))
        self.lbl_score = _label("-", size=20, bold=True)
        ml.addWidget(form_row("Combined confidence", "", self.lbl_score))
        self.lbl_trait = _label("-")
        ml.addWidget(form_row("TRAIT score", "", self.lbl_trait))
        self.lbl_dl_mean = _label("-")
        ml.addWidget(form_row("Recognition, mean", "", self.lbl_dl_mean))
        self.lbl_dl_median = _label("-")
        ml.addWidget(form_row("Recognition, median", "", self.lbl_dl_median))
        self.lbl_dl_count = _label("-")
        ml.addWidget(form_row("Frames recognised", "", self.lbl_dl_count))
        self.lbl_ratio = _label("-")
        ml.addWidget(form_row("Share recognised", "", self.lbl_ratio))
        self.lbl_length = _label("-")
        ml.addWidget(form_row("Track length (frames)", "", self.lbl_length))
        self.lbl_category = StatusPill("-", tone="text_dim")
        ml.addWidget(form_row("Found by", "", self.lbl_category))
        ml.addStretch()
        splitter.addWidget(meta_panel)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        root.addWidget(splitter, 1)

        # label bar
        bottom = GlassPanel()
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(14, 10, 14, 10)
        bl.setSpacing(10)
        self.insect_btn = PolyButton("🐝 Insect (J)", variant="primary", small=True)
        self.insect_btn.clicked.connect(lambda: self._label_current("insect"))
        self.not_insect_btn = PolyButton("✕ Not insect (L)", variant="danger", small=True)
        self.not_insect_btn.clicked.connect(lambda: self._label_current("not_insect"))
        self.undo_btn = PolyButton("↶ Undo", variant="ghost", small=True)
        self.undo_btn.clicked.connect(self._undo)
        bl.addWidget(self.insect_btn)
        bl.addWidget(self.not_insect_btn)
        bl.addWidget(self.undo_btn)
        bl.addStretch()
        self.evaluate_btn = PolyButton("Evaluate && tune →", variant="ghost", small=True)
        self.evaluate_btn.setEnabled(False)
        self.evaluate_btn.setToolTip("Label at least one track first")
        self.evaluate_btn.clicked.connect(self._open_evaluate_dialog)
        bl.addWidget(self.evaluate_btn)
        self.dataset_btn = PolyButton("Create dataset →", variant="ghost", small=True)
        self.dataset_btn.setEnabled(False)
        self.dataset_btn.setToolTip("Label at least one track as insect first")
        self.dataset_btn.clicked.connect(self._open_create_dataset_dialog)
        bl.addWidget(self.dataset_btn)
        # NoFocus on every clickable control here: clicking a button/checkbox
        # would otherwise steal keyboard focus from queue_list, which is what
        # breaks the J/L/Space/arrow shortcuts (they'd fire on the focused
        # button instead, or Space would just re-click it).
        for btn in (self.insect_btn, self.not_insect_btn, self.undo_btn, self.evaluate_btn, self.dataset_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        root.addWidget(bottom)

        self._install_shortcuts()

    def _style_list(self, w: QListWidget):
        w.setStyleSheet(f"""
            QListWidget {{
                background:{PAL['field'].name()};
                color:{PAL['text_pri'].name()};
                border:1px solid {PAL['border'].name()};
                border-radius:8px;
            }}
            QListWidget::item {{ padding:6px 8px; }}
            QListWidget::item:selected {{
                background:{PAL['accent'].name()}; color:{PAL['on_accent'].name()};
            }}
        """)

    def _apply_theme_colors(self):
        self.video_widget.set_outline_color_from_qcolor(PAL["accent"])

    def showEvent(self, event):  # noqa: N802
        # Switching into this stage (QStackedWidget page change) otherwise
        # leaves keyboard focus wherever it last was - often the Tracks
        # QLineEdit, since it's first in tab order - so J/L/Space/arrows
        # would type into the path field instead of triggering shortcuts.
        super().showEvent(event)
        self._focus_queue()

    def _focus_queue(self):
        if self.queue_list.count() > 0:
            self.queue_list.setFocus()
        else:
            self.setFocus()

    def _install_shortcuts(self):
        # WidgetWithChildrenShortcut: these must not fire while the user is
        # typing in a PathPicker's QLineEdit elsewhere in the app - scoping
        # to this widget's subtree is what prevents that.
        for seq, slot in (
            ("J", lambda: self._label_current("insect")),
            ("1", lambda: self._label_current("insect")),
            ("L", lambda: self._label_current("not_insect")),
            ("2", lambda: self._label_current("not_insect")),
            ("Ctrl+Z", self._undo),
            ("Space", self.video_widget.toggle),
            ("Left", self._select_previous_track),
            ("Right", self._select_next_track),
        ):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

    # ---- config sync / loading ----

    def sync_from_config(self, config: dict) -> None:
        """Called when the user navigates to this stage. Prefills the path
        pickers from the active run's config the first time (never
        overwrites a path the user already typed/browsed to), then
        auto-reloads if a tracks dir is now known but nothing is loaded.
        Also records `config` as the target for the Evaluate & tune
        dialog's proposed changes - refreshed on every visit, so it always
        reflects whatever's currently open in Setup."""
        from polytrack.validation.configpath import get_path
        self._config = config
        if not self.tracks_picker.text().strip():
            out_dir = get_path(config, ["directories", "output"]) or ""
            if out_dir:
                self.tracks_picker.setText(out_dir)
        if not self.videos_picker.text().strip():
            src_dir = get_path(config, ["directories", "source"]) or ""
            if src_dir:
                self.videos_picker.setText(src_dir)
        if self.tracks_picker.text().strip() and not self.rows:
            self._reload()

    def _reload(self):
        tracks_text = self.tracks_picker.text().strip()
        if not tracks_text:
            self._set_status("Set a Tracks directory and Reload.", "warn")
            return
        tracks_dir = Path(tracks_text)
        if not tracks_dir.exists():
            self._set_status(f"Tracks directory not found: {tracks_dir}", "err")
            return

        self.tracks_dir = tracks_dir
        videos_text = self.videos_picker.text().strip()
        self.videos_dir = Path(videos_text) if videos_text else tracks_dir
        self.labels_path = default_labels_path(tracks_dir)

        self.rows = discover_verification_rows(tracks_dir)
        self.labels, self._orphan_labels = match_labels(self.rows, self.labels_path)
        self.history = []
        self._rebuild_candidates()

        if not self.rows:
            self._set_status(f"No tracks found under {tracks_dir}", "warn")
        elif not self.candidates:
            self._set_status("All discovered tracks are already labelled.", "ok")
        elif self._orphan_labels:
            self._set_status(f"{len(self._orphan_labels)} earlier label(s) fit no track in these results. "
                             "They are kept in the labels file.", "warn")

    # ---- queue ----

    def _rebuild_candidates(self, select_file: str | None = None):
        labelled_files = set(self.labels.keys())
        allowed = self.filters_panel.allowed_categories
        unlabelled = [
            r for r in self.rows
            if r["file"] not in labelled_files and r.get("dl_category") in allowed
        ]
        self.candidates = sort_rows(
            unlabelled, self._sort_mode,
            weights=self._weights,
            uncertainty_threshold=self._uncertainty_threshold,
            random_seed=self._random_seed,
        )
        self._populate_queue_list(select_file=select_file)
        self._update_status_pill()

    def _populate_queue_list(self, select_file: str | None = None):
        self.queue_list.blockSignals(True)
        self.queue_list.clear()
        select_index = 0
        for i, row in enumerate(self.candidates):
            score = combined_confidence(row, self._weights)
            stem = Path(row["filename"]).stem
            item = QListWidgetItem(f"{score:.2f}   {stem}   [{row.get('dl_category', '?')}]")
            item.setData(Qt.ItemDataRole.UserRole, row["file"])
            self.queue_list.addItem(item)
            if select_file is not None and row["file"] == select_file:
                select_index = i
        self.queue_list.blockSignals(False)
        if self.candidates:
            self.queue_list.setCurrentRow(select_index)
        else:
            self.current_row = None
            self._update_track_panel(None)
        self._focus_queue()

    def _on_sort_changed(self, label: str):
        self._sort_mode = _SORT_BY_LABEL[label]
        if self._sort_mode is SortMode.RANDOM:
            # Freeze a new seed for this shuffle and persist it, so
            # reopening Validation later resumes the same random order
            # instead of reshuffling under an in-progress review.
            import random
            self._random_seed = random.randint(0, 2**31 - 1)
            self._settings.setValue("validation/random_seed", self._random_seed)
        self._rebuild_candidates()

    def _on_queue_selection_changed(self, idx: int):
        if idx < 0 or idx >= len(self.candidates):
            self.current_row = None
            self._update_track_panel(None)
            return
        self._select_row(self.candidates[idx])

    def _select_row(self, row: dict):
        self.current_row = row
        self._update_track_panel(row)
        self._load_playback(row)

    def _select_previous_track(self):
        row = self.queue_list.currentRow()
        if row > 0:
            self.queue_list.setCurrentRow(row - 1)

    def _select_next_track(self):
        row = self.queue_list.currentRow()
        if row < self.queue_list.count() - 1:
            self.queue_list.setCurrentRow(row + 1)

    # ---- playback ----

    def _load_playback(self, row: dict):
        track_path = Path(row["file"])
        df = load_track_csv(track_path)
        points = track_points_by_frame(df)
        video_path = find_video_for_csv(row["file"], self.videos_dir or track_path.parent)
        if video_path is None:
            # Never leave the previous track's clip up beside this track's details.
            self.video_widget.close_video()
            self.seek_slider.setEnabled(False)
            self._set_status(f"Source video not found for {track_path.name}", "warn")
            return
        self.video_widget.open(video_path, points)

    def _on_speed_changed(self, label: str):
        factor = float(label.rstrip("x"))
        self.video_widget.set_speed(factor)

    def _on_video_load_finished(self, ok: bool):
        # open() prefetches frames asynchronously (see video.py), so play()
        # can't be called right after open() - it's a no-op until
        # self._frames is populated. Autoplay from here instead, once
        # loadFinished confirms the frames actually landed.
        self.seek_slider.setEnabled(ok)
        if ok:
            self.video_widget.play()

    def _on_video_range_changed(self, start_frame: int, end_frame: int):
        # open() emits this synchronously, before frames are prefetched -
        # blockSignals so wiring the new range doesn't bounce back into
        # _on_seek_value_changed and seek a video that isn't loaded yet.
        self.seek_slider.blockSignals(True)
        self.seek_slider.setRange(start_frame, end_frame)
        self.seek_slider.setValue(start_frame)
        self.seek_slider.blockSignals(False)
        self.seek_slider.setEnabled(False)  # re-enabled by _on_video_load_finished once frames land

    def _on_video_frame_changed(self, frame_idx: int):
        if self.seek_slider.isSliderDown():
            return  # user is actively dragging - don't fight their input
        self.seek_slider.blockSignals(True)
        self.seek_slider.setValue(frame_idx)
        self.seek_slider.blockSignals(False)

    def _on_seek_pressed(self):
        self._seek_was_playing = self.video_widget.playing
        self.video_widget.pause()

    def _on_seek_released(self):
        if self._seek_was_playing:
            self.video_widget.play()

    def _on_seek_value_changed(self, value: int):
        if self.seek_slider.isSliderDown():
            self.video_widget.set_frame(value)

    # ---- metadata ----

    def _update_track_panel(self, row: dict | None):
        if row is None:
            for lbl in (self.lbl_score, self.lbl_trait, self.lbl_dl_mean, self.lbl_dl_median,
                        self.lbl_dl_count, self.lbl_ratio, self.lbl_length):
                lbl.setText("-")
            self.lbl_category.set_tone("text_dim", "-")
            return
        self.lbl_score.setText(_fmt(combined_confidence(row, self._weights)))
        self.lbl_trait.setText(_fmt(row.get("trait_score")))
        self.lbl_dl_mean.setText(_fmt(row.get("confidence_mean")))
        self.lbl_dl_median.setText(_fmt(row.get("confidence_median")))
        self.lbl_dl_count.setText(_fmt(row.get("dl_detection_count"), digits=0))
        self.lbl_ratio.setText(_fmt(row.get("dl_confirmed_ratio")))
        self.lbl_length.setText(_fmt(row.get("track_length"), digits=0))
        category = row.get("dl_category", "?")
        tone = {"verified": "ok", "dl_unverified": "info", "fgbg": "text_dim"}.get(category, "text_dim")
        words = {"verified": "recognition", "dl_unverified": "recognition, now and then", "fgbg": "movement only"}
        self.lbl_category.set_tone(tone, words.get(category, category))

    # ---- labelling ----

    def _label_current(self, label: str):
        row = self.current_row
        if row is None or self.labels_path is None:
            return
        track_key = compute_track_key(Path(row["file"]), row.get("station", ""))
        append_label(self.labels_path, row["file"], label, track_key)
        self.labels[row["file"]] = {"label": label, "track_key": track_key}
        write_human_label_to_info(row["info_path"], row["filename"], label)
        self.history.append(row)
        self.labelApplied.emit(row["file"], label)
        self._rebuild_candidates()

    def _undo(self):
        if not self.history or self.labels_path is None:
            return
        row = self.history.pop()
        self.labels.pop(row["file"], None)
        rewrite_labels_compact(self.labels_path, self.labels, self._orphan_labels)
        write_human_label_to_info(row["info_path"], row["filename"], None)
        self.labelApplied.emit(row["file"], "")
        # select_file brings the just-undone track back into view, so the
        # user can immediately see and re-label it rather than hunting for
        # it wherever the current sort placed it.
        self._rebuild_candidates(select_file=row["file"])

    # ---- evaluate & tune ----

    def _open_evaluate_dialog(self):
        if self.tracks_dir is None or self.labels_path is None:
            return
        result = evaluate(self.tracks_dir, self.labels_path, DEFAULT_MIN_RECALL)
        changes = propose_config_changes(result, self._config, DEFAULT_MIN_RECALL)
        dialog = EvaluateDialog(result, changes, DEFAULT_MIN_RECALL, parent=self)
        dialog.applied.connect(self.configChangeRequested.emit)
        dialog.exec()

    # ---- create dataset ----

    def _insect_labelled_rows(self) -> list[dict]:
        return [r for r in self.rows if (self.labels.get(r["file"]) or {}).get("label") == "insect"]

    def _open_create_dataset_dialog(self):
        insect_rows = self._insect_labelled_rows()
        videos_dir = self.videos_dir or self.tracks_dir
        if videos_dir is None:
            return
        dialog = CreateDatasetDialog(insect_rows, videos_dir, parent=self)
        dialog.exec()

    # ---- status ----

    def _update_status_pill(self):
        total = len(self.rows)
        labelled = sum(1 for r in self.rows if r["file"] in self.labels)
        self.status_pill.set_tone("ok" if labelled == total and total else "text_dim",
                                   f"{labelled} / {total} labelled")
        self.evaluate_btn.setEnabled(labelled > 0)
        self.evaluate_btn.setToolTip("" if labelled > 0 else "Label at least one track first")
        insect_labelled = len(self._insect_labelled_rows())
        self.dataset_btn.setEnabled(insect_labelled > 0)
        self.dataset_btn.setToolTip("" if insect_labelled > 0 else "Label at least one track as insect first")

    def _set_status(self, text: str, tone: str = "text_dim"):
        self.status_pill.set_tone(tone, text)
