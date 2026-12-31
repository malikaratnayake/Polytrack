"""The Settings screen: every setting of a project, and the ``polytrack-ui`` command.

The rest of the app is in ``polytrack/app/``. This screen is built from
config/schema.py, which says how much attention each setting deserves:
essential ones are always shown, the rest under "Fine-tune" and "Expert".
"""

from __future__ import annotations

import copy
from pathlib import Path


from polytrack.validation.configpath import get_path, set_path  # noqa: E402
from polytrack.config.schema import (  # noqa: E402
    SCHEMA, help_for, unit_for, GROUP_NOTES, GROUP_DEPS, FIELD_DEPS,
    TIER_ESSENTIAL, TIER_TUNING, TIER_EXPERT)
from polytrack.videos import find_videos  # noqa: E402

from PySide6.QtWidgets import (
    QWidget, QStackedWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QLineEdit, QScrollArea, QFrame, QMessageBox, QInputDialog,
)

from polytrack.app.parts import ChoiceButton
from polytrack.uikit import (
    PAL, register_style, rgba,
    BackgroundMixin, GlassPanel, PolyButton, ToggleSwitch,
    Segmented, Stepper, Slider, StatusPill, _style_field, _label, _eyebrow, form_row, PathPicker,
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# SCHEMA is config's single source of truth for which tier a field belongs
# to (see config/schema.py); this lets the
# Setup screen honour that for every hand-written _add()/_bind() row
# without re-declaring it per row. Keyed by the field's own dotted path; a
# bound widget for a list element (e.g. include_zone_coord's 4 Steppers)
# falls back to the list's own path with the trailing index dropped, since
# schema declares those as one field.
_TIER_PATHS = {tuple(f.path): f.tier for f in SCHEMA}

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
    """True for fields in the expert tier (shown with "Show advanced fields")."""
    return _tier_of_path(path) == TIER_EXPERT


_CLASSES_QUESTION = ("The number each kind has inside the recognition file, in the same order.\n"
                     "Leave this as it is if you only changed the names.")

RAIL_SECTIONS = [
    ("", "Videos and results", "Folders and what is saved"),
    ("", "Insects", "What to follow, and where"),
    ("", "Recognition", "Recognition files and movement"),
    ("", "Flowers", "Finding flowers and visits"),
    ("", "Rejoining tracks", "Insects that were hidden"),
]


class RailItem(ChoiceButton):

    def __init__(self, _badge: str, title: str, desc: str, parent=None):
        super().__init__(title, desc, "step", parent)

    def set_active(self, v: bool):
        self.setChecked(v)


class AutoOrStepper(QWidget):
    """A Stepper plus an "Auto" toggle, bound as ONE control under the
    Setup screen's existing kind="num" binding - no new binding kind
    needed. value()/set_value() mirror Stepper's own interface (see
    uikit.py's Slider docstring for the established convention this
    follows), just returning/accepting the literal string "auto" when the
    toggle is on instead of a number.

    Used for insect_tracking.detector_properties.fgbg_detection.
    downscale_factor, which can choose its own reduction factor when set
    to "auto" - see polytrack/fgbg_resolution.py.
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

    def __init__(self, parent=None):
        super().__init__(parent)
        self._config: dict = {}
        self._config_as_loaded: dict = {}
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
        # Tier disclosure state. _groups is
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
        self._tuning_toggles: list[ToggleSwitch] = []
        self._nothing_shown: dict[int, QWidget] = {}
        self._detector_toggles: dict[str, ToggleSwitch] = {}
        self._fps_cache: dict[str, float | None] = {}
        self._build()

    # ---- construction ----
    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)

        # Rail
        rail_panel = GlassPanel()
        rail_panel.setFixedWidth(228)
        rl = QVBoxLayout(rail_panel)
        rl.setContentsMargins(14, 18, 14, 18)
        rl.setSpacing(6)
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
        self._advanced_toggle.setAccessibleName("Expert settings")
        self._advanced_toggle.toggled.connect(self._on_advanced_toggled)
        adv_h.addWidget(self._advanced_toggle)
        adv_h.addWidget(_label("Expert settings", size=13))
        adv_row.setToolTip(
            "The inner workings of the tracking, already set to values that were tested. "
            "Changing them without checked results to compare with usually makes tracking worse.")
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
        lead = _label(subtitle, size=11, tone="text_dim")
        lead.setWordWrap(True)
        v.addWidget(lead)
        v.addSpacing(10)

        # Per-section tuning disclosure.
        # Sits above the first group so it reads as a control over the
        # whole section, and is added before any _group() call so the
        # layout slicing in _index_groups() never picks it up as group
        # content.
        tuning_row = QWidget()
        th = QHBoxLayout(tuning_row)
        th.setContentsMargins(0, 0, 0, 6)
        th.setSpacing(8)
        tuning_toggle = ToggleSwitch()
        tuning_toggle.setAccessibleName("Fine-tune")
        tuning_toggle.toggled.connect(
            lambda checked, sw=w: self._on_tuning_toggled(sw, checked))
        th.addWidget(tuning_toggle)
        th.addWidget(_label("Fine-tune", size=13))
        th.addStretch()
        tuning_row.setToolTip(
            "Settings with sensible starting values that you may want to change "
            "after looking at your first results.")
        v.addWidget(tuning_row)

        self._current_section_widget = w
        self._current_section_layout = v
        self._tuning_open[id(w)] = False
        self._tuning_rows[id(w)] = tuning_row
        self._tuning_toggles.append(tuning_toggle)
        nothing = _label("Nothing here needs your attention. Turn on Fine-tune to see the settings.", size=13)
        nothing.setWordWrap(True)
        v.addWidget(nothing)
        self._nothing_shown[id(w)] = nothing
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
            "initial": control.value() if kind.startswith("num") and hasattr(control, "value") else
            control.current() if kind.startswith("seg") else None,
            "written": False,
        })
        return control

    def _add(self, layout, title, control, path, kind, opts=None, optional=False,
             desc=None):
        """Add one bound form row. The row's subtitle comes from that
        field's own schema.Field.help unless `desc` overrides it, so every
        description has one source (see schema.help_for())."""
        self._bind(control, path, kind, opts, optional=optional)
        layout.addWidget(
            form_row(title, desc if desc is not None else help_for(path), control))

    # ---- detector membership ----
    # insect_tracking.detectors is list membership over dl_detection /
    # fgbg_detection / secondary_verification (see insect_tracker.py's
    # detectors_in_use). All three share one binding kind, distinguished
    # by opts["value"].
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

    # ---- dependency evaluation ----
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
        shown: set[int] = set()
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
            if any_visible:
                shown.add(id(g["section"]))
        for key, words in self._nothing_shown.items():
            words.setVisible(key not in shown)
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
        if checked:                              # an expert wants to see everything
            for toggle in self._tuning_toggles:
                toggle.setChecked(True)          # this only moves the switch
            self._tuning_open = dict.fromkeys(self._tuning_open, True)
        self._apply_tier_visibility()

    def _on_tuning_toggled(self, section_widget, checked: bool):
        self._tuning_open[id(section_widget)] = bool(checked)
        self._apply_tier_visibility()

    # ---- Section A : Input & Output ----
    def _sec_io(self) -> QWidget:
        w, v = self._section_widget("Videos and results", "Where they are, and what is saved")

        self._group(v, "Folders")
        src = PathPicker(pick_dir=True)
        self._add(v, "Source folder", src,
                  ["directories", "source"], "path")
        src.edit.textChanged.connect(self._on_source_changed)
        out = PathPicker(pick_dir=True)
        self._add(v, "Output folder", out,
                  ["directories", "output"], "path")
        self._group(v, "Source")
        self._add(v, "Compressed video", ToggleSwitch(),
                  ["source", "compressed_video"], "bool")
        self._add(v, "Skip frames", ToggleSwitch(),
                  ["source", "skip_frames"], "bool")
        self._add(v, "Start frame",
                  Stepper(0, 0, 10_000_000, 1, unit="frames"),
                  ["source", "start_frame"], "num")
        self._add(v, "Processor",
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
        w, v = self._section_widget("Insects", "What to follow, and where")

        self._group(v, "What to follow")
        tags_row = QWidget(); tr = QHBoxLayout(tags_row); tr.setContentsMargins(0, 0, 0, 0); tr.setSpacing(8)
        self._tags_label = StatusPill("insect", tone="accent")
        edit_tags = PolyButton("Edit", variant="ghost", small=True)
        edit_tags.clicked.connect(self._edit_tags)
        tr.addWidget(self._tags_label); tr.addWidget(edit_tags)
        # labels/classes are edited by a dedicated tags dialog, so this row
        # carries no binding for _index_groups() to read a tier from - tag it
        # explicitly or the whole "What to follow" group reads as chrome and
        # disappears along with its header.
        tags_form_row = form_row("Insect names", help_for(["insect_tracking", "labels"]), tags_row)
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
        v.addWidget(form_row("Size of moving spots", help_for(["insect_tracking", "blob_area_range"]), blob))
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
        self._add(v, "Overlap limit",
                  Stepper(0.0, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  ["insect_tracking", "iou_threshold"], "num")
        self._add(v, "Save the recognised boxes",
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
        self._add(v, "Lost tracks need the same kind",
                  ToggleSwitch(True), ["insect_tracking", "dl_rescue_require_species_match"], "bool", optional=True)
        missing_scale_edit = QLineEdit()
        missing_scale_edit.setFixedHeight(32)
        missing_scale_edit.setPlaceholderText("leave blank to use Missing rescue scale for every class")
        register_style(missing_scale_edit, _style_field)
        self._add(v, "Missing rescue scale by kind",
                  missing_scale_edit, ["insect_tracking", "missing_jump_scale_by_class"],
                  "num_csv_list", optional=True)

        self._group(v, "Starting a new track")
        self._add(v, "Sightings needed (recognised)",
                  Stepper(1, 1, 20, 1, unit="hits"),
                  ["insect_tracking", "new_track_min_hits_dl"], "num")
        self._add(v, "Sightings needed (movement)",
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
        self._add(v, "Movement alone may start a track",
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
        w, v = self._section_widget("Recognition", "Recognition files (models) and finding insects by movement")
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
        self._add(v, "Half-precision numbers (FP16)",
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
        self._add(v, "Overlap of double boxes",
                  Stepper(0.0, 0.0, 1.0, 0.05, is_float=True, decimals=2),
                  dlp + ["iou_threshold"], "num")
        self._add(v, "Shift of the kind numbers",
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
        self._add(v, "Shift of the kind numbers",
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
        self._add(v, "Movement memory",
                  Stepper(100, 1, 5000, 10, unit="frames"), fgp + ["mog2_history"], "num")
        self._add(v, "Change that counts as movement",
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
        self._add(v, "Show the movement window",
                  ToggleSwitch(), fgp + ["show"], "bool")
        self._add(v, "Clean detections",
                  ToggleSwitch(), fgp + ["clean_detections"], "bool")
        self._add(v, "Clean distance threshold",
                  Stepper(3.0, 0.0, 1000.0, 0.5, is_float=True, decimals=1, unit="px"),
                  fgp + ["clean_distance_thresh"], "num")
        self._add(v, "Clean area ratio threshold",
                  Stepper(0.25, 0.0, 5.0, 0.05, is_float=True, decimals=2),
                  fgp + ["clean_area_ratio_thresh"], "num")
        self._add(v, "Most moving spots per frame",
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
        self._add(v, "Movement rescue leniency",
                  Slider(0.5, 0.1, 1.0, is_float=True, decimals=2,
                         display_fn=lambda v: f"{int(round(v * 100))}%"),
                  fgp + ["wind_fallback_gate_scale"], "num")
        self._add(v, "Wind baseline window",
                  Stepper(300, 0, 100000, 50, unit="frames"), fgp + ["wind_baseline_frames"], "num")
        self._add(v, "Wind size check",
                  ToggleSwitch(), fgp + ["wind_size_check"], "bool")
        self._add(v, "Wind: calm areas keep tracking",
                  ToggleSwitch(), fgp + ["wind_local"], "bool")
        self._add(v, "Wind: moving spots that make an area windy",
                  Stepper(3, 1, 100, 1, unit="blobs"), fgp + ["wind_local_cell_blobs"], "num")
        self._add(v, "Measure activity per area",
                  ToggleSwitch(), fgp + ["local_activity"], "bool")
        self._add(v, "Wind hold",
                  Stepper(10, 0, 1000, 1, unit="frames"), fgp + ["wind_hold_frames"], "num")
        self._add(v, "Wind: extra moving spots",
                  Stepper(5, 0, 500, 1), fgp + ["wind_excess_blob_margin"], "num")
        self._add(v, "Dispersion grid size",
                  Stepper(8, 2, 32, 1), fgp + ["wind_dispersion_grid"], "num")

        v.addStretch()
        return w

    # ---- Section D : Flower Tracking ----
    def _sec_flower(self) -> QWidget:
        w, v = self._section_widget("Flowers", "Finding flowers, and visits to them")
        fdp = ["flower_tracking", "detector_properties"]

        self._group(v, "Tracking")
        self._add(v, "Track flowers",
                  ToggleSwitch(), ["flower_tracking", "track"], "bool")
        flower_tags_row = QWidget(); ftr = QHBoxLayout(flower_tags_row); ftr.setContentsMargins(0, 0, 0, 0); ftr.setSpacing(8)
        self._flower_tags_label = StatusPill("flower", tone="accent")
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
        self._add(v, "Shift of the kind numbers",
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
        self._add(v, "Half-precision numbers (FP16)",
                  ToggleSwitch(), fdp + ["use_fp16"], "bool")
        self._add(v, "Overlap of double boxes",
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
        w, v = self._section_widget("Rejoining tracks", "For insects that were hidden for a while")
        note = _label(
            "Polytrack's online tracker fragments one insect's trajectory into several "
            "short tracklets whenever an occlusion or a run of missed detections outlasts "
            "Max occlusions (Insect Tracking). Stitching rejoins them once tracking has "
            "finished. The original tracks are kept.",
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
    def set_config(self, config: dict) -> None:
        """Show a complete config. The caller's dict is not changed."""
        self._config = copy.deepcopy(config)
        self._config_as_loaded = copy.deepcopy(config)
        self._populate()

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
        if kind == "detector_toggle":
            return bool(ctrl.isChecked())
        return None

    def _populate(self):
        cfg = self._config
        for b in self._bindings:
            ctrl, path, kind, opts = b["control"], b["path"], b["kind"], b["opts"]
            val = get_path(cfg, path)
            if kind == "num_index" and isinstance(get_path(cfg, path[:-1]), (int, float)):
                val = get_path(cfg, path[:-1])           # one number stands for the whole pair
            b["written"] = False
            try:
                if val is None and b["initial"] is not None:
                    (ctrl.set_value if kind.startswith("num") else ctrl.set_current)(b["initial"])
                elif kind == "bool":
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
            b["populated_value"] = self._read_widget_value(ctrl, kind, opts)
        self._refresh_tags()
        self._refresh_flower_tags()
        self._refresh_zone()
        self._on_source_changed(get_path(cfg, ["directories", "source"]) or "")

    def _collect_list(self, path) -> None:
        """A list with one field for each number is written whole or not at all."""
        parts = sorted((b for b in self._bindings if b["kind"] == "num_index" and list(b["path"][:-1]) == list(path)),
                       key=lambda b: b["path"][-1])
        for b in parts:
            b["control"]._on_edit()
        if all(b["control"].value() == b["populated_value"] for b in parts):
            if parts[0]["written"]:
                self._restore(path)
                parts[0]["written"] = False
            return
        loaded = get_path(self._config_as_loaded, path)
        rest = loaded[len(parts):] if isinstance(loaded, list) else []
        set_path(self._config, path, [b["control"].value() for b in parts] + rest)
        parts[0]["written"] = True

    def _restore(self, path) -> None:
        """Put one key back to how it was loaded, which can be absent."""
        loaded = get_path(self._config_as_loaded, path)
        if loaded is not None:
            set_path(self._config, path, copy.deepcopy(loaded))
            return
        parent = get_path(self._config, path[:-1]) if len(path) > 1 else self._config
        if isinstance(parent, dict):
            parent.pop(path[-1], None)

    def _collect(self) -> list[str]:
        cfg = self._config
        errors = []
        for b in self._bindings:
            ctrl, path, kind, opts = b["control"], b["path"], b["kind"], b["opts"]
            try:
                if hasattr(ctrl, "_on_edit"):
                    ctrl._on_edit()
                # Only what was changed here is written. A field can show less than
                # the file holds (one number for several kinds of insect, fewer
                # decimals), and a key that is missing means "use the code's own
                # fallback", which is not always what the field displays.
                if kind == "num_index":
                    if path[-1] == 0:
                        self._collect_list(path[:-1])
                    continue
                if self._read_widget_value(ctrl, kind, opts) == b["populated_value"]:
                    if b["written"] and kind != "detector_toggle":     # changed, then changed back
                        self._restore(path)
                        b["written"] = False
                        continue
                    if not b["written"]:
                        continue
                b["written"] = True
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
                    loaded = get_path(self._config_as_loaded, ["insect_tracking", "detectors"])
                    if isinstance(loaded, list) and sorted(loaded) == sorted(dets):
                        dets = list(loaded)              # their order is no change
                    set_path(cfg, ["insect_tracking", "detectors"], dets)
            except Exception as exc:
                errors.append(f"{'.'.join(map(str, path))}: {exc}")
        return errors

    def current_config(self) -> dict | None:
        """The config as the screen shows it, or None, with a message, if a field
        cannot be read."""
        errors = self._collect()
        if errors:
            QMessageBox.warning(self, "Some settings cannot be read", "\n".join(errors[:8]))
            return None
        return self._config

    def _refresh_tags(self):
        labels = get_path(self._config, ["insect_tracking", "labels"]) or []
        classes = get_path(self._config, ["insect_tracking", "classes"]) or []
        parts = [str(label) for label in labels]
        if self._tags_label:
            self._tags_label.set_tone("accent", ",  ".join(parts) if parts else "none")

    def _refresh_zone(self):
        coord = get_path(self._config, ["insect_tracking", "spatial_filtering", "include_zone_coord"]) or []
        if self._zone_label:
            if len(coord) >= 4:
                self._zone_label.setText(f"{coord[0]}, {coord[1]}  →  {coord[2]}, {coord[3]}")
            else:
                self._zone_label.setText("not set")

    def _on_source_changed(self, text: str):
        self._refresh_frame_hints(text.strip())

    # ---- frames -> seconds hints ----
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
            video = next((Path(v) for v in find_videos(Path(source).expanduser()).videos), None)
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

    def _edit_tags(self):
        labels = get_path(self._config, ["insect_tracking", "labels"]) or []
        classes = get_path(self._config, ["insect_tracking", "classes"]) or []
        lab_txt, ok = QInputDialog.getText(self, "Insect names",
                                           "Names, separated by commas:", text=", ".join(map(str, labels)))
        if not ok:
            return
        cls_txt, ok = QInputDialog.getText(self, "Numbers of the kinds",
                                           _CLASSES_QUESTION, text=", ".join(map(str, classes)))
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
        parts = [str(label) for label in labels]
        if self._flower_tags_label:
            self._flower_tags_label.set_tone("accent", ",  ".join(parts) if parts else "none")

    def _edit_flower_tags(self):
        labels = get_path(self._config, ["flower_tracking", "labels"]) or []
        classes = get_path(self._config, ["flower_tracking", "classes"]) or []
        lab_txt, ok = QInputDialog.getText(self, "Flower species",
                                           "Names, separated by commas:", text=", ".join(map(str, labels)))
        if not ok:
            return
        cls_txt, ok = QInputDialog.getText(self, "Flower classes",
                                           _CLASSES_QUESTION, text=", ".join(map(str, classes)))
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


def main():
    from polytrack.app.window import main as start
    start()


if __name__ == "__main__":
    main()
