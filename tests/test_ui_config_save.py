from pathlib import Path

import yaml
import pytest

PySide6 = pytest.importorskip("PySide6")

from polytrack.polytrack_ui import _normalise_yaml_save_path, _write_yaml_atomic

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_normalise_yaml_save_path_adds_yaml_suffix(tmp_path):
    path = _normalise_yaml_save_path(str(tmp_path / "saved_config"))

    assert path.endswith("saved_config.yaml")


def test_write_yaml_atomic_writes_readable_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    data = {"output": {"save": False}, "insect_tracking": {"prediction_method": ["KalmanFilter"]}}

    _write_yaml_atomic(str(path), data)

    with open(path, "r", encoding="utf-8") as fh:
        assert yaml.safe_load(fh) == data


@pytest.fixture(scope="module")
def setup_screen_cls():
    """Constructing a SetupScreen needs a live QApplication + uikit.THEME
    (see uikit.py's module docstring); skip rather than fail if this
    environment can't initialize Qt at all (no display and no
    QT_QPA_PLATFORM=offscreen - CI sets the latter, see .github/workflows/
    ci.yml, and a normal dev machine has a real display either way)."""
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        import polytrack.uikit as uikit
        if uikit.THEME is None:
            uikit.THEME = uikit.ThemeManager(app)
    except Exception as exc:
        pytest.skip(f"Qt could not initialize in this environment: {exc}")
    from polytrack.polytrack_ui import SetupScreen
    return SetupScreen


def test_untouched_optional_field_is_not_written_on_save(setup_screen_cls):
    """The regression this fix (docs/refactor-plan.md §3.3) exists for:
    new_track_pending_match_distance is absent from config/default.yaml
    (an optional field, meant to fall back to jump_distance[0] in the
    tracker) - loading it and saving without touching that field must
    leave the key absent, not materialise the Stepper widget's own
    constructor default (5px, ~7-14x tighter than the tuned fallback)."""
    from polytrack.validation.configpath import get_path

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))
    errors = screen._collect()

    assert errors == []
    assert get_path(screen._config, ["insect_tracking", "new_track_pending_match_distance"]) is None


def test_explicitly_changed_optional_field_is_written_on_save(setup_screen_cls):
    """The other half of the same fix: a field the user does change must
    still be written, even though it started absent."""
    from polytrack.validation.configpath import get_path

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))
    binding = next(b for b in screen._bindings
                   if b["path"] == ["insect_tracking", "new_track_pending_match_distance"])
    binding["control"].set_value(75)

    errors = screen._collect()

    assert errors == []
    assert get_path(screen._config, ["insect_tracking", "new_track_pending_match_distance"]) == 75


def test_optional_field_already_present_on_load_round_trips_unchanged(setup_screen_cls):
    """A config that already sets the optional key (config/example.yaml's
    deliberate 220, see docs/refactor-plan.md §3.3) must keep it on an
    untouched save - the fix only changes behaviour for fields that were
    absent, not ones the config author set on purpose."""
    from polytrack.validation.configpath import get_path

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "example.yaml"))
    errors = screen._collect()

    assert errors == []
    assert get_path(screen._config, ["insect_tracking", "new_track_pending_match_distance"]) == 220


def test_no_optional_schema_field_materialises_on_an_untouched_default_yaml_save(setup_screen_cls):
    """Every field schema.py marks optional=True must stay absent after an
    untouched load-then-save of config/default.yaml (which has none of
    them set) - the general form of the two regression tests above, swept
    across all ~16 optional fields at once rather than just one."""
    from polytrack.config.schema import SCHEMA
    from polytrack.validation.configpath import get_path

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))
    errors = screen._collect()

    assert errors == []
    materialised = [f.dotted for f in SCHEMA
                    if f.optional and get_path(screen._config, list(f.path)) is not None]
    assert materialised == []


def test_every_shipped_config_round_trips_through_setup_screen_unchanged(setup_screen_cls):
    """The comprehensive check: load config/example.yaml (the repo's
    richest real config - multi-class, RF-DETR on both detectors,
    class_id_offset, a deliberate optional-field value) and every schema
    field not handled by dedicated custom UI (tags/detector-list editors)
    must survive an untouched save unchanged. This is the regression test
    for docs/refactor-plan.md phase 5 as a whole: every schema field is
    reachable from the Setup screen and round-trips correctly."""
    import yaml
    from polytrack.config.schema import SCHEMA
    from polytrack.validation.configpath import get_path

    custom_ui_paths = {
        ("insect_tracking", "labels"), ("insect_tracking", "classes"),
        ("flower_tracking", "labels"), ("flower_tracking", "classes"),
        ("insect_tracking", "detectors"),
    }
    original = yaml.safe_load(open(REPO_ROOT / "config" / "example.yaml"))

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "example.yaml"))
    errors = screen._collect()

    assert errors == []
    mismatches = []
    for f in SCHEMA:
        if f.path in custom_ui_paths:
            continue
        original_value = get_path(original, list(f.path))
        if original_value is None and not f.optional:
            continue
        new_value = get_path(screen._config, list(f.path))
        if original_value != new_value:
            mismatches.append((f.dotted, original_value, new_value))
    assert mismatches == []


def test_absent_bool_field_keeps_its_widgets_own_default_not_forced_unchecked(setup_screen_cls):
    """Regression test for a bug docs/refactor-plan.md phase 5 found while
    verifying the fix above: _populate()'s "bool" branch was the only kind
    that didn't guard `if val is not None`, so ANY bool field's widget
    constructor default was silently ignored whenever its key was absent -
    ToggleSwitch(True) would still display unchecked. allow_fgbg_new_tracks
    (schema default True, absent from config/default.yaml) is the concrete
    case this was first caught on."""
    from polytrack.validation.configpath import get_path

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))

    binding = next(b for b in screen._bindings
                   if b["path"] == ["insect_tracking", "allow_fgbg_new_tracks"])
    assert binding["control"].isChecked() is True

    errors = screen._collect()
    assert errors == []
    assert get_path(screen._config, ["insect_tracking", "allow_fgbg_new_tracks"]) is None


def test_every_schema_field_has_a_setup_screen_binding(setup_screen_cls):
    """The coverage ratchet for docs/refactor-plan.md phase 5: every field
    in schema.SCHEMA must be reachable from the Setup screen, either via a
    generic _add()/_bind() binding or one of the five paths handled by
    dedicated custom widgets (tags editor for labels/classes, the
    secondary-verification detector toggle). Catches a field falling out
    of the UI again the same way the 42 originally-unwired keys did."""
    from polytrack.config.schema import SCHEMA

    custom_ui_paths = {
        ("insect_tracking", "labels"), ("insect_tracking", "classes"),
        ("flower_tracking", "labels"), ("flower_tracking", "classes"),
        ("insect_tracking", "detectors"),
    }
    screen = setup_screen_cls(on_continue=lambda *a: None)
    bound_paths = {tuple(b["path"]) for b in screen._bindings}

    def covered(f):
        if f.path in bound_paths or f.path in custom_ui_paths:
            return True
        # A whole-list field (a zone box) is covered when its own elements
        # are bound. NOT the reverse: an indexed field is only covered by
        # its own widget. The previous form of this check accepted
        # `f.path[:-1] in bound_paths`, which let jump_distance[1] and the
        # primary detector's image_size[1] sit in the schema, in the docs
        # and in every shipped config with no widget anywhere - "covered"
        # by their own sibling at index 0.
        return bool(f.type is list
                    and any(p[:-1] == f.path for p in bound_paths
                            if p and isinstance(p[-1], int)))

    missing = [f.dotted for f in SCHEMA if not covered(f)]
    assert missing == [], (
        "schema field(s) with no Setup-screen widget of their own: "
        + ", ".join(missing))


def test_num_workers_and_gpu_ids_flow_from_setup_to_processing_args(setup_screen_cls, monkeypatch):
    """docs/refactor-plan.md phase 6: --num-workers/--gpu-ids are CLI flags,
    not YAML config, so they're threaded through the same on_continue
    callback SetupScreen already uses for --skip-existing rather than
    stored on self._config. Only appended when num_workers > 1 (the
    default of 1 keeps the exact single-process invocation main.py has
    always had)."""
    from PySide6.QtCore import QProcess
    from polytrack.polytrack_ui import ProcessingScreen

    captured = {}

    def fake_start(self, program, args=None, *a, **kw):
        captured["program"] = program
        captured["args"] = list(args) if args else []

    monkeypatch.setattr(QProcess, "start", fake_start)

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "example.yaml"))
    screen._num_workers.set_value(4)
    screen._gpu_ids.setText("0,1")

    processing = ProcessingScreen()
    processing.start_run("/tmp/fake_run.yaml", screen._config, False,
                          screen._num_workers.value(), screen._gpu_ids.text().strip())

    assert "--num-workers" in captured["args"]
    assert captured["args"][captured["args"].index("--num-workers") + 1] == "4"
    assert "--gpu-ids" in captured["args"]
    assert captured["args"][captured["args"].index("--gpu-ids") + 1] == "0,1"


def test_num_workers_left_at_default_omits_both_flags(setup_screen_cls, monkeypatch):
    from PySide6.QtCore import QProcess
    from polytrack.polytrack_ui import ProcessingScreen

    captured = {}

    def fake_start(self, program, args=None, *a, **kw):
        captured["args"] = list(args) if args else []

    monkeypatch.setattr(QProcess, "start", fake_start)

    processing = ProcessingScreen()
    processing.start_run("/tmp/fake_run.yaml", {"directories": {"output": "/tmp/out"},
                                                  "output": {"show": False}}, False, 1, "")

    assert "--num-workers" not in captured["args"]
    assert "--gpu-ids" not in captured["args"]


def test_every_group_note_matches_a_real_group(setup_screen_cls):
    """GROUP_NOTES is keyed by the exact heading the Setup screen passes to
    _group(); a key that matches no group renders nowhere and is invisible
    drift, exactly the failure mode the schema exists to prevent."""
    from polytrack.config.schema import GROUP_NOTES

    screen = setup_screen_cls(on_continue=lambda *a: None)
    titles = {g["title"] for g in screen._groups}

    orphans = sorted(k for k in GROUP_NOTES if k not in titles)
    assert orphans == [], f"GROUP_NOTES key(s) matching no Setup-screen group: {orphans}"


def test_no_group_shows_a_heading_with_nothing_under_it(setup_screen_cls):
    """A group whose rows are all hidden must hide its own heading and
    note too - otherwise collapsing the tuning disclosure leaves a column
    of headings with nothing beneath them."""
    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen.show()

    for open_tuning in (True, False):
        for show_expert in (True, False):
            for key in list(screen._tuning_open):
                screen._tuning_open[key] = open_tuning
            screen._show_expert = show_expert
            screen._apply_tier_visibility()
            empty = [g["title"] for g in screen._groups
                     if g["chrome"][1].isVisibleTo(g["section"])
                     and not any(w.isVisibleTo(g["section"]) for w in g["widgets"])]
            assert empty == [], (
                f"heading(s) with no visible rows at "
                f"tuning={open_tuning}, expert={show_expert}: {empty}")


def test_every_bound_row_has_help_text(setup_screen_cls):
    """Every row's subtitle now comes from schema.Field.help; a binding
    whose path resolves to no help renders a bare label with no
    explanation, which is what phase 2 of docs/config-ux-plan.md set out
    to remove."""
    from polytrack.config.schema import help_for

    screen = setup_screen_cls(on_continue=lambda *a: None)
    missing = sorted({".".join(str(x) for x in b["path"])
                      for b in screen._bindings if not help_for(b["path"])})
    assert missing == [], f"bound path(s) with no schema help: {missing}"


# ---------------------------------------------------------------------------
# Detector membership (docs/config-ux-plan.md §4.2). insect_tracking.detectors
# is list membership over dl_detection / fgbg_detection /
# secondary_verification; before this only the last was reachable from the
# Setup screen.
# ---------------------------------------------------------------------------

def _click(screen, member):
    """What ToggleSwitch.mouseReleaseEvent does - setChecked() alone does
    not emit toggled, so it would bypass the guard entirely."""
    toggle = screen._detector_toggles[member]
    toggle._checked = not toggle._checked
    return screen._enforce_last_detector(member, toggle._checked)


def test_all_three_detectors_are_reachable_from_the_setup_screen(setup_screen_cls):
    screen = setup_screen_cls(on_continue=lambda *a: None)
    assert set(screen._detector_toggles) == {
        "dl_detection", "fgbg_detection", "secondary_verification"}


def test_turning_off_motion_detection_writes_it_out_of_the_detectors_list(setup_screen_cls):
    """The capability that previously required hand-editing YAML."""
    from polytrack.validation.configpath import get_path

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))
    assert get_path(screen._config, ["insect_tracking", "detectors"]) == [
        "dl_detection", "fgbg_detection"]

    blocked = _click(screen, "fgbg_detection")
    assert screen._collect() == []

    assert blocked is False
    assert get_path(screen._config, ["insect_tracking", "detectors"]) == ["dl_detection"]


def test_enabling_secondary_verification_adds_it_to_the_detectors_list(setup_screen_cls):
    from polytrack.validation.configpath import get_path

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))

    _click(screen, "secondary_verification")
    assert screen._collect() == []

    assert "secondary_verification" in get_path(
        screen._config, ["insect_tracking", "detectors"])


def test_the_last_detector_cannot_be_switched_off(setup_screen_cls):
    """main.py:597 refuses to run with an empty detectors list, so the UI
    must not let the user save a config that cannot start."""
    from polytrack.validation.configpath import get_path

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))

    assert _click(screen, "fgbg_detection") is False
    assert _click(screen, "dl_detection") is True          # reverted
    assert screen._collect() == []

    assert screen._detector_toggles["dl_detection"].isChecked() is True
    assert get_path(screen._config, ["insect_tracking", "detectors"]) == ["dl_detection"]


# ---------------------------------------------------------------------------
# Field dependencies (docs/config-ux-plan.md §4.3): a setting that is
# meaningless under the current settings is hidden; one that is legal but
# silently ignored by the code is greyed with the reason shown.
# ---------------------------------------------------------------------------

@pytest.fixture
def expanded_screen(setup_screen_cls):
    """A screen with both disclosures open, so a hidden row is hidden by a
    dependency rather than merely by its tier."""
    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen.show()
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))
    screen._show_expert = True
    for key in list(screen._tuning_open):
        screen._tuning_open[key] = True
    screen._apply_dependencies()
    return screen


def _binding(screen, path):
    return next(b for b in screen._bindings if tuple(b["path"]) == path)


def _dep_state(screen, path):
    return screen._row_dep_state(screen._row_widget_for(_binding(screen, path)))


def _group_rows_visible(screen, title):
    g = next(g for g in screen._groups if g["title"] == title)
    return sum(1 for w in g["widgets"]
               if screen._tier_of_widget(w) and w.isVisibleTo(g["section"]))


def test_flower_settings_are_hidden_until_flower_tracking_is_on(expanded_screen):
    s = expanded_screen
    assert _group_rows_visible(s, "Shading") == 0
    assert _group_rows_visible(s, "Visit detection") == 0
    # the master switch itself must stay reachable inside the group it controls
    assert _group_rows_visible(s, "Tracking") == 1

    _binding(s, ("flower_tracking", "track"))["control"].setChecked(True)
    s._apply_dependencies()

    assert _group_rows_visible(s, "Shading") > 0
    assert _group_rows_visible(s, "Tracking") > 1


def test_turning_motion_detection_off_hides_everything_built_on_it(expanded_screen):
    s = expanded_screen
    assert _group_rows_visible(s, "Motion detection") > 0

    s._detector_toggles["fgbg_detection"]._checked = False
    s._apply_dependencies()

    assert _group_rows_visible(s, "Motion detection") == 0
    assert _group_rows_visible(s, "Windy footage - automatic handling") == 0
    assert _group_rows_visible(s, "Windy footage - strict mode") == 0
    # and the motion-only fields that live in other sections
    assert _dep_state(s, ("insect_tracking", "new_track_min_hits_fgbg"))[0] is False
    assert _dep_state(s, ("insect_tracking", "jump_distance", 1))[0] is False


def test_a_switch_is_never_hidden_by_its_own_condition(expanded_screen):
    """wind_yolo_only lives inside the group it gates; stitching.enabled
    inside the group it gates. If a Dep hid its own switch the user could
    never turn the feature back on."""
    s = expanded_screen
    assert _dep_state(s, ("insect_tracking", "detector_properties",
                          "fgbg_detection", "wind_yolo_only"))[0] is True
    assert _dep_state(s, ("stitching", "enabled"))[0] is True
    assert _dep_state(s, ("flower_tracking", "track"))[0] is True


def test_fp16_is_greyed_with_a_reason_on_a_non_cuda_device(expanded_screen):
    """detection_backends.py:288 silently drops use_fp16 unless the device
    is CUDA, so the row stays visible and explains itself instead of
    disappearing or pretending to work."""
    s = expanded_screen
    fp16 = ("insect_tracking", "detector_properties", "dl_detection", "use_fp16")
    row = s._row_widget_for(_binding(s, fp16))

    _binding(s, ("source", "device"))["control"].set_current("cpu")
    s._apply_dependencies()
    visible, enabled, reason = _dep_state(s, fp16)
    assert (visible, enabled) == (True, False)
    assert "CUDA" in reason
    assert row.desc_label.text() == reason
    assert row.toolTip() == reason

    _binding(s, ("source", "device"))["control"].set_current("cuda:0")
    s._apply_dependencies()
    assert _dep_state(s, fp16)[1] is True
    # the inline subtitle carries only the first sentence; the rest lives
    # on the tooltip (uikit.form_row)
    assert row.desc_label.text() == row.desc_short
    assert row.toolTip() == row.desc_text


def test_backend_specific_settings_grey_out_for_the_other_backend(expanded_screen):
    """An "auto" architecture is resolved from the model file's extension,
    the same way build_backend does it at load time."""
    s = expanded_screen
    dlp = ("insect_tracking", "detector_properties", "dl_detection")

    # default.yaml ships a .pt path -> YOLO
    assert _dep_state(s, dlp + ("rfdetr_variant",))[1] is False
    assert _dep_state(s, dlp + ("iou_threshold",))[1] is True

    _binding(s, dlp + ("model",))["control"].edit.setText("/models/detector.pth")
    s._apply_dependencies()

    assert _dep_state(s, dlp + ("rfdetr_variant",))[1] is True
    assert _dep_state(s, dlp + ("iou_threshold",))[1] is False


def test_detect_shadows_is_greyed_below_the_threshold_it_needs(expanded_screen):
    """Every Dep states when a field IS usable, so "no effect below 127"
    is written as gte 127 - the inverted form silently did the opposite."""
    s = expanded_screen
    fgp = ("insect_tracking", "detector_properties", "fgbg_detection")

    assert _dep_state(s, fgp + ("detect_shadows",))[1] is False   # threshold 80
    _binding(s, fgp + ("movement_threshold",))["control"].set_value(200)
    s._apply_dependencies()
    assert _dep_state(s, fgp + ("detect_shadows",))[1] is True

    _binding(s, fgp + ("model",))["control"].set_current("FrameDifference")
    s._apply_dependencies()
    visible, enabled, reason = _dep_state(s, fgp + ("detect_shadows",))
    assert (visible, enabled) == (True, False)
    assert "MOG2" in reason


def test_every_dependency_reads_a_real_schema_field(expanded_screen):
    """A Dep naming a path no field declares would silently evaluate to
    None forever, hiding or greying a row with no way to recover."""
    from polytrack.config.schema import SCHEMA, GROUP_DEPS, FIELD_DEPS

    paths = {f.path for f in SCHEMA}
    bad = []
    for source, deps in list(GROUP_DEPS.items()) + list(FIELD_DEPS.items()):
        for dep in deps:
            targets = dep.path if dep.op == "any_truthy" else (dep.path,)
            bad += [(source, t) for t in targets if tuple(t) not in paths]
    assert bad == []


def test_hidden_rows_still_round_trip_their_values(expanded_screen):
    """Hiding is presentation only - a hidden field must still be saved
    exactly as it was loaded, or collapsing a section would quietly
    rewrite the user's config."""
    import yaml
    from polytrack.config.schema import SCHEMA
    from polytrack.validation.configpath import get_path

    s = expanded_screen
    original = yaml.safe_load(open(REPO_ROOT / "config" / "default.yaml"))
    s._detector_toggles["fgbg_detection"]._checked = False    # hides ~25 rows
    s._apply_dependencies()

    assert s._collect() == []
    mismatches = []
    for f in SCHEMA:
        if f.path in {("insect_tracking", "labels"), ("insect_tracking", "classes"),
                      ("flower_tracking", "labels"), ("flower_tracking", "classes"),
                      ("insect_tracking", "detectors")}:
            continue
        was = get_path(original, list(f.path))
        if was is None and not f.optional:
            continue
        now = get_path(s._config, list(f.path))
        if was != now:
            mismatches.append((f.dotted, was, now))
    assert mismatches == []


# ---------------------------------------------------------------------------
# Presets and run-time cost warnings (docs/config-ux-plan.md §4.3, §4.5)
# ---------------------------------------------------------------------------

def test_preset_sources_are_discovered_not_invented(setup_screen_cls):
    """config/sites/ is gitignored and machine-local, so the preset list
    is whatever actually exists here - never a shipped set of fabricated
    "typical windy orchard" numbers."""
    screen = setup_screen_cls(on_continue=lambda *a: None)
    presets = screen._preset_sources()

    assert all(path.exists() for _, path in presets)
    assert any(path.name == "example.yaml" for _, path in presets)
    assert len({label for label, _ in presets}) == len(presets), "duplicate preset labels"


def test_new_template_seeds_from_default_not_an_arbitrary_site_config(setup_screen_cls, tmp_path,
                                                                       monkeypatch):
    """Regression guard: "New template" used to seed from whichever
    config/sites/*.yaml sorted first, silently handing a new user another
    deployment's tuned thresholds and real paths."""
    from PySide6.QtWidgets import QFileDialog

    dest = tmp_path / "fresh.yaml"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(dest), "")))

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._new_template()

    written = yaml.safe_load(open(dest))
    default = yaml.safe_load(open(REPO_ROOT / "config" / "default.yaml"))
    assert written == default


def test_parallel_run_with_a_preview_window_asks_first(setup_screen_cls, monkeypatch):
    """Every worker opens its own window, which fails outright on a
    headless machine - so this combination must not start silently."""
    from PySide6.QtWidgets import QMessageBox

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))

    screen._num_workers.set_value(4)
    screen._config.setdefault("output", {})["show"] = True
    asked = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: (asked.append(a),
                                                      QMessageBox.StandardButton.No)[1]))

    assert screen._confirm_preview_windows() is False
    assert asked, "no warning was shown"

    # ...and stays silent when there is nothing to collide
    asked.clear()
    screen._config["output"]["show"] = False
    assert screen._confirm_preview_windows() is True
    assert asked == []

    screen._num_workers.set_value(1)
    screen._config["output"]["show"] = True
    assert screen._confirm_preview_windows() is True
    assert asked == []


def test_frame_counts_are_annotated_with_a_real_time_equivalent(setup_screen_cls, monkeypatch):
    """"detection_interval: 300" means nothing until it says "10 s at
    30 fps" (docs/config-ux-plan.md §3.5)."""
    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))
    monkeypatch.setattr(type(screen), "_probe_fps", lambda self, src: 30.0)

    screen._refresh_frame_hints("/videos")

    binding = next(b for b in screen._bindings
                   if tuple(b["path"]) == ("insect_tracking", "detection_interval"))
    row = screen._row_widget_for(binding)
    assert "10.0 s at 30 fps" in row.desc_short
    assert row.desc_label.text() == row.desc_short


def test_frame_hints_are_dropped_again_when_the_frame_rate_is_unknown(setup_screen_cls,
                                                                       monkeypatch):
    """A hint must never accumulate or go stale - re-running with no
    detectable frame rate has to restore the plain description."""
    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))
    binding = next(b for b in screen._bindings
                   if tuple(b["path"]) == ("insect_tracking", "detection_interval"))
    row = screen._row_widget_for(binding)

    monkeypatch.setattr(type(screen), "_probe_fps", lambda self, src: 30.0)
    screen._refresh_frame_hints("/videos")
    with_hint = row.desc_short

    monkeypatch.setattr(type(screen), "_probe_fps", lambda self, src: None)
    screen._refresh_frame_hints("")
    assert row.desc_short == row.desc_base
    assert row.desc_short != with_hint
    assert "fps" not in row.desc_short


def test_probe_fps_is_cached_per_source_path(setup_screen_cls):
    """_on_source_changed fires on every keystroke, so opening a video
    file each time would make the Source folder field unusable."""
    screen = setup_screen_cls(on_continue=lambda *a: None)

    assert screen._probe_fps("/definitely/not/a/real/path") is None
    assert "/definitely/not/a/real/path" in screen._fps_cache
    assert screen._probe_fps("") is None


def test_duration_hint_scales_its_units(setup_screen_cls):
    fmt = setup_screen_cls._duration_hint
    assert "ms" in fmt(15, 30)        # half a second
    assert "10.0 s" in fmt(300, 30)
    assert "min" in fmt(4000, 30)     # the flower detection interval


def test_info_marker_sits_immediately_after_the_field_name(setup_screen_cls):
    """The "i" belongs to the field name, so it must be the next widget
    after it - before the stretch. Added after the stretch instead, it
    floats to the far right of the row and reads as unrelated to the name."""
    from PySide6.QtWidgets import QLabel

    screen = setup_screen_cls(on_continue=lambda *a: None)
    screen._load_config(str(REPO_ROOT / "config" / "default.yaml"))
    binding = next(b for b in screen._bindings
                   if tuple(b["path"]) == ("insect_tracking", "detection_interval"))
    row = screen._row_widget_for(binding)

    title_row = row.layout().itemAt(0).layout().itemAt(0).layout()
    order = []
    for i in range(title_row.count()):
        w = title_row.itemAt(i).widget()
        order.append(w.text() if isinstance(w, QLabel) else "<stretch>")

    assert order == ["Detection interval", "i", "<stretch>"]
    assert row.info_marker.toolTip() == row.desc_text


def test_only_truncated_descriptions_get_an_info_marker(setup_screen_cls):
    """A description that already shows in full has nothing extra to
    reveal, so a marker there would be a promise of more that isn't."""
    screen = setup_screen_cls(on_continue=lambda *a: None)

    for g in screen._groups:
        for row in g["widgets"]:
            if getattr(row, "desc_label", None) is None:
                continue
            truncated = row.desc_short != row.desc_text
            assert (getattr(row, "info_marker", None) is not None) is truncated, (
                f"marker/truncation mismatch on {row.desc_text[:40]!r}")
