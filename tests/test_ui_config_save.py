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
    bound_paths |= {p[:-1] for p in bound_paths if p and isinstance(p[-1], int)}

    missing = [f.dotted for f in SCHEMA
               if f.path not in bound_paths and f.path[:-1] not in bound_paths
               and f.path not in custom_ui_paths]
    assert missing == []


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
