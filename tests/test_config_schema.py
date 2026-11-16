"""
Ratchet tests for polytrack.config.schema (docs/refactor-plan.md phase 4).

These exist to stop the exact drift that motivated the schema: a config key
reaching the code (via a `getattr(config, "x", default)` read) and/or a
shipped config file without ever being declared in one central place. See
schema.py's own module docstring for the concrete history (four tuning
parameters that reached code + config/example.yaml but never the template
or the UI).
"""

from __future__ import annotations

import ast
import glob
from pathlib import Path

import yaml

from polytrack.config.schema import SCHEMA
from polytrack.config.loader import validate_schema, unknown_keys, type_and_range_errors

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_POLYTRACK = REPO_ROOT / "src" / "polytrack"

# Files that are not first-party config-reading code, or whose own tests
# cover their getattr usage independently (schema.py/loader.py themselves
# reference config-shaped names in docstrings/comments only, not real
# reads); trait_features.py is vendored (see its module docstring) and
# out of scope for this codebase's own config surface.
_AST_SCAN_EXCLUDE = {
    SRC_POLYTRACK / "trait_features.py",
    SRC_POLYTRACK / "config" / "schema.py",
    SRC_POLYTRACK / "config" / "loader.py",
}

# getattr(X, "name", default) is only a plausible config read if X itself
# looks config-shaped. model_config specifically is excluded: it's an
# RF-DETR model's own internal config object (detection_backends.py reads
# its patch_size/num_windows to infer the resolution divisor), not a
# polytrack YAML config - see docs/refactor-plan.md phase 4's note on this
# exact false positive.
_CONFIG_VAR_HINTS = ("config", "cfg", "conf", "props", "properties", "options")
_EXCLUDED_VARS = {"model_config"}


def _iter_config_getattr_reads():
    """Yields (file, lineno, attr_name) for every getattr(X, "name", ...)
    in src/polytrack where X looks like a config object."""
    for path in sorted(SRC_POLYTRACK.rglob("*.py")):
        if path in _AST_SCAN_EXCLUDE:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "getattr" and len(node.args) >= 2):
                continue
            target, name_arg = node.args[0], node.args[1]
            if not isinstance(name_arg, ast.Constant) or not isinstance(name_arg.value, str):
                continue  # dynamic attribute name -- can't check statically
            # Identify the "root-ish" name of the target expression.
            probe = target
            while isinstance(probe, ast.Attribute):
                probe = probe.value
            var_name = probe.id if isinstance(probe, ast.Name) else ""
            attr_chain = target.attr if isinstance(target, ast.Attribute) else var_name
            if var_name in _EXCLUDED_VARS or attr_chain in _EXCLUDED_VARS:
                continue
            haystack = (var_name + "." + (attr_chain or "")).lower()
            if not any(hint in haystack for hint in _CONFIG_VAR_HINTS):
                continue
            yield path.relative_to(REPO_ROOT), node.lineno, name_arg.value


# Every schema Field's own final path segment (the leaf key name a getattr
# read would ask for).
_DECLARED_LEAF_NAMES = {f.path[-1] for f in SCHEMA if isinstance(f.path[-1], str)}

# Every NON-final segment across all schema paths - a getattr read of one
# of these names is navigating to a sub-object (e.g.
# getattr(insect_config, "detector_properties", None) then reading further
# attributes off the result), not reading a leaf value, so it needs no
# Field of its own.
_BRANCH_NAMES = {seg for f in SCHEMA for seg in f.path[:-1] if isinstance(seg, str)}

# For every Field decomposed into per-index entries (image_size.0/.1,
# jump_distance.0/.1, resolution.0/.1), the list's own key - reading it as
# a whole list via getattr (rather than one index at a time) is legitimate.
_LIST_PARENT_NAMES = {f.path[-2] for f in SCHEMA
                       if isinstance(f.path[-1], int) and isinstance(f.path[-2], str)}

# getattr reads that are legitimately not config keys at all - runtime
# object introspection unrelated to the YAML surface, or internal plumbing
# never present in a user-authored config file. Each entry explains what
# it actually is; see docs/refactor-plan.md phase 4 for the investigation
# behind each.
_NON_CONFIG_LEAF_NAMES = {
    "patch_size",             # RF-DETR model's own config object (detection_backends.py)
    "num_windows",             # ditto
    "base_majority_ksize",     # derived by scaling.rescale_config from reference_width;
                                # never user-set YAML
    "flower_annotation_file",  # runtime plumbing main.py's cli_main() injects per video
                                # from map_annotations_to_videos() - never user-set YAML
}

# Genuinely YAML-configurable keys that are set from config but never read
# anywhere afterward - dead state, not merely undocumented (see
# docs/refactor-plan.md phase 4). Declaring these as schema Fields would
# tell a user they're tunable when the value has no observable effect;
# left out deliberately, flagged here rather than silently missed by this
# scan, pending a decision on whether to finish or remove the feature.
_DEAD_STATE_LEAF_NAMES = {
    "small_box_area_thresh",     # insect_tracker.py: feeds prev_small_dl_candidates,
    "small_box_match_distance",  # which is itself never read anywhere.
    "low_confidence_floor",      # insect_tracker.py: set, never read.
    "fg_proximity_distance",     # insect_tracker.py: set, never read.
}


def test_every_config_getattr_read_matches_a_schema_field():
    """AST-scans src/polytrack for getattr(config_like, "x", default) and
    fails if "x" isn't the leaf of any declared Field - the concrete
    regression check for the drift schema.py's docstring describes."""
    allowed = _DECLARED_LEAF_NAMES | _BRANCH_NAMES | _LIST_PARENT_NAMES | _NON_CONFIG_LEAF_NAMES | _DEAD_STATE_LEAF_NAMES
    unmatched = []
    for file, lineno, name in _iter_config_getattr_reads():
        if name not in allowed:
            unmatched.append(f"{file}:{lineno}: getattr(..., {name!r}, ...)")
    assert not unmatched, (
        "getattr(config, ...) read(s) with no matching schema.SCHEMA field "
        "(add a Field, or add to _NON_CONFIG_LEAF_NAMES above if it's not "
        "really a config key):\n" + "\n".join(unmatched)
    )


def test_schema_has_no_duplicate_paths():
    paths = [f.path for f in SCHEMA]
    dupes = {p for p in paths if paths.count(p) > 1}
    assert not dupes, f"schema.SCHEMA declares the same path more than once: {dupes}"


def test_schema_optional_fields_have_a_documented_fallback():
    """optional=True means the code has its own getattr fallback - a
    schema default of None on an optional field is fine (None already
    means 'unset' throughout this codebase), but every optional field
    must at least have `optional=True` set consistently with its help
    text describing the fallback (a light sanity check, not a proof)."""
    for f in SCHEMA:
        if f.optional:
            assert f.help, f"{f.dotted}: optional field with no help text explaining its fallback"


def _leaves(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _leaves(v, path + (k,))
    else:
        yield path


def _known_prefixes():
    known = set()
    for f in SCHEMA:
        for i in range(1, len(f.path) + 1):
            p = f.path[:i]
            known.add(p[:-1] if isinstance(p[-1], int) else p)
    return known


def test_default_yaml_every_leaf_is_declared_in_schema():
    """The inverse ratchet: every key actually present in config/default.yaml
    must trace to a schema Field (not just the other way around) - this is
    the check that would have caught config/config.yaml and schema.py
    drifting apart the way the template and the old UI bindings already had."""
    d = yaml.safe_load(open(REPO_ROOT / "config" / "default.yaml"))
    known = _known_prefixes()
    missing = [p for p in _leaves(d) if p not in known]
    assert not missing, (
        "config/default.yaml has key(s) not declared in schema.SCHEMA: "
        + ", ".join(".".join(map(str, p)) for p in missing)
    )


def test_every_shipped_config_validates_clean_against_schema():
    """config/default.yaml and config/example.yaml are always present;
    config/sites/*.yaml is a gitignored, machine-local directory of real
    run configs (see docs/refactor-plan.md phase 1) so it's included only
    when present, not required."""
    configs = [REPO_ROOT / "config" / "default.yaml", REPO_ROOT / "config" / "example.yaml"]
    configs += [Path(p) for p in sorted(glob.glob(str(REPO_ROOT / "config" / "sites" / "*.yaml")))]
    for path in configs:
        d = yaml.safe_load(open(path))
        errors = validate_schema(d)
        assert not errors, f"{path}: {errors}"


# ---------------------------------------------------------------------------
# Unit tests for polytrack.config.loader's own logic, independent of any
# real config file on disk.
# ---------------------------------------------------------------------------

def test_unknown_keys_flags_a_typo():
    d = {"insect_tracking": {"detecton_interval": 300}}
    assert "insect_tracking.detecton_interval" in unknown_keys(d)


def test_unknown_keys_accepts_every_declared_field():
    from polytrack.validation.configpath import set_path
    d = {}
    for f in SCHEMA:
        default = f.default
        if default is None:
            default = 0 if f.type in (int, float) else "" if f.type is str else False if f.type is bool else []
        set_path(d, list(f.path), default)
    assert unknown_keys(d) == []


def test_type_and_range_errors_flags_wrong_type():
    d = {"insect_tracking": {"detection_interval": "not-a-number"}}
    errors = type_and_range_errors(d)
    assert any("detection_interval" in e for e in errors)


def test_type_and_range_errors_flags_out_of_range():
    d = {"insect_tracking": {"verified_confidence_ratio_threshold": 1.5}}
    errors = type_and_range_errors(d)
    assert any("verified_confidence_ratio_threshold" in e for e in errors)


def test_type_and_range_errors_flags_bad_choice():
    d = {"output": {"log_level": "VERBOSE"}}
    errors = type_and_range_errors(d)
    assert any("log_level" in e for e in errors)


def test_optional_string_field_empty_string_is_treated_as_unset():
    """The UI historically wrote "" for an untouched optional text field
    (rfdetr_variant); the code treats "" and None identically (`if
    variant:`), so the validator must not flag it - see loader.py's
    _check_field for the rationale."""
    d = {"insect_tracking": {"detector_properties": {"dl_detection": {"rfdetr_variant": ""}}}}
    errors = type_and_range_errors(d)
    assert errors == []


def test_none_value_is_always_accepted_regardless_of_declared_type():
    d = {"insect_tracking": {"detection_interval": None}}
    assert type_and_range_errors(d) == []


def test_docs_configuration_md_is_up_to_date_with_schema():
    """docs/configuration.md (linked from README.md's Configuration
    section) is generated, not hand-maintained - see its own header. This
    is the ratchet: regenerate with `python -m polytrack.config.generate
    --emit-docs > docs/configuration.md` whenever schema.py changes."""
    from polytrack.config.generate import emit_docs

    committed = (REPO_ROOT / "docs" / "configuration.md").read_text()
    assert committed == emit_docs(), (
        "docs/configuration.md is stale - regenerate with "
        "`python -m polytrack.config.generate --emit-docs > docs/configuration.md`"
    )


# ---------------------------------------------------------------------------
# Tier ratchets (docs/config-ux-plan.md §2). The three-tier split replaced
# the original advanced=True/False flag; these keep the tiering honest as
# fields are added.
# ---------------------------------------------------------------------------

def test_every_field_declares_a_valid_tier():
    from polytrack.config.schema import TIERS

    bad = [(f.dotted, f.tier) for f in SCHEMA if f.tier not in TIERS]
    assert not bad, f"field(s) with an unknown tier (expected one of {TIERS}): {bad}"


def test_every_placeholder_default_is_essential():
    """A field whose shipped default is a REPLACE_WITH_... placeholder
    cannot run as-is, so it must be in the tier the Setup screen always
    shows - otherwise a new user can collapse away the very fields that
    stop the run from starting."""
    misfiled = [f.dotted for f in SCHEMA
                if isinstance(f.default, str) and f.default.startswith("REPLACE_WITH")
                and f.tier != "essential"]
    assert misfiled == [], (
        "placeholder-default field(s) not tiered essential: " + ", ".join(misfiled))


def test_advanced_property_is_exactly_the_expert_tier():
    """`advanced` is kept as a derived alias so the Setup screen's global
    toggle and generate.py's marker keep working; it must not drift into
    meaning anything other than "expert"."""
    for f in SCHEMA:
        assert f.advanced == (f.tier == "expert"), f.dotted


def test_essential_tier_stays_small():
    """The essential tier is the whole point of the split - it is the
    screen a new user meets. If it grows past a couple of dozen fields the
    tiering has stopped doing its job and wants re-examining, not a bigger
    number here."""
    essential = [f.dotted for f in SCHEMA if f.tier == "essential"]
    assert len(essential) <= 20, (
        f"{len(essential)} essential fields - see docs/config-ux-plan.md §2.2 "
        f"before raising this bound:\n" + "\n".join(essential))


# ---------------------------------------------------------------------------
# Union-typed fields (docs/low-res-fgbg-plan.md §5.1): a Field.type may be a
# tuple of types instead of one, e.g. downscale_factor's (int, str) - a
# manual factor OR the literal string "auto". One arm per test below.
# ---------------------------------------------------------------------------

def test_union_typed_field_accepts_each_declared_type():
    from dataclasses import replace

    from polytrack.config.loader import type_and_range_errors

    union_fields = [f for f in SCHEMA if isinstance(f.type, tuple)]
    assert union_fields, "expected at least one union-typed field (downscale_factor)"
    for f in union_fields:
        d = {}
        from polytrack.validation.configpath import set_path
        set_path(d, list(f.path), f.default)
        assert type_and_range_errors(d) == [], f"{f.dotted}: default {f.default!r} should validate clean"


def test_downscale_factor_accepts_a_manual_int():
    d = {"insect_tracking": {"detector_properties": {"fgbg_detection": {"downscale_factor": 2}}}}
    assert type_and_range_errors(d) == []


def test_downscale_factor_accepts_auto():
    d = {"insect_tracking": {"detector_properties": {"fgbg_detection": {"downscale_factor": "auto"}}}}
    assert type_and_range_errors(d) == []


def test_downscale_factor_rejects_an_unrecognised_string():
    d = {"insect_tracking": {"detector_properties": {"fgbg_detection": {"downscale_factor": "half"}}}}
    errors = type_and_range_errors(d)
    assert any("downscale_factor" in e for e in errors)


def test_downscale_factor_rejects_a_sub_1_int():
    d = {"insect_tracking": {"detector_properties": {"fgbg_detection": {"downscale_factor": 0}}}}
    errors = type_and_range_errors(d)
    assert any("downscale_factor" in e for e in errors)


def test_downscale_factor_rejects_bool():
    d = {"insect_tracking": {"detector_properties": {"fgbg_detection": {"downscale_factor": True}}}}
    errors = type_and_range_errors(d)
    assert any("downscale_factor" in e for e in errors)
