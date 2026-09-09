"""
loader.py
=========
Schema-driven structural validation: every config key present is checked
against schema.SCHEMA for type, numeric range, and allowed choices, and
every key with no matching Field (or Field ancestor) is reported as
unknown - almost always a typo, previously invisible until the mistyped
key's `getattr(config, ..., default)` silently fell back to a default deep
inside the tracker.

This is additive to, not a replacement for, the domain-specific checks in
polytrack.main.validate_config (does the source directory exist, does a
detector's model file exist and resolve to a real backend, is at least one
detector enabled). Those checks need business logic - resolving an
"auto" architecture against a model file's own content, for instance -
that a generic type/range/choices schema has no way to express, and they
already run before any video is opened; validate_schema() below is called
from inside that same function, so both run as one startup check.
"""

from __future__ import annotations

from typing import Any

from polytrack.config.schema import SCHEMA, Field


def _get(config_dict: dict, path: tuple) -> tuple[bool, Any]:
    """(present, value) - present=False if any path segment is missing."""
    cur = config_dict
    for key in path:
        if isinstance(key, int):
            if not isinstance(cur, list) or key >= len(cur):
                return False, None
            cur = cur[key]
        else:
            if not isinstance(cur, dict) or key not in cur:
                return False, None
            cur = cur[key]
    return True, cur


def _known_prefixes() -> set[tuple]:
    """Every declared field path, plus each of its own dict-shaped
    ancestors - so a list field like jump_distance (declared as the two
    indexed Fields jump_distance[0]/[1]) registers plain "jump_distance"
    as a known terminal key, since that's the shape it actually has in a
    raw config dict."""
    known: set[tuple] = set()
    for f in SCHEMA:
        for i in range(1, len(f.path) + 1):
            prefix = f.path[:i]
            known.add(prefix[:-1] if isinstance(prefix[-1], int) else prefix)
    return known


def unknown_keys(config_dict: dict) -> list[str]:
    """Dotted paths present in config_dict with no matching schema Field."""
    known = _known_prefixes()
    found: list[str] = []

    def walk(node, path):
        if not isinstance(node, dict):
            return
        for k, v in node.items():
            p = path + (k,)
            if p in known:
                walk(v, p)
            else:
                found.append(".".join(str(x) for x in p))

    walk(config_dict, ())
    return found


def _field_types(f: Field) -> tuple[type, ...]:
    """f.type as a tuple, whether it was declared as one type (the common
    case) or a union of types (e.g. downscale_factor's `(int, str)` -
    accepts a manual factor OR the literal string "auto"; see
    docs/low-res-fgbg-plan.md §5.1)."""
    return f.type if isinstance(f.type, tuple) else (f.type,)


def _type_name(f: Field) -> str:
    return " or ".join(t.__name__ for t in _field_types(f))


def _type_matches(f: Field, value: Any) -> bool:
    types = _field_types(f)

    if isinstance(value, bool):
        # bool is a subclass of int -- only accept it where the field is
        # literally declared bool, never as a stand-in for int/float.
        return bool in types

    if isinstance(value, types):
        return True

    # A plain int (e.g. `1` not `1.0`) is fine for a float-only field.
    return float in types and int not in types and isinstance(value, int)


def _check_field(f: Field, value: Any) -> list[str]:
    errors: list[str] = []
    if value is None:
        return errors  # explicit null always means "unset, use the code default"
    if f.optional and f.type is str and value == "":
        # This codebase's own convention for optional string fields (model
        # paths, rfdetr_variant, ...): the code checks `if value:`, so ""
        # and None are already interchangeable at runtime - e.g.
        # secondary_verification.model: "" in the template itself means "no
        # secondary model". Validating "" against `choices` here would flag
        # a value the code never treats as invalid.
        return errors

    if not _type_matches(f, value):
        errors.append(f"{f.dotted}: expected {_type_name(f)}, got {type(value).__name__} ({value!r})")
        return errors

    # Range applies to whichever numeric value was actually given - for a
    # union-typed field like downscale_factor (int | "auto"), this is
    # exactly the arm the value took, not every arm the field declares.
    if f.value_range is not None and isinstance(value, (int, float)) and not isinstance(value, bool):
        lo, hi = f.value_range
        if lo is not None and value < lo:
            errors.append(f"{f.dotted}: {value} is below minimum {lo}")
        if hi is not None and value > hi:
            errors.append(f"{f.dotted}: {value} is above maximum {hi}")

    if f.choices is not None:
        if f.type is list:
            bad = [v for v in value if v not in f.choices]
            if bad:
                errors.append(f"{f.dotted}: {bad} not in allowed values {f.choices}")
        elif isinstance(value, str):
            # For a union-typed field, `choices` constrains only the
            # string arm (e.g. downscale_factor's "auto") - a numeric
            # value is validated by value_range above instead, not by
            # membership in a tuple of string choices it was never meant
            # to belong to.
            if value not in f.choices:
                errors.append(f"{f.dotted}: {value!r} not in allowed values {f.choices}")

    return errors


def type_and_range_errors(config_dict: dict) -> list[str]:
    errors: list[str] = []
    for f in SCHEMA:
        present, value = _get(config_dict, f.path)
        if present:
            errors.extend(_check_field(f, value))
    return errors


def validate_schema(config_dict: dict) -> list[str]:
    """Full structural check against SCHEMA: unknown keys plus type/range/
    choice violations for every key that is present. Returns human-readable
    error strings (empty list = clean). Takes the raw nested dict (as
    yaml.safe_load returns it), not a Config object."""
    errors = [f"unknown config key: {k}" for k in unknown_keys(config_dict)]
    errors += type_and_range_errors(config_dict)
    return errors
