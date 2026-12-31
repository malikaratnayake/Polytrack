"""Named partial configs layered on top of a full config.

A preset is a YAML file holding only the keys it changes, found in
``config/presets/<name>.yaml`` or given as a path. Values merge
recursively; lists are replaced whole. The merged result goes through the
normal schema validation.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from polytrack.resources import config_dir

PRESET_DIR = config_dir() / "presets"


def deep_merge(base: dict, overlay: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_preset(name_or_path: str) -> Path:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    named = PRESET_DIR / f"{name_or_path}.yaml"
    if named.is_file():
        return named
    available = sorted(p.stem for p in PRESET_DIR.glob("*.yaml")) if PRESET_DIR.is_dir() else []
    raise SystemExit(f"Unknown preset {name_or_path!r}. Available: {', '.join(available) or 'none'}")


def apply_presets(config: dict, presets: list[str]) -> dict:
    for preset in presets or []:
        with open(resolve_preset(preset), encoding="utf-8") as f:
            config = deep_merge(config, yaml.safe_load(f) or {})
    return config
