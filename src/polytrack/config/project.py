"""Loading a run's settings, and project files that hold only what you changed.

A project file is a YAML file with ``polytrack_project: 1`` and just the
settings that differ from Polytrack's defaults::

    polytrack_project: 1
    presets: [windy_site]              # optional
    directories:
      source: videos                   # relative to this file
      output: results
    insect_tracking:
      labels: [honeybee, fly]
      classes: [0, 2]

Anything else is taken from config/default.yaml. Relative paths are relative
to the project file, so a project folder can be moved or shared.

A YAML file without that line is a complete config, read exactly as before:
nothing is filled in, because a key left out of a complete config means "use
the code's fallback", which is not always the template's value.
"""

from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path

import yaml

from polytrack.config.presets import apply_presets, deep_merge
from polytrack.resources import default_config

MARKER = "polytrack_project"
SECTIONS = ("directories", "source", "output", "insect_tracking", "flower_tracking")

_DETECTORS = ("insect_tracking", "detector_properties")
PATH_KEYS = (
    ("directories", "source"), ("directories", "output"), ("source", "compression_info"),
    (*_DETECTORS, "dl_detection", "model"), (*_DETECTORS, "secondary_verification", "model"),
    ("insect_tracking", "trait", "model_path"),
    ("flower_tracking", "detector_properties", "model"), ("flower_tracking", "annotation_directory"),
)


def read_yaml(path: str | Path) -> dict:
    """The YAML file as a dict. Raises SystemExit with a plain message."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except OSError as exc:
        raise SystemExit(f"Cannot open the config file {path}: {exc.strerror}") from None
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise SystemExit(f"The config file {path} is not valid YAML:\n{exc}") from None
    if not isinstance(data, dict):
        raise SystemExit(f"The config file {path} is not a complete Polytrack config: it has no settings in it.")
    return data


def write_yaml(path: str, data: dict) -> None:
    """Write a YAML file whole or not at all."""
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


def is_project(data: dict) -> bool:
    return MARKER in data


def _paths(config: dict):
    """(section, key) of every path that is set in `config`."""
    for keys in PATH_KEYS:
        section = config
        for key in keys[:-1]:
            section = section.get(key) if isinstance(section, dict) else None
        value = section.get(keys[-1]) if isinstance(section, dict) else None
        if isinstance(value, str) and value.strip() and not value.startswith("REPLACE_WITH_"):
            yield section, keys[-1]


def expand(data: dict, folder: Path) -> dict:
    """The complete config a project file in `folder` stands for."""
    changes = absolute({k: v for k, v in data.items() if k not in (MARKER, "presets")}, folder)
    presets = data.get("presets") or []
    base = apply_presets(read_yaml(default_config()), [presets] if isinstance(presets, str) else list(presets))
    return deep_merge(base, changes)


def load_config(path: str | Path, presets: list[str] | None = None) -> dict:
    """The complete config in `path`, a project file or a full config, with
    `presets` on top. Raises SystemExit with a plain message if unusable."""
    data = read_yaml(path)
    if is_project(data):
        data = expand(data, Path(path).expanduser().resolve().parent)
    data = apply_presets(data, presets or [])
    missing = [s for s in SECTIONS if not isinstance(data.get(s), dict)]
    if missing:
        raise SystemExit(f"The config file {path} is not a complete Polytrack config. "
                         f"Missing: {', '.join(missing)}. If it should hold only your changes, "
                         f"add the line '{MARKER}: 1'.")
    return data


def _changes(config: dict, base: dict) -> dict:
    out = {}
    for key, value in config.items():
        if key in base and value == base[key] and isinstance(value, bool) == isinstance(base[key], bool):
            continue
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            nested = _changes(value, base[key])
            if nested:
                out[key] = nested
        else:
            out[key] = value
    return out


def absolute(config: dict, folder: str | Path) -> dict:
    """A copy of `config` with every relative path resolved from `folder`."""
    config = copy.deepcopy(config)
    for section, key in _paths(config):
        section[key] = str(Path(folder).expanduser().resolve() / Path(section[key]).expanduser())
    return config


def relative(config: dict, folder: str | Path) -> dict:
    """A copy of `config` with every path inside `folder` written relative to it."""
    config, folder = copy.deepcopy(config), Path(folder).expanduser().resolve()
    for section, key in _paths(config):
        path = Path(section[key])
        if path.is_absolute() and path.is_relative_to(folder):
            section[key] = path.relative_to(folder).as_posix()
    return config


def to_project(config: dict, folder: str | Path) -> dict:
    """The project file for a complete config, to be saved in `folder`: only what
    differs from the defaults, with paths inside `folder` written relative to it."""
    return {MARKER: 1, **relative(_changes(config, read_yaml(default_config())), folder)}
