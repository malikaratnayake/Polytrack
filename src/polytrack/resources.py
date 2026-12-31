"""Files that come with Polytrack: config templates, presets, the trait model.

They live in ``config/`` and ``models/`` of the repository. A normal
``pip install`` copies them into the package (see ``[tool.setuptools]`` in
pyproject.toml); from a clone they are used where they are.
"""

from __future__ import annotations

from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
_REPO = _PACKAGE.parents[1]


def _first(*candidates: Path) -> Path:
    return next((c for c in candidates if c.exists()), candidates[-1])


def config_dir() -> Path:
    """The folder with default.yaml, example.yaml and presets/."""
    return _first(_PACKAGE / "_data" / "config", _REPO / "config")


def default_config() -> Path:
    return config_dir() / "default.yaml"


def trait_model() -> Path:
    name = "xgboost_prauc.ubj"
    return _first(_PACKAGE / "_data" / "trait" / name, _REPO / "models" / "trait" / name)


def user_config_dir() -> Path:
    """Where a user's own configs go: config/sites in a clone, otherwise a
    Polytrack folder in their home."""
    return _REPO / "config" / "sites" if (_REPO / "config" / "default.yaml").exists() else Path.home() / "Polytrack"


def tools_dir() -> Path:
    return _first(_PACKAGE / "_data" / "tools", _REPO / "tools")
