"""Making a project file: used by ``polytrack init`` and by the app's New project."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from polytrack.config import project

HEADER = """\
# Polytrack project. Only settings that differ from the defaults are listed here.
# Every setting: https://github.com/malikaratnayake/Polytrack/blob/main/docs/configuration.md
"""


def model_class_names(path: str | Path) -> dict[int, str] | None:
    """{class id: name} stored in a YOLO model; None if they cannot be read."""
    if Path(path).suffix.lower() != ".pt":
        return None
    try:
        from ultralytics import YOLO
        return {int(k): str(v) for k, v in dict(YOLO(str(path)).names).items()}
    except Exception:
        return None


def label_for(name: str) -> str:
    """A class name that is safe in a file name (tracks are named after it)."""
    return re.sub(r"[^\w-]+|_", "-", name.strip()).strip("-") or "insect"


def default_output(videos: str | Path) -> Path:
    """Where results go unless told otherwise: beside the videos and named after
    them, so that two sites side by side never share one folder."""
    videos = Path(videos)
    return videos.parent / f"{videos.stem if videos.is_file() else videos.name}_results"


def settings(videos: str, output: str, model: str | None = None, labels: list[str] | None = None,
             classes: list[int] | None = None, flower_model: str | None = None,
             flower_labels: list[str] | None = None, flower_classes: list[int] | None = None) -> dict:
    """The settings that answer the three questions of a new project. Without a
    `model`, insects are found by movement alone."""
    changes: dict = {"directories": {"source": str(videos), "output": str(output)}}
    if model:
        n = len(classes)
        changes["insect_tracking"] = {
            "labels": labels, "classes": classes,
            "detector_properties": {"dl_detection": {
                "model": str(model), "detection_confidence": [0.2] * n, "detection_confidence_floor": [0.05] * n}}}
    else:
        changes["insect_tracking"] = {"detectors": ["fgbg_detection"]}
    if flower_model:
        changes["flower_tracking"] = {"track": True, "labels": flower_labels, "classes": flower_classes,
                                      "detector_properties": {"model": str(flower_model)}}
    return changes


def write(path: str | Path, changes: dict, presets: list[str] | None = None) -> None:
    """Write a project file holding `changes`, with paths inside its folder relative."""
    path = Path(path)
    data = {project.MARKER: 1, **({"presets": presets} if presets else {}), **project.relative(changes, path.parent)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(HEADER)
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
