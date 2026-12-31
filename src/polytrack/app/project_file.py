"""The project that is open in the app: its file, its settings, its results.

No widgets here. The file is the same one the command line uses.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from polytrack.config import project as files
from polytrack.validation.configpath import get_path
from polytrack.videos import find_videos

DL = ("insect_tracking", "detector_properties", "dl_detection")


class Project:
    def __init__(self, path: str | Path):
        """Raises SystemExit with a plain message if the file cannot be used."""
        self.path = Path(path).expanduser().resolve()
        data = files.read_yaml(self.path)
        self.is_project = files.is_project(data)
        # Complete configs hold paths relative to wherever they are run from;
        # they are left as written.
        self.config = files.load_config(self.path)

    @property
    def name(self) -> str:
        return self.path.stem.replace("_", " ")

    @property
    def source(self) -> str:
        return str(self.get("directories", "source") or "")

    @property
    def output(self) -> str:
        return str(self.get("directories", "output") or "").strip()

    @property
    def results(self) -> Path | None:
        """The folder with the results of every video, if there is one."""
        folder = Path(self.output) / "Polytrack" if self.output else Path(self.source).parent / "Polytrack" \
            if Path(self.source).is_file() else Path(self.source) / "Polytrack"
        return folder if folder.is_dir() else None

    @property
    def needs_output(self) -> bool:
        """True if each sub-folder would get its own results, which cannot be shown together."""
        return not self.output and Path(self.source).is_dir() and \
            any(Path(v).parent != Path(self.source) for v in self.videos)

    @property
    def videos(self) -> list[str]:
        return find_videos(self.source).videos if self.source else []

    @property
    def finds_kinds(self) -> bool:
        """True when a model recognises the insects; False for movement only."""
        return "dl_detection" in (self.get("insect_tracking", "detectors") or [])

    @property
    def records_flowers(self) -> bool:
        return bool(self.get("flower_tracking", "track"))

    def get(self, *keys):
        return get_path(self.config, list(keys))

    def save(self, config: dict) -> None:
        """Make `config` the project's settings and write the file. Raises OSError."""
        files.write_yaml(str(self.path), files.to_project(config, self.path.parent) if self.is_project else config)
        self.config = copy.deepcopy(config)

    def fingerprint(self) -> str:
        """Changes when a setting that affects tracking does."""
        parts = {k: v for k, v in self.config.items() if k not in ("directories", "output")}
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------- what the choices in Check do to the settings

def _scaled(values, factor: float, low: float, high: float):
    many = values if isinstance(values, list) else [values]
    out = [round(min(high, max(low, float(v) * factor)), 3) for v in many]
    return out if isinstance(values, list) else out[0]


def adjusted(config: dict, sensitivity: int = 0, windy: bool = False, ignored: list[int] | None = None) -> dict:
    """`config` made to find more insects (`sensitivity` above 0) or fewer (below
    0), to put up with moving plants (`windy`), and to ignore one rectangle
    [left, top, right, bottom] in video pixels (None leaves that as it is, an
    empty list removes it). Always worked out from the same starting settings,
    so a choice can be taken back."""
    config = copy.deepcopy(config)
    insects = config["insect_tracking"]
    motion = get_path(insects, ["detector_properties", "fgbg_detection"])
    motion = motion if isinstance(motion, dict) else None
    dl = get_path(insects, ["detector_properties", "dl_detection"])
    uses_dl = isinstance(dl, dict) and "dl_detection" in (insects.get("detectors") or [])
    if sensitivity:
        steps = abs(sensitivity)
        if uses_dl:
            confidence = dl.get("detection_confidence") or [0.2]
            floor = dl.get("detection_confidence_floor") or [0.05]
            dl["detection_confidence"] = _scaled(confidence, (0.7 if sensitivity > 0 else 1.5) ** steps, 0.05, 0.9)
            if sensitivity > 0:
                dl["detection_confidence_floor"] = _scaled(floor, 0.7 ** steps, 0.02, 0.9)
        if motion is not None:
            threshold = motion.get("mog2_var_threshold", 100.0)
            motion["mog2_var_threshold"] = _scaled(threshold, (0.6 if sensitivity > 0 else 1.5) ** steps, 16.0, 600.0)
        hits = insects.get("new_track_min_hits_fgbg", 2)
        insects["new_track_min_hits_fgbg"] = max(1, hits - steps) if sensitivity > 0 else hits + 2 * steps
        if sensitivity < 0 and uses_dl:
            insects["new_track_min_hits_dl"] = insects.get("new_track_min_hits_dl", 1) + steps
    if windy and motion is not None:
        motion["mog2_var_threshold"] = max(150.0, float(motion.get("mog2_var_threshold", 100.0)))
        insects["new_track_reversal_max"] = 0.5
        if uses_dl:                       # without a model there would be nothing left to find insects with
            motion["wind_yolo_only"] = True
            motion["wind_hold_frames"] = 15
    if ignored is not None:
        zones = insects.setdefault("spatial_filtering", {})
        zones["use_exclude_zone"] = bool(ignored)
        zones["exclude_zone_coord"] = [int(v) for v in ignored] or [0, 0, 0, 0]
    return config


def set_insects(config: dict, model: str | None, labels: list[str], classes: list[int]) -> None:
    """Use `model` for `classes` (None: movement alone). Settings that hold one
    value for each class keep the values of the classes that stay."""
    insects = config["insect_tracking"]
    detectors = [d for d in insects.get("detectors") or [] if d != "dl_detection"]
    if model is None:
        insects["detectors"] = [d for d in detectors if d == "fgbg_detection"] or ["fgbg_detection"]
        return
    insects["detectors"] = ["dl_detection", *detectors]
    dl = insects.setdefault("detector_properties", {}).setdefault("dl_detection", {})
    old = insects.get("classes") or [] if dl.get("model") == model else []
    for section, key, default in ((dl, "detection_confidence", 0.2), (dl, "detection_confidence_floor", 0.05),
                                  (insects, "missing_jump_scale_by_class", insects.get("missing_jump_scale", 1.5))):
        values = section.get(key)
        if values is None and key == "missing_jump_scale_by_class":
            continue
        values = values if isinstance(values, list) else [values if values is not None else default]
        if old and len(set(values)) == 1:             # one value for all: also for a new one
            by_class, default = {}, values[0]
        else:
            by_class = dict(zip(old, values)) if len(old) == len(values) else {}
        section[key] = [by_class.get(c, default) for c in classes]
    dl["model"] = model
    insects["labels"], insects["classes"] = labels, classes


def use_annotated_flowers(config: dict) -> None:
    """Record visits with the flower positions that were made by hand."""
    config["flower_tracking"]["track"] = True


def set_flowers(config: dict, model: str | None, labels: list[str], classes: list[int]) -> None:
    flowers = config["flower_tracking"]
    flowers["track"] = model is not None
    if model is not None:
        flowers["position_source"] = "detection"
        flowers.setdefault("detector_properties", {})["model"] = model
        flowers["labels"], flowers["classes"] = labels, classes

