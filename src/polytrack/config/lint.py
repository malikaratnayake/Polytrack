"""
lint.py
=======
Plain-language warnings about a config that is legal but probably not what
its author meant (report item 21). validate_schema() rejects what is
impossible; this module flags what is merely suspicious: settings that do
nothing in the chosen mode, ranges that contradict each other, and options
that need something else switched on.

    python -m polytrack.config.lint my_config.yaml

Each finding is (level, dotted.path, message). "warn" means the run will
not do what the setting says; "info" means the setting is harmless but
inert. Nothing here changes a config.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from polytrack.validation.configpath import get_path

IT = ("insect_tracking",)
FG = IT + ("detector_properties", "fgbg_detection")
DL = IT + ("detector_properties", "dl_detection")


def _g(cfg: dict, path: tuple, default=None):
    value = get_path(cfg, list(path))
    return default if value is None else value


def lint(cfg: dict) -> list[tuple[str, str, str]]:
    findings: list[tuple[str, str, str]] = []

    def add(level: str, path: tuple, message: str) -> None:
        findings.append((level, ".".join(map(str, path)), message))

    detectors = _g(cfg, IT + ("detectors",), []) or []
    fgbg_on = "fgbg_detection" in detectors
    dl_on = "dl_detection" in detectors

    model = _g(cfg, FG + ("model",), "MOG2")
    model = model[0] if isinstance(model, list) and model else model
    thr = _g(cfg, FG + ("movement_threshold",), 80)
    downscale = _g(cfg, FG + ("downscale_factor",), 1)
    if fgbg_on and model == "MOG2" and downscale == 1:
        findings.append(("info", ".".join(FG + ("movement_threshold",)),
                         "With MOG2 at downscale_factor 1, movement_threshold acts on an already yes/no mask, so any "
                         "value below 255 behaves identically. To make motion detection more or less sensitive change "
                         "mog2_var_threshold. (It does matter when downscale_factor is above 1: the full-resolution "
                         "re-check uses it.)"))
    if fgbg_on and _g(cfg, FG + ("detect_shadows",), False) and thr < 127:
        add("info", FG + ("detect_shadows",),
            "detect_shadows only changes anything when movement_threshold is 127 or more; "
            "at the current value it costs time and changes nothing.")

    if fgbg_on and _g(cfg, FG + ("wind_yolo_only",), False) and not dl_on:
        add("warn", FG + ("wind_yolo_only",),
            "Wind mode hands decisions to the AI detector, but dl_detection is not enabled, so it does nothing.")

    lo, hi = _g(cfg, IT + ("min_blob_area",)), _g(cfg, IT + ("max_blob_area",))
    if lo is not None and hi is not None and lo >= hi:
        add("warn", IT + ("max_blob_area",), "max_blob_area is not larger than min_blob_area; nothing can pass.")

    jump = _g(cfg, IT + ("jump_distance",), [])
    if isinstance(jump, list) and len(jump) >= 2 and jump[1] < jump[0]:
        add("warn", IT + ("jump_distance",),
            "The second jump_distance (AI detector) is smaller than the first (motion); the stricter "
            "detector gets the tighter reach, which is usually backwards.")

    conf = _g(cfg, DL + ("detection_confidence",))
    floor = _g(cfg, DL + ("detection_confidence_floor",))
    if isinstance(conf, list) and isinstance(floor, list):
        for i, (c, f) in enumerate(zip(conf, floor)):
            if f > c:
                findings.append(("warn", ".".join(map(str, DL + ("detection_confidence_floor", i))),
                                 f"The inference floor ({f}) is above the confidence ({c}); "
                                 "every detection would be discarded before it is judged."))

    if _g(cfg, DL + ("native_crops",), False) and not dl_on:
        add("warn", DL + ("native_crops",), "native_crops needs dl_detection to be enabled.")

    if _g(cfg, IT + ("reference_fps",)) and not _g(cfg, IT + ("reference_width",)):
        add("info", IT + ("reference_fps",),
            "reference_fps rescales frame counts only. If cameras also differ in resolution, set reference_width too.")
    if _g(cfg, IT + ("reference_width",)) is None and fgbg_on:
        add("info", IT + ("reference_width",),
            "reference_width is not set, so pixel and area settings apply as written to every video. "
            "Set it (and run tools/calibrate.py) to reuse one config across cameras and resolutions.")

    iou = _g(cfg, DL + ("iou_threshold",))
    arch = str(_g(cfg, DL + ("architecture",), "auto")).lower()
    if dl_on and iou is not None and float(iou) == 0 and "rfdetr" not in arch and "rf-detr" not in arch:
        add("info", DL + ("iou_threshold",),
            "A detector NMS IoU of 0 drops any box that touches a stronger one, so two insects side by side "
            "(for example on one flower) can be merged into one. 0.45-0.7 is the usual range for YOLO.")
    if _g(cfg, IT + ("lowconf_fill",), False) and not dl_on:
        add("warn", IT + ("lowconf_fill",), "lowconf_fill uses weak AI-detector boxes, but dl_detection is not enabled.")
    if int(_g(cfg, IT + ("dl_unverified_interval",), 1) or 1) > 1 and not dl_on:
        add("info", IT + ("dl_unverified_interval",), "dl_unverified_interval does nothing without dl_detection.")
    model_path = _g(cfg, DL + ("model",))
    if dl_on and isinstance(model_path, str) and not Path(model_path).expanduser().exists():
        add("info", DL + ("model",), f"The detector model file does not exist on this machine: {model_path}")

    detection_interval = _g(cfg, IT + ("detection_interval",))
    if dl_on and not fgbg_on and detection_interval:
        add("info", IT + ("detection_interval",),
            "With the AI detector running on every frame (no motion detection), the periodic sweep adds nothing.")

    ratio = _g(cfg, IT + ("verified_confidence_ratio_threshold",))
    if dl_on and ratio is not None and ratio > 0.5:
        add("info", IT + ("verified_confidence_ratio_threshold",),
            "A threshold above 0.5 asks for most of a track to be DL-confirmed; tracks the detector only "
            "sees now and then will all land in unverified/. Labelled data usually favours a much lower value.")
    return findings


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    with open(argv[0]) as f:
        findings = lint(yaml.safe_load(f))
    for level, path, message in findings:
        print(f"[{level}] {path}: {message}")
    if not findings:
        print("No findings.")
    return 1 if any(level == "warn" for level, _, _ in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
