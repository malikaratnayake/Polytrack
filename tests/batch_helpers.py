"""Small synthetic videos and real runs, for the tests of whole batches."""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_clip(path: Path, frames=60, size=(480, 270)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    bg = cv2.GaussianBlur(np.random.default_rng(0).normal(120, 6, (h, w)).clip(0, 255).astype(np.uint8), (0, 0), 2)
    code = "MJPG" if path.suffix.lower() == ".avi" else "mp4v"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), 30, size, True)
    for i in range(frames):
        frame = bg.copy()
        if i >= 10:
            cv2.circle(frame, (60 + (3 * i) % (w - 120), h // 2), 9, 30, -1)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


def make_config(folder: Path, source, output, **insect) -> Path:
    cfg = yaml.safe_load((REPO_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    cfg["directories"] = {"source": str(source), "output": str(output)}
    cfg["insect_tracking"]["detectors"] = ["fgbg_detection"]
    cfg["insect_tracking"].update(insect)
    cfg["output"].update(save=False, save_insect_snapshots=False, resolution=[480, 270])
    path = folder / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def command(config, *extra) -> list[str]:
    return [sys.executable, "-m", "polytrack.main", "--config", str(config), *map(str, extra)]


def environment() -> dict:
    return {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}


def run(config, *extra, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(command(config, *extra), capture_output=True, text=True, timeout=200,
                          stdin=subprocess.DEVNULL, env=environment(), **kwargs)
