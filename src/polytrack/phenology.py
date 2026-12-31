"""Flower availability over time from the flower positions of each run.

For each video it reports how many flowers were found, their mean radius
and their total area. A trend across a day or season shows flowers opening,
closing or wilting, and gives the denominator for visits-per-flower rates.

Flower ids restart in each video, so only per-video aggregates are compared;
use flower_registry.py to follow individual flowers across videos.
``tools/flower_phenology.py`` is the command-line front end.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from polytrack.outputs import parse_start_time
from polytrack.videos import find_result_files

COLUMNS = ("video", "start_time", "flowers", "mean_radius_px", "total_area_px2")


def summarise_positions(path: Path) -> dict:
    radii = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            try:
                radii.append(float(row["radius"]))
            except (KeyError, ValueError, TypeError):
                continue
    return {
        "flowers": len(radii),
        "mean_radius_px": round(sum(radii) / len(radii), 2) if radii else None,
        "total_area_px2": round(sum(math.pi * r * r for r in radii), 1) if radii else 0.0,
    }


def build_phenology(root: Path, start_override: str | None = None) -> list[dict]:
    """One row per *_flower_positions.csv under root, in time order where a
    start time can be read from the video folder name."""
    rows = []
    for path in find_result_files(root, "*_flower_positions.csv"):
        video = path.parent.name
        start = parse_start_time(video, start_override)
        rows.append({"video": video, "start_time": start.isoformat() if start else "",
                     **summarise_positions(path)})
    rows.sort(key=lambda r: (r["start_time"] == "", r["start_time"], r["video"]))
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
