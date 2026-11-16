"""
phenology.py
============
Flower availability over time, from the flower positions every run writes
(feature N12).

For each video: how many flowers were found, their mean radius and their
total area. Flowers opening or closing, being picked, or wilting show up as
a trend in these across a day or a season, and are the denominator any
visits-per-flower rate needs.

Flower ids are assigned afresh in each video, so only aggregates (count,
size) are compared across videos, never one flower's history: following a
single flower through the season needs a cross-video flower registry,
which this does not provide.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from polytrack.outputs import parse_start_time

COLUMNS = ("video", "start_time", "flowers", "mean_radius_px", "total_area_px2")


def summarise_positions(path: Path) -> dict:
    radii = []
    with open(path, newline="") as f:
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
    for path in sorted(Path(root).rglob("*_flower_positions.csv")):
        video = path.parent.name
        start = parse_start_time(video, start_override)
        rows.append({"video": video, "start_time": start.isoformat() if start else "",
                     **summarise_positions(path)})
    rows.sort(key=lambda r: (r["start_time"] == "", r["start_time"], r["video"]))
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
