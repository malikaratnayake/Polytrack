"""
flower_registry.py
==================
Stable flower ids across the videos of one camera position.

Every video numbers its flowers from scratch, so "flower 3" in one video and
"flower 3" in the next are unrelated, and per-flower visit counts cannot be
added up beyond one file. The registry matches each video's flowers to the
ones already known by position (nearest within the larger of
`match_distance` and the two radii, one-to-one) and gives new ones the next
id. Positions are a running mean, so small drift averages out.

Assumes the camera does not move between the videos registered together.
Run it per site and per camera session; a camera that was re-aimed needs a
fresh registry, or every flower will be registered again as a new one.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REGISTRY_COLUMNS = ("site_flower", "cx", "cy", "radius", "videos_seen")
MAP_COLUMNS = ("video", "flower_num", "site_flower")


class FlowerRegistry:
    def __init__(self, match_distance: float = 40.0) -> None:
        self.match_distance = match_distance
        self.flowers: list[dict] = []          # site_flower, cx, cy, radius, n
        self.mapping: list[tuple[str, str, int]] = []

    def add_video(self, video: str, detections: list[dict]) -> dict[str, int]:
        """detections: dicts with flower_num, cx, cy, radius. Returns
        flower_num -> site flower id for this video."""
        result: dict[str, int] = {}
        if detections and self.flowers:
            cost = np.full((len(detections), len(self.flowers)), 1e9)
            for i, d in enumerate(detections):
                for j, f in enumerate(self.flowers):
                    dist = float(np.hypot(d["cx"] - f["cx"], d["cy"] - f["cy"]))
                    if dist <= max(self.match_distance, d["radius"], f["radius"]):
                        cost[i, j] = dist
            rows, cols = linear_sum_assignment(cost)
            matched = {i: j for i, j in zip(rows, cols) if cost[i, j] < 1e8}
        else:
            matched = {}
        for i, d in enumerate(detections):
            if i in matched:
                f = self.flowers[matched[i]]
                n = f["n"]
                for key in ("cx", "cy", "radius"):
                    f[key] = (f[key] * n + d[key]) / (n + 1)
                f["n"] = n + 1
            else:
                f = {"site_flower": len(self.flowers) + 1, "cx": d["cx"], "cy": d["cy"], "radius": d["radius"], "n": 1}
                self.flowers.append(f)
            result[str(d["flower_num"])] = f["site_flower"]
            self.mapping.append((video, str(d["flower_num"]), f["site_flower"]))
        return result

    def write(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "site_flowers.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(REGISTRY_COLUMNS)
            for fl in self.flowers:
                w.writerow([fl["site_flower"], round(fl["cx"], 1), round(fl["cy"], 1), round(fl["radius"], 1), fl["n"]])
        with open(out_dir / "flower_map.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(MAP_COLUMNS)
            w.writerows(self.mapping)


def read_positions(path: Path) -> list[dict]:
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            try:
                out.append({"flower_num": row["flower_num"], "cx": float(row["cx"]),
                            "cy": float(row["cy"]), "radius": float(row["radius"])})
            except (KeyError, ValueError, TypeError):
                continue
    return out


def build_registry(runs_root: Path, match_distance: float = 40.0) -> FlowerRegistry:
    """Register every *_flower_positions.csv under runs_root, in folder-name
    order (which is time order for timestamped names)."""
    registry = FlowerRegistry(match_distance)
    for path in sorted(Path(runs_root).rglob("*_flower_positions.csv"), key=lambda p: p.parent.name):
        registry.add_video(path.parent.name, read_positions(path))
    return registry
