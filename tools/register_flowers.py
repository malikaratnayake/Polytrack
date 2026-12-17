#!/usr/bin/env python
"""Give flowers stable ids across all the videos of one camera position.

    python tools/register_flowers.py --runs <folder holding the video output folders> --out site_registry [--distance 40]

Writes ``site_flowers.csv`` (one row per site flower) and ``flower_map.csv``
(video, flower_num -> site_flower). Assumes the camera did not move between
these videos. See polytrack/flower_registry.py.
"""
import argparse
from pathlib import Path

from polytrack.flower_registry import build_registry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--distance", type=float, default=40.0)
    args = ap.parse_args()
    reg = build_registry(Path(args.runs), args.distance)
    reg.write(Path(args.out))
    videos = len({m[0] for m in reg.mapping})
    print(f"{videos} videos -> {len(reg.flowers)} site flowers in {args.out}")


if __name__ == "__main__":
    main()
