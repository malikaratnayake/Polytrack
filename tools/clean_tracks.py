#!/usr/bin/env python
"""Report duplicate tracks and write smoothed paths for an output directory.

    python tools/clean_tracks.py --tracks <video output dir> --out report_dir [--distance 12]

Writes ``<out>/duplicates.csv`` (keep, drop) and
``<out>/smoothed/<track>.csv`` (nframe, x, y, x_smooth, y_smooth,
jitter_px). The original CSVs are never modified.
"""
import argparse
import csv
from pathlib import Path

from polytrack.track_cleanup import find_duplicates, smooth_path
from polytrack.validation.mot import load_polytrack_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--distance", type=float, default=12.0)
    ap.add_argument("--window", type=int, default=5)
    args = ap.parse_args()

    by_frame = load_polytrack_dir(args.tracks)
    tracks: dict[str, dict] = {}
    for frame, items in by_frame.items():
        for tid, xy in items.items():
            tracks.setdefault(tid, {})[frame] = xy

    out = Path(args.out)
    (out / "smoothed").mkdir(parents=True, exist_ok=True)
    duplicates = find_duplicates(tracks, max_distance=args.distance)
    with open(out / "duplicates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["keep", "drop"])
        w.writerows(duplicates)
    for tid, path in tracks.items():
        smooth = smooth_path(path, args.window)
        with open(out / "smoothed" / f"{tid}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["nframe", "x", "y", "x_smooth", "y_smooth", "jitter_px"])
            for fr in sorted(path):
                sx, sy, j = smooth[fr]
                w.writerow([fr, path[fr][0], path[fr][1], round(sx, 2), round(sy, 2), round(j, 2)])
    print(f"{len(tracks)} tracks, {len(duplicates)} duplicate(s) found -> {out}")


if __name__ == "__main__":
    main()
