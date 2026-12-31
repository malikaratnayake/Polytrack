#!/usr/bin/env python
"""Turn a Polytrack run into analysis-ready tables.

    python tools/export_run.py --tracks <video output dir> --out export_dir --fps 30 \
        [--start 2026-05-12T09:15:30] [--mm-per-px 0.8] [--body-length-px 40]

Writes into ``--out``:
  visits.csv       one row per stay on a flower (track, flower, start, end,
                   frames, duration_s, confirmed [, start_time, site_flower])
  behaviour.csv    stationary / slow / fast segments per track
                   (needs --body-length-px)
  tracks_units.csv every detected point with mm and speed columns
                   (needs --mm-per-px or --body-length-px)
  mot.txt          MOTChallenge text, one numeric id per track
  tracks_time.csv  every detected point with an absolute timestamp
                   (needs a start time)

The start time comes from ``--start`` or from a timestamp in the output
folder's name.
"""
import argparse
import csv
from pathlib import Path

import pandas as pd

from polytrack import outputs
from polytrack.track_stitching import discover_track_csvs, video_folders
from polytrack.validation.discovery import discover_verification_rows, norm_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--start")
    ap.add_argument("--mm-per-px", type=float)
    ap.add_argument("--body-length-px", type=float)
    ap.add_argument("--flower-map", help="flower_map.csv from tools/register_flowers.py: visits then use site-wide flower ids")
    ap.add_argument("--video", help="video name as it appears in --flower-map (default: the output folder's name)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = outputs.parse_start_time(Path(args.tracks).name, args.start)

    files = discover_track_csvs(Path(args.tracks))
    if len(video_folders(Path(args.tracks))) > 1:
        ap.error("--tracks holds several videos; give one video's output folder "
                 "(polytrack export makes one table for all of them)")
    confirmed = {r["file"]: "yes" if r["verified"] else "no" for r in discover_verification_rows(Path(args.tracks))}
    site_id = {}
    if args.flower_map:
        video = args.video or Path(args.tracks).name
        with open(args.flower_map, newline="") as f:
            site_id = {r["flower_num"]: r["site_flower"] for r in csv.DictReader(f) if r["video"] == video}
    visits, behaviour, units, mot, timed = [], [], [], [], []
    for number, path in enumerate(files, start=1):
        df = pd.read_csv(path, skipinitialspace=True)
        if not {"nframe", "x", "y"}.issubset(df.columns):
            continue
        tid = path.stem
        for e in outputs.visit_events(df, args.fps, track_id=tid):
            e["confirmed"] = confirmed.get(norm_path(str(path)), "")
            if site_id:
                e["site_flower"] = site_id.get(str(e["flower"]), "")
            if start:
                e["start_time"] = outputs.add_absolute_time(pd.DataFrame({"nframe": [e["start"]]}), start, args.fps)["time"][0]
            visits.append(e)
        if args.body_length_px:
            behaviour += [dict(s, track=tid) for s in outputs.behaviour_segments(df, args.fps, args.body_length_px)]
        if args.mm_per_px or args.body_length_px:
            u = outputs.to_real_units(df, args.fps, args.mm_per_px, args.body_length_px)
            u.insert(0, "track", tid)
            units.append(u)
        mot += outputs.to_motchallenge(df, number)
        if start:
            t = outputs.add_absolute_time(df.dropna(subset=["x", "y"]), start, args.fps)
            t.insert(0, "track", tid)
            timed.append(t)

    def write(name, rows):
        if rows:
            pd.DataFrame(rows).to_csv(out / name, index=False)
    write("visits.csv", visits)
    write("behaviour.csv", behaviour)
    if units:
        pd.concat(units).to_csv(out / "tracks_units.csv", index=False)
    if timed:
        pd.concat(timed).to_csv(out / "tracks_time.csv", index=False)
    with open(out / "mot.txt", "w", newline="") as f:
        csv.writer(f).writerows(mot)
    print(f"{len(files)} tracks -> {len(visits)} visits, {len(behaviour)} behaviour segments in {out}")


if __name__ == "__main__":
    main()
