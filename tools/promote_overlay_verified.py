#!/usr/bin/env python3
"""
promote_overlay_verified.py
===========================
Promotes tracks that were drawn as solid red ("verified") lines in the
output video but were saved to unverified/ and left out of the track plot.

Why they disagree
-----------------
The video overlay marks an FGBG-born track verified the moment a single DL
detection clears detection_confidence (insect_recorder.dl_confirmed_tracks).
The saved outputs are decided later in Recorder.save_track, which also
requires dl/(dl+fgbg) >= verified_confidence_ratio_threshold and rejects
stationary tracks with a 100% DL ratio. Tracks that pass the first test but
fail the second are red in the video yet land in unverified/.

dl_confirmed_tracks is not persisted, so this script reconstructs it from
the saved track CSVs: a track "was red in the video" if

  * its first detected record came from FGBG (detection_method != "dl"),
    i.e. it was FGBG-born - DL-born tracks are only drawn as thin coloured
    lines, never red, and
  * it has at least one "dl" record later on (the DL hit that flipped it
    to verified).

For every such track listed as verification=False in
<video>_verification_Info.csv the script:
  1. moves the track CSV (plus -post_processed.csv and _img.png, if present)
     from unverified/ into the station directory,
  2. sets verification=True and strips the unverified/ prefix in
     <video>_verification_Info.csv (a .bak copy is kept),
  3. regenerates <video>-track_plot.jpg (solid lines = track CSVs found in the
     verified/station directory itself; dashed = unverified rows), using
     the same styling as Recorder.plot_track_summary.

Usage
-----
    python tools/promote_overlay_verified.py OUTPUT_DIR [--dry-run]
    python tools/promote_overlay_verified.py PARENT_DIR --recursive
    python tools/promote_overlay_verified.py OUTPUT_DIR --plot-only   # redo plots only
    python tools/promote_overlay_verified.py OUTPUT_DIR --video path/to/video.mp4
    python tools/promote_overlay_verified.py OUTPUT_DIR --width 1920 --height 1080

OUTPUT_DIR is the per-video directory containing "<name>_verification_Info.csv".

Plot size: taken from --width/--height, else from the source video (--video,
or <name>.<ext> next to / above OUTPUT_DIR), else the extent of the track
coordinates (with a warning - axes will not match the video frame).
--flower-border should match flower_detection.border_extension used for the
run (default 1.0).
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV", ".AVI", ".MKV")


# --------------------------------------------------------------------------
# Candidate detection
# --------------------------------------------------------------------------

def read_track(path: Path) -> list[dict]:
    """Rows of a track CSV as dicts keyed by the stripped header names."""
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader, [])]
        return [dict(zip(header, row)) for row in reader if row]


def was_red_in_video(track_path: Path) -> bool:
    rows = [r for r in read_track(track_path) if r.get("x", "") not in ("", "None")]
    if not rows:
        return False
    methods = [r.get("detection_method", "") for r in rows]
    return methods[0] != "dl" and "dl" in methods[1:]


def find_info_file(station_dir: Path) -> Path | None:
    matches = sorted(station_dir.glob("*_verification_Info.csv"))
    return matches[0] if matches else None


# --------------------------------------------------------------------------
# Bookkeeping
# --------------------------------------------------------------------------

def promote_station(station_dir: Path, dry_run: bool) -> tuple[int, Path | None]:
    info_path = find_info_file(station_dir)
    if info_path is None:
        print(f"  [skip] no *_verification_Info.csv in {station_dir}")
        return 0, None

    with open(info_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    moved = 0
    for row in rows:
        name = row.get("filename") or ""
        if row.get("verification") == "True" or not name.startswith("unverified/"):
            continue
        old_csv = station_dir / name
        if not old_csv.exists():
            print(f"  [skip] missing file: {old_csv}")
            continue
        if not was_red_in_video(old_csv):
            continue
        new_csv = station_dir / old_csv.name
        if new_csv.exists():
            print(f"  [skip] destination exists: {new_csv}")
            continue

        stem = old_csv.stem
        companions = [old_csv, old_csv.with_name(f"{stem}-post_processed.csv"),
                      old_csv.with_name(f"{stem}_img.png")]
        print(f"  {'would promote' if dry_run else 'promote'}: {name} "
              f"(dl_confirmed_ratio={row.get('dl_confirmed_ratio') or 'n/a'})")
        if not dry_run:
            for src in companions:
                if src.exists():
                    shutil.move(str(src), str(station_dir / src.name))
            row["filename"] = new_csv.name
            row["verification"] = "True"
        moved += 1

    if moved and not dry_run:
        shutil.copy2(info_path, info_path.with_suffix(".csv.bak"))
        tmp = info_path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(info_path)
    return moved, info_path


# --------------------------------------------------------------------------
# Track plot (mirrors Recorder.plot_track_summary)
# --------------------------------------------------------------------------

def video_size(station_dir: Path, video_name: str, video_arg: Path | None) -> tuple[int, int] | None:
    candidates = [video_arg] if video_arg else [
        d / f"{video_name}{ext}" for d in (station_dir, station_dir.parent) for ext in VIDEO_EXTS
    ]
    try:
        import cv2
    except ImportError:
        return None
    for c in candidates:
        if c and c.exists():
            cap = cv2.VideoCapture(str(c))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if w > 0 and h > 0:
                return w, h
    return None


def load_xy(path: Path) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 3 or row[1] == "" or row[2] == "":
                continue
            try:
                xs.append(float(row[1]))
                ys.append(float(row[2]))
            except ValueError:
                continue
    return xs, ys


def regenerate_plot(station_dir: Path, info_path: Path, size: tuple[int, int] | None,
                    flower_border: float) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    video_name = info_path.name[: -len("_verification_Info.csv")]
    # Solid lines = track CSVs physically in the verified (station) directory,
    # regardless of what verification_Info.csv says. Dashed = unverified rows.
    track_re = re.compile(rf"^{re.escape(station_dir.name)}_.+_\d+\.csv$")
    verified = sorted(p.name for p in station_dir.iterdir() if p.is_file() and track_re.match(p.name))
    low_conf = []
    with open(info_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            name = row.get("filename")
            if not name or name in verified:
                continue
            if row.get("verification") == "True":
                verified.append(name)
            elif (row.get("confidence") or "").lower() not in ("", "nan", "none"):
                low_conf.append(name)
    if not verified and not low_conf:
        print("  [plot] nothing to plot")
        return None

    tracks = {n: load_xy(station_dir / n) for n in verified + low_conf if (station_dir / n).exists()}
    if size is None:
        all_x = [x for xs, _ in tracks.values() for x in xs]
        all_y = [y for _, ys in tracks.values() for y in ys]
        if not all_x:
            return None
        size = (int(max(all_x)) + 1, int(max(all_y)) + 1)
        print("  [plot] WARNING: video size unknown (use --video or --width/--height); "
              "axes are fitted to track extent")
    width, height = size

    fig_h = 6.0
    fig, ax = plt.subplots(figsize=(max(6.0, fig_h * width / height), fig_h))

    def plot(name: str, linestyle: str, alpha: float, annotate: bool, is_verified: bool) -> None:
        xs, ys = tracks.get(name, ([], []))
        if not xs:
            return
        ax.plot(xs, ys, linewidth=1.0 if is_verified else 0.5, alpha=alpha, linestyle=linestyle)
        if is_verified:
            ax.scatter(xs, ys, s=8, alpha=max(0.3, alpha - 0.1))
        if annotate:
            ax.annotate(Path(name).stem.split("_")[-1], (xs[-1], ys[-1]),
                        textcoords="offset points", xytext=(4, -4), fontsize=8)

    for name in verified:
        plot(name, "-", 0.7, True, True)
    for name in low_conf:
        plot(name, "--", 0.5, False, False)

    flowers = station_dir / f"{station_dir.name}_flower_positions.csv"
    if flowers.exists():
        with open(flowers, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) < 5:
                    continue
                try:
                    cx, cy, r = float(row[2]), float(row[3]), float(row[4]) * flower_border
                except ValueError:
                    continue
                ax.add_patch(plt.Circle((cx, cy), r, fill=False, edgecolor="orange", linewidth=1.5))

    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"{video_name} verified tracks")
    out = station_dir / f"{video_name}-track_plot.jpg"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", type=Path)
    p.add_argument("--recursive", action="store_true",
                   help="Treat PATH as a parent and process every sub-directory holding a *_verification_Info.csv")
    p.add_argument("--dry-run", action="store_true", help="Report only; touch nothing")
    p.add_argument("--video", type=Path, help="Source video (for plot dimensions)")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--flower-border", type=float, default=1.0)
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--plot-only", action="store_true",
                   help="Skip promotion; just regenerate track_plot.jpg from the current verification_Info.csv")
    args = p.parse_args()

    if args.recursive:
        stations = sorted({i.parent for i in args.path.rglob("*_verification_Info.csv")})
    else:
        stations = [args.path]

    total = 0
    for station in stations:
        print(f"{station}")
        if args.plot_only:
            moved, info_path = 0, find_info_file(station)
        else:
            moved, info_path = promote_station(station, args.dry_run)
        total += moved
        if (moved or args.plot_only) and not args.dry_run and not args.no_plot and info_path is not None:
            video_name = info_path.name[: -len("_verification_Info.csv")]
            size = (args.width, args.height) if args.width and args.height else \
                video_size(station, video_name, args.video)
            out = regenerate_plot(station, info_path, size, args.flower_border)
            if out:
                print(f"  [plot] wrote {out}")

    print(f"\n{'Would promote' if args.dry_run else 'Promoted'} {total} track(s) "
          f"across {len(stations)} station dir(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
