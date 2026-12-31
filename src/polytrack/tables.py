"""The spreadsheets of a run: visits.csv and summary.csv.

``visits.csv`` has one row per stay of an insect on a flower. ``summary.csv``
has one row per video and species, including videos in which nothing was seen.
Both cover every video in the results folder, are derived from the track files,
and can be made again at any time with ``polytrack export``.

Each insect is counted once: where a video has stitched tracks, those are used
instead of the originals.
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

from polytrack.run_summary import output_is_finished, read_summary, stopped_early
from polytrack.validation.discovery import discover_verification_rows
from polytrack.videos import STITCH_MAP, find_result_files

VISIT_COLUMNS = ("video", "insect", "species", "confirmed", "flower", "flower_species",
                 "start_s", "end_s", "seconds", "start_time", "start_frame", "end_frame")
SUMMARY_COLUMNS = ("video", "status", "species", "insects", "insects_unconfirmed",
                   "visits", "visits_unconfirmed", "visit_seconds", "video_minutes")

GUIDE_NAME = "ABOUT_THESE_TABLES.txt"
GUIDE = """\
visits.csv and summary.csv, made by Polytrack
=============================================

These tables are made again after every run, so keep your own work in a copy.
To make them yourself:  polytrack export <this folder>

PLEASE NOTE: visit counts are provisional in this version. An insect that only
flies over a flower can be counted as a visit, and one real visit can be split
in two when the insect is lost from sight for a moment. Check a sample against
the video before you publish.

"Confirmed" means the insect detector recognised the insect often enough.
Unconfirmed tracks may be shadows, leaves or insects the detector was unsure
about. With motion detection alone, nothing can be confirmed.

visits.csv: one row for each stay on a flower
  video            the video, with its sub-folder if there is one
  insect           the insect's track in that video. An insect that leaves and
                   comes back gets a new one
  species          as named in your settings
  confirmed        yes or no
  flower           the flower's number in that video
  flower_species   as named in your settings
  start_s, end_s   seconds from the start of the video
  seconds          how long the stay lasted
  start_time       date and time, if the video's file name contains them
  start_frame, end_frame   the same moments as frame numbers

summary.csv: one row for each video and species
  video            as above
  status           finished; incomplete (the video could not be read to its
                   end); or not finished (its counts are left empty)
  species          empty if no insects were found
  insects          confirmed tracks. This is not the number of individuals
  insects_unconfirmed   the other tracks
  visits, visits_unconfirmed   stays on flowers by confirmed / other tracks
  visit_seconds    total time on flowers, confirmed tracks only
  video_minutes    how much video was tracked
"""


def _video_folders(root: Path) -> list[Path]:
    return [p.parent for p in find_result_files(root, "config_copy.yaml")]


def _tracks(folder: Path) -> list[dict]:
    """The tracks to count for one video: path, insect, species, confirmed."""
    from polytrack.track_stitching import STITCHED_DIRNAME, _parse_species
    stitched = folder / STITCHED_DIRNAME
    rows = discover_verification_rows(stitched if (stitched / STITCH_MAP).exists() else folder)
    tracks = {}
    for row in rows:
        if Path(row["info_path"]).parent not in (folder, stitched):
            continue                     # another video's folder inside this one
        path = Path(row["file"])
        name = path.stem
        tracks[row["file"]] = {
            "path": path,
            "insect": name[len(folder.name) + 1:] if name.startswith(folder.name + "_") else name,
            "species": _parse_species(name, folder.name) or "",
            "confirmed": "yes" if row["verified"] else "no",
        }
    return list(tracks.values())


def _flower_species(folder: Path) -> dict[str, str]:
    """{flower number: species name}. The flower files hold the model's class
    number; the names are in the settings the video ran with."""
    import yaml
    try:
        settings = yaml.safe_load((folder / "config_copy.yaml").read_text(encoding="utf-8")) or {}
        flowers = settings.get("flower_tracking") or {}
        names = {str(c): str(n) for c, n in zip(flowers.get("classes") or [], flowers.get("labels") or [])}
    except (OSError, ValueError, AttributeError, yaml.YAMLError):
        names = {}
    species = {}
    for path in folder.glob("*_flower_positions.csv"):
        with open(path, newline="") as f:
            for row in csv.DictReader(f, skipinitialspace=True):
                value = (row.get("species") or "").strip().removesuffix(".0")
                species[(row.get("flower_num") or "").strip().removesuffix(".0")] = names.get(value, value)
    return species


def _fps(folder: Path) -> float:
    check = (read_summary(folder).get("stats") or {}).get("video_check") or {}
    return float(check.get("fps") or 0)


def _visits(folder: Path, name: str) -> list[dict]:
    import pandas as pd
    from datetime import timedelta

    from polytrack import outputs
    from polytrack.track_stitching import STITCH_METHOD

    fps = _fps(folder) or 30.0
    start = outputs.parse_start_time(folder.name)
    flowers = _flower_species(folder)
    visits = []
    for track in _tracks(folder):
        try:
            df = pd.read_csv(track["path"], skipinitialspace=True)
        except (OSError, ValueError):
            continue
        if not {"nframe", "x", "y", "flower"}.issubset(df.columns):
            continue
        if "detection_method" in df.columns:
            # Rows that bridge a stitched gap have no flower. An insect on the
            # same flower before and after stayed there: one visit, not two.
            bridge = df["detection_method"] == STITCH_METHOD
            flower = df["flower"].astype(str)
            before, after = flower.mask(bridge).ffill(), flower.mask(bridge).bfill()
            df["flower"] = flower.where(~bridge, before.where(before == after))
        for e in outputs.visit_events(df, fps):
            seconds = (e["start"] - 1) / fps
            visits.append({
                "video": name, "insect": track["insect"], "species": track["species"],
                "confirmed": track["confirmed"], "flower": e["flower"],
                "flower_species": flowers.get(e["flower"], ""),
                "start_s": round(seconds, 2), "end_s": round(e["end"] / fps, 2),
                "seconds": round(e["duration_s"], 2),
                "start_time": (start + timedelta(seconds=seconds)).isoformat(timespec="seconds") if start else "",
                "start_frame": e["start"], "end_frame": e["end"],
            })
    return sorted(visits, key=lambda v: (v["start_frame"], v["insect"]))


def _summary(folder: Path, name: str, visits: list[dict]) -> list[dict]:
    if not output_is_finished(folder):
        return [{"video": name, "status": "not finished"}]
    stats = read_summary(folder).get("stats") or {}
    fps = _fps(folder)
    minutes = round(stats["frames_read"] / fps / 60, 2) if fps and stats.get("frames_read") else ""
    common = {"video": name, "status": "incomplete" if stopped_early(stats) else "finished", "video_minutes": minutes}
    counts: dict[str, dict] = defaultdict(lambda: dict.fromkeys(SUMMARY_COLUMNS[3:8], 0))
    for track in _tracks(folder):
        counts[track["species"]]["insects" if track["confirmed"] == "yes" else "insects_unconfirmed"] += 1
    for visit in visits:
        row = counts[visit["species"]]
        if visit["confirmed"] == "yes":
            row["visits"] += 1
            row["visit_seconds"] = round(row["visit_seconds"] + float(visit["seconds"]), 2)
        else:
            row["visits_unconfirmed"] += 1
    if not counts:
        counts[""]                       # a video without insects is a result too
    return [{**common, "species": species, **row} for species, row in sorted(counts.items())]


def _write(path: Path, columns, rows: list[dict]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _own_visits(folder: Path, name: str, rebuild: bool) -> list[dict]:
    """One video's visits, from its own visits.csv if that is up to date, so
    that adding a video to a large results folder stays quick."""
    from polytrack.track_stitching import STITCHED_DIRNAME
    path = folder / "visits.csv"
    if not rebuild:
        inputs = [*folder.glob("*_verification_Info.csv"), folder / "run_summary.json",
                  folder / STITCHED_DIRNAME / STITCH_MAP]
        newest = max((p.stat().st_mtime for p in inputs if p.exists()), default=0)
        try:
            if path.stat().st_mtime >= newest:
                with open(path, newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    if tuple(reader.fieldnames or ()) == VISIT_COLUMNS:
                        return [{**row, "video": name} for row in reader]
        except OSError:
            pass
    visits = _visits(folder, name)
    _write(path, VISIT_COLUMNS, visits)
    return visits


def write_tables(root: str | Path, out: str | Path | None = None, rebuild: bool = False) -> dict:
    """Write visits.csv, summary.csv and the guide for every video below `root`
    into `out` (default: `root`). Returns {"videos", "visits", "folder"}. Raises
    OSError if a table cannot be written, for example because it is open in Excel."""
    root = Path(root)
    out = Path(out) if out else root
    out.mkdir(parents=True, exist_ok=True)
    folders = _video_folders(root)
    visits, summary = [], []
    for folder in folders:
        name = folder.name if folder == root else folder.relative_to(root).as_posix()
        own = _own_visits(folder, name, rebuild) if output_is_finished(folder) else []
        visits += own
        summary += _summary(folder, name, own)
    _write(out / "visits.csv", VISIT_COLUMNS, visits)
    _write(out / "summary.csv", SUMMARY_COLUMNS, summary)
    (out / GUIDE_NAME).write_text(GUIDE, encoding="utf-8")
    return {"videos": len(folders), "visits": len(visits), "folder": str(out)}
