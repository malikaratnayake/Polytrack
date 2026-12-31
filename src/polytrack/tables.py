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
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from polytrack.run_summary import output_is_finished, read_summary, stopped_early
from polytrack.validation.discovery import apply_saved_labels, discover_verification_rows
from polytrack.videos import STITCH_MAP, find_result_files

VISIT_COLUMNS = ("video", "insect", "species", "confirmed", "flower", "flower_species",
                 "start_s", "end_s", "seconds", "start_time", "start_frame", "end_frame")
SUMMARY_COLUMNS = ("video", "status", "species", "insects", "insects_unconfirmed",
                   "visits", "visits_unconfirmed", "visit_seconds", "video_minutes", "removed_in_review")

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
about. With motion detection alone, nothing can be confirmed automatically.

Your answers in the app's Review step count: "Insect" makes a track confirmed,
"Unsure" makes it unconfirmed, and "Not an insect" removes the track and its
visits from both tables.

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
                   end); not finished; or same video as ... (the same
                   recording is in the results twice, and counted once). The
                   last two have empty counts
  species          empty if no insects were found
  insects          confirmed tracks. This is not the number of individuals
  insects_unconfirmed   the other tracks
  visits, visits_unconfirmed   stays on flowers by confirmed / other tracks
  visit_seconds    total time on flowers, confirmed tracks only
  video_minutes    how much video was tracked
  removed_in_review   tracks you marked as not an insect; not counted above
"""


def _video_folders(root: Path) -> list[Path]:
    return [p.parent for p in find_result_files(root, "config_copy.yaml")]


def _tracks(folder: Path) -> list[dict]:
    """The tracks of one video: path, insect, species, confirmed, and the answer
    given in Review ("insect", "not_insect", "unsure" or "")."""
    from polytrack.track_stitching import _parse_species, stitched_folder
    stitched = stitched_folder(folder)
    rows = discover_verification_rows(stitched or folder)
    joined = _answers_for_joined_tracks(folder, stitched) if stitched else {}
    tracks = {}
    for row in rows:
        if Path(row["info_path"]).parent not in (folder, stitched):
            continue                     # another video's folder inside this one
        path = Path(row["file"])
        name = path.stem
        answer = row["human_label"] or joined.get(name)
        tracks[row["file"]] = {
            "path": path,
            "file": path.relative_to(folder.resolve()).as_posix(),
            "insect": name[len(folder.name) + 1:] if name.startswith(folder.name + "_") else name,
            "species": _parse_species(name, folder.name) or "",
            "confirmed": "yes" if answer == "insect" or (row["verified"] and answer != "unsure") else "no",
            "answer": answer or "",
        }
    return list(tracks.values())


def _answers_for_joined_tracks(folder: Path, stitched: Path) -> dict[str, str]:
    """{stitched track: answer} from answers given to the original tracks before
    they were joined, where those agree."""
    given = {Path(r["file"]).stem: r["human_label"] for r in discover_verification_rows(folder)
             if r["human_label"] in ("insect", "not_insect", "unsure")}
    if not given:
        return {}
    parts = defaultdict(set)
    with open(stitched / STITCH_MAP, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["old_id"] in given:
                parts[row["new_id"]].add(given[row["old_id"]])
    # "Unsure" about one part says nothing against a clear answer about another.
    clear = {track: answers - {"unsure"} or answers for track, answers in parts.items()}
    return {track: next(iter(answers)) for track, answers in clear.items() if len(answers) == 1}


def _settings(folder: Path) -> dict:
    """The settings the video ran with."""
    import yaml
    try:
        settings = yaml.safe_load((folder / "config_copy.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    return settings if isinstance(settings, dict) else {}


def _flower_species(folder: Path) -> dict[str, str]:
    """{flower number: species name}. The flower files hold the model's class
    number; the names are in the settings the video ran with."""
    flowers = _settings(folder).get("flower_tracking") or {}
    names = {str(c): str(n) for c, n in zip(flowers.get("classes") or [], flowers.get("labels") or [])}
    species = {}
    for path in folder.glob("*_flower_positions.csv"):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, skipinitialspace=True):
                value = (row.get("species") or "").strip().removesuffix(".0")
                species[(row.get("flower_num") or "").strip().removesuffix(".0")] = names.get(value, value)
    return species


def _fps(folder: Path) -> float:
    check = (read_summary(folder).get("stats") or {}).get("video_check") or {}
    return float(check.get("fps") or 0)


def _visits(folder: Path, tracks: list[dict]) -> list[dict]:
    """The stays on flowers. Also notes in `tracks` when each track started and ended."""
    import pandas as pd
    from datetime import timedelta

    from polytrack import outputs
    from polytrack.track_stitching import STITCH_METHOD

    fps = _fps(folder)                   # unknown: the times are left empty
    start = outputs.parse_start_time(folder.name)
    flowers = _flower_species(folder)
    visits = []
    for track in tracks:
        try:
            df = pd.read_csv(track["path"], skipinitialspace=True)
        except (OSError, ValueError):
            continue
        if "nframe" in df.columns and len(df):
            track["start_frame"], track["end_frame"] = int(df["nframe"].min()), int(df["nframe"].max())
            track["start_s"] = round((track["start_frame"] - 1) / fps, 2) if fps else ""
            if start and fps:
                track["start_time"] = (start + timedelta(seconds=track["start_s"])).isoformat(timespec="seconds")
        if not {"nframe", "x", "y", "flower"}.issubset(df.columns):
            continue
        if "detection_method" in df.columns:
            # Rows that bridge a stitched gap have no flower. An insect on the
            # same flower before and after stayed there: one visit, not two.
            bridge = df["detection_method"] == STITCH_METHOD
            flower = df["flower"].astype(str)
            before, after = flower.mask(bridge).ffill(), flower.mask(bridge).bfill()
            df["flower"] = flower.where(~bridge, before.where(before == after))
        for e in outputs.visit_events(df, fps or 1):
            seconds = (e["start"] - 1) / fps if fps else None
            visits.append({
                "insect": track["insect"], "species": track["species"],
                "confirmed": track["confirmed"], "flower": e["flower"],
                "flower_species": flowers.get(e["flower"], ""),
                "start_s": round(seconds, 2) if fps else "", "end_s": round(e["end"] / fps, 2) if fps else "",
                "seconds": round(e["duration_s"], 2) if fps else "",
                "start_time": (start + timedelta(seconds=seconds)).isoformat(timespec="seconds") if start and fps else "",
                "start_frame": e["start"], "end_frame": e["end"], "file": track["file"],
            })
    return sorted(visits, key=lambda v: (v["start_frame"], v["insect"]))


def _minutes(folder: Path) -> float | str:
    """Minutes of video that were tracked, counted from the start frame."""
    read = (read_summary(folder).get("stats") or {}).get("frames_read")
    fps = _fps(folder)
    if not read or not fps:
        return ""
    try:
        source = _settings(folder).get("source") or {}
        skipped = max(0, int(source.get("start_frame") or 0) - 1)
    except (AttributeError, TypeError, ValueError):
        skipped = 0
    return round(max(0, read - skipped) / fps / 60, 2)


def _summary(folder: Path, tracks: list[dict], visits: list[dict]) -> list[dict]:
    stats = read_summary(folder).get("stats") or {}
    common = {"status": "incomplete" if stopped_early(stats) else "finished", "video_minutes": _minutes(folder)}
    counts: dict[str, dict] = defaultdict(lambda: dict.fromkeys((*SUMMARY_COLUMNS[3:8], "removed_in_review"), 0))
    for track in tracks:
        if track["answer"] == "not_insect":
            counts[track["species"]]["removed_in_review"] += 1
            continue
        counts[track["species"]]["insects" if track["confirmed"] == "yes" else "insects_unconfirmed"] += 1
    for visit in visits:
        row = counts[visit["species"]]
        if visit["confirmed"] == "yes":
            row["visits"] += 1
            row["visit_seconds"] = round(row["visit_seconds"] + (visit["seconds"] or 0), 2)
        else:
            row["visits_unconfirmed"] += 1
    if not counts:
        counts[""]                       # a video without insects is a result too
    if not _fps(folder):
        for row in counts.values():
            row["visit_seconds"] = ""
    return [{**common, "species": species, **row} for species, row in sorted(counts.items())]


# Each video's rows are kept in a hidden file in its folder, so that adding a
# video to a large results folder stays quick. They are used only while every
# file they were made from is unchanged.
_CACHE = ".tables.json"
_CACHE_VERSION = 5                       # raise it whenever the counting changes


def _fingerprint(folder: Path) -> list:
    """Name, size and time of every file one video's rows are made from."""
    if not output_is_finished(folder):
        return []                        # its files change all the time, its row does not
    files = [folder / "run_summary.json", folder / "config_copy.yaml",
             *(p for d in (folder, folder / "unverified", folder / "stitched") for p in d.glob("*.csv")
               if p.name not in ("visits.csv", "summary.csv")),
             folder / "stitched" / "stitch_settings.json"]
    found = []
    for p in files:
        try:
            info = p.stat()
        except OSError:
            continue
        found.append([p.relative_to(folder).as_posix(), info.st_size, info.st_mtime_ns])
    return [_CACHE_VERSION, *sorted(found)]


def _rows(folder: Path, fingerprint: list, rebuild: bool) -> dict:
    """One video's rows, without its name: {"insects": [...], "visits": [...],
    "summary": [...]}. "insects" is every track, for the app."""
    if not fingerprint:
        return {"insects": [], "visits": [], "summary": [{"status": "not finished"}]}
    cache = folder / _CACHE
    if not rebuild:
        try:
            kept = json.loads(cache.read_text(encoding="utf-8"))
            if kept["made_from"] == fingerprint:
                return kept
        except (OSError, ValueError, KeyError, TypeError):
            pass
    tracks = _tracks(folder)
    visits = _visits(folder, [t for t in tracks if t["answer"] != "not_insect"])
    for track in tracks:
        del track["path"]
    rows = {"insects": tracks, "visits": visits, "summary": _summary(folder, tracks, visits)}
    try:
        cache.write_text(json.dumps({"made_from": fingerprint, **rows}), encoding="utf-8")
    except OSError:
        pass                             # read-only results can still be exported
    return rows


def _recording(folder: Path) -> tuple | None:
    """What identifies the recording itself, wherever the file is."""
    video = read_summary(folder).get("video") or {}
    size, start = video.get("size_bytes"), video.get("sha256_first_16MB")
    return (size, start) if size and start else None


def _choose(folders: list[Path]) -> dict[Path, Path]:
    """{folder: the folder to count instead}, for a recording that is there more
    than once. The best result counts: read to its end, then most of the video
    tracked, then newest."""
    groups: dict[tuple, list[Path]] = defaultdict(list)
    for folder in folders:
        recording = _recording(folder) if output_is_finished(folder) else None
        if recording:
            groups[recording].append(folder)

    def worth(folder: Path):
        return (not stopped_early(read_summary(folder).get("stats") or {}), _minutes(folder) or 0,
                (folder / "run_summary.json").stat().st_mtime)

    instead = {}
    for same in groups.values():
        if len(same) > 1:
            best = max(same, key=worth)
            instead.update({f: best for f in same if f != best})
    return instead


def _check_ours(path: Path, columns) -> None:
    """Never replace a file that Polytrack did not make."""
    if not path.exists():
        return
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        first = [c.strip(' "\r\n') for c in re.split(r"[,;\t]", f.readline())]
    if first[:3] != list(columns[:3]):
        raise FileExistsError(f"{path} was not made by Polytrack, so it was left alone; move or rename it, "
                              "or choose another folder with polytrack export --to")


def _write(path: Path, columns, rows: list[dict]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    # Excel needs a mark at the start to show accents; some R functions stumble
    # over it, so it is there only when it is needed.
    accents = any(not str(v).isascii() for row in rows for v in row.values())
    try:
        with open(tmp, "w", newline="", encoding="utf-8-sig" if accents else "utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, restval="", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def collect(root: str | Path, rebuild: bool = False, folders: list[Path] | None = None) -> dict:
    """Everything the tables hold, for every video below `root`: {"insects",
    "visits", "summary", "duplicates", "state"}. Writes only the hidden files
    that make the next call quick."""
    if folders is None:
        apply_saved_labels(Path(root))
        folders = _video_folders(Path(root))
    root, state = Path(root), {f: _fingerprint(f) for f in folders}
    found: dict = {"insects": [], "visits": [], "summary": [], "duplicates": [], "state": state}
    names = {f: f.name if f == root else f.relative_to(root).as_posix() for f in folders}
    instead = _choose(folders)
    for folder, name in names.items():
        if folder in instead:            # counting a recording twice would inflate every total
            found["duplicates"].append((name, names[instead[folder]]))
            found["summary"].append({"video": name, "status": f"same video as {names[instead[folder]]}"})
            continue
        rows = _rows(folder, state[folder], rebuild)
        for table in ("insects", "visits", "summary"):
            found[table] += [{"video": name, **r} for r in rows[table]]
    return found


def write_tables(root: str | Path, out: str | Path | None = None, rebuild: bool = False) -> dict:
    """Write visits.csv, summary.csv and the guide for every video below `root`
    into `out` (default: `root`). Returns {"videos", "visits", "folder",
    "duplicates"}. Raises OSError if a table cannot be written, for example
    because it is open in Excel or is someone else's file."""
    root = Path(root)
    out = Path(out) if out else root
    apply_saved_labels(root)
    folders = _video_folders(root)
    if not folders:
        return {"videos": 0, "visits": 0, "folder": str(out), "duplicates": []}
    out.mkdir(parents=True, exist_ok=True)
    _check_ours(out / "visits.csv", VISIT_COLUMNS)
    _check_ours(out / "summary.csv", SUMMARY_COLUMNS)

    for _ in range(5):
        found = collect(root, rebuild, folders)
        _write(out / "visits.csv", VISIT_COLUMNS, found["visits"])
        _write(out / "summary.csv", SUMMARY_COLUMNS, found["summary"])
        # Another job may have finished a video meanwhile, and its tables may
        # just have been replaced by these: look again until nothing changed.
        folders, rebuild = _video_folders(root), False
        if {f: _fingerprint(f) for f in folders} == found["state"]:
            break
    guide = out / GUIDE_NAME
    if not guide.exists() or guide.read_text(encoding="utf-8", errors="replace").startswith(GUIDE[:40]):
        guide.write_text(GUIDE, encoding="utf-8")
    return {"videos": len(found["state"]), "visits": len(found["visits"]), "folder": str(out),
            "duplicates": found["duplicates"]}
