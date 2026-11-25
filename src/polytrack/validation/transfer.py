"""
transfer.py
===========
Score any run against labels made on a different run of the same videos.

Labels attach to track *files*, so they cannot be reused when the code, the
config or the detector changes: the new run names its tracks differently.
This module carries each label across by trajectory instead. A labelled track
of the reference ("labelled") run is covered by a track of another run when,
on the same frame, their centres are within `distance` pixels; it counts as
found when the covered share of the labelled track's detected frames reaches
`coverage`. Everything is per track, never per frame (a handful of long
tracks would otherwise dominate), with Wilson intervals.

Reported for each run:
  insects found (any track / verified) and not_insects wrongly verified;
  precision of the run's verified tracks on the labelled part, and how much
  of the verified folder no label covers (the false-negative gap: labels
  say nothing about those);
  tracks per found insect (fragmentation) and start delay;
  where the unlabelled verified tracks sit (static hot spots recurring in many
  videos are usually detector false positives or flowers, not insects).

Limits worth knowing: the labels cover only what the labelled run detected
and the reviewer looked at, so recall is recall of KNOWN insects, and a run
that is better than the labelled one still scores no better than perfect on
them. Labels copied into both main/ and unverified/ folders (promoted tracks)
are counted once, by (video, file name).

stdlib + numpy only.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HOTSPOT_CELL_PX = 60
MIN_FRAGMENT_FRAMES = 5


@dataclass
class Track:
    name: str
    video: str
    main: bool                       # in the verified (main) folder, not unverified/
    frames: np.ndarray               # detected rows only
    x: np.ndarray
    y: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.frames)


# --------------------------------------------------------------------- loading

def _num(text: str) -> float:
    text = text.strip()
    if text in ("", "None", "nan"):
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def read_track(path: Path, name: str, video: str, main: bool, info: dict | None = None) -> Track | None:
    """A track CSV's detected rows (those with a position). None if the file
    is not a track CSV or has no detections."""
    try:
        with open(path, newline="") as f:
            reader = csv.reader(f)
            header = [h.strip().lower() for h in next(reader, [])]
            if not {"nframe", "x", "y"} <= set(header):
                return None
            ix, iy, ifr = header.index("x"), header.index("y"), header.index("nframe")
            frames, xs, ys = [], [], []
            for row in reader:
                if len(row) <= max(ix, iy, ifr):
                    continue
                x, y = _num(row[ix]), _num(row[iy])
                if math.isnan(x) or math.isnan(y):
                    continue
                frames.append(int(float(row[ifr])))
                xs.append(x)
                ys.append(y)
    except (OSError, ValueError):
        return None
    if not frames:
        return None
    return Track(name, video, main, np.asarray(frames, dtype=np.int64),
                 np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), info or {})


def _is_track_file(p: Path) -> bool:
    n = p.name
    return (p.suffix == ".csv" and "_verification_Info" not in n and "post_processed" not in n
            and not n.endswith(("_track_birth.csv", "scene_index.csv", "-annotations.csv")))


def _video_dirs(root: Path) -> list[Path]:
    """Output folders of single videos below root, in order. A folder holding a
    run summary, a verification file or track CSVs is a video folder (its
    unverified/ sub-folder is part of it, not searched); any other folder is
    searched for video folders, since a nested input gives a nested output."""
    found: list[Path] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        is_video = (any(d.glob("*_verification_Info.csv")) or (d / "run_summary.json").exists()
                    or any(p.is_file() and _is_track_file(p) for p in d.iterdir()))
        if is_video:
            found.append(d)
        else:
            found.extend(_video_dirs(d))
    return found


def load_run(root: str | Path) -> dict[str, list[Track]]:
    """{video: [Track]} for a run root holding one output folder per video.
    Tracks in unverified/ are loaded with main=False. Each track carries its
    verification-info row (trait_score, dl_confirmed_ratio, ...) when present.
    A video's key is its folder name, or its path below the root when the run
    is nested (so equal names in different folders stay apart)."""
    root = Path(root)
    out: dict[str, list[Track]] = {}
    for vdir in _video_dirs(root):
        key = vdir.name if vdir.parent == root else vdir.relative_to(root).as_posix()
        info_by_file: dict[str, dict] = {}
        for p in vdir.glob("*_verification_Info.csv"):
            with open(p, newline="") as f:
                for row in csv.DictReader(f):
                    info_by_file[Path(row.get("filename", "")).name] = row
        tracks: list[Track] = []
        for folder, main in ((vdir, True), (vdir / "unverified", False)):
            if not folder.is_dir():
                continue
            for p in sorted(folder.iterdir()):
                if p.is_file() and _is_track_file(p):
                    t = read_track(p, p.name, key, main, info_by_file.get(p.name))
                    if t is not None:
                        tracks.append(t)
        if tracks or info_by_file:
            out[key] = tracks
    return out


def find_annotations(labelled_root: str | Path, explicit: str | Path | None = None) -> Path:
    root = Path(labelled_root)
    if explicit:
        return Path(explicit)
    default = root / f"{root.name}-annotations.csv"
    if default.exists():
        return default
    found = sorted(root.glob("*annotations*.csv"))
    if not found:
        raise FileNotFoundError(f"no annotations CSV in {root}; pass --annotations")
    return found[0]


def load_labels(path: str | Path) -> dict[str, str]:
    """track file name -> "insect" | "not_insect" (other labels are kept as given)."""
    labels: dict[str, str] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            file_value, label = row.get("file"), (row.get("label") or "").strip()
            if file_value and label:
                labels[Path(file_value).name] = label
    return labels


# -------------------------------------------------------------------- matching

def frame_index(tracks: list[Track]) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """frame -> (track indices, xs, ys) of every detected row."""
    tmp: dict[int, list] = defaultdict(list)
    for ti, t in enumerate(tracks):
        for f, x, y in zip(t.frames.tolist(), t.x.tolist(), t.y.tolist()):
            tmp[f].append((ti, x, y))
    return {f: (np.array([v[0] for v in vs]), np.array([v[1] for v in vs]), np.array([v[2] for v in vs]))
            for f, vs in tmp.items()}


def overlap(ref: Track, index, distance: float):
    """Match a reference track's detected rows against a frame index.
    Returns (candidate index -> rows matched, rows covered by any candidate,
    index of the first covered row or None, and per-row sets of candidates)."""
    per: Counter = Counter()
    covered = 0
    first = None
    hit_rows: list[set] = []
    for k, (f, x, y) in enumerate(zip(ref.frames.tolist(), ref.x.tolist(), ref.y.tolist())):
        e = index.get(f)
        hits: set = set()
        if e is not None:
            ti, tx, ty = e
            hits = set(ti[np.hypot(tx - x, ty - y) <= distance].tolist())
        for h in hits:
            per[h] += 1
        if hits:
            covered += 1
            if first is None:
                first = k
        hit_rows.append(hits)
    return per, covered, first, hit_rows


def score_video(labelled: list[Track], labels: dict[str, str], run: list[Track], distance: float,
                coverage: float):
    """Per labelled track and per run track results for one video."""
    refs, cands = [], []
    ridx, gidx = frame_index(run), frame_index(labelled)
    seen = set()
    for g in labelled:
        label = labels.get(g.name)
        if label is None or g.name in seen:
            continue
        seen.add(g.name)
        per, covered, first, hit_rows = overlap(g, ridx, distance)
        main_idx = {ci for ci in per if run[ci].main}
        ver_rows = sum(1 for h in hit_rows if h & main_idx)
        gset = set(g.frames.tolist())
        frags = [ci for ci, nm in per.items()
                 if nm >= MIN_FRAGMENT_FRAMES
                 and nm / max(1, sum(1 for f in run[ci].frames.tolist() if f in gset)) >= 0.5]
        refs.append(dict(
            video=g.video, name=g.name, label=label, labelled_run_verified=g.main, n=g.n,
            any_cov=covered / g.n, ver_cov=ver_rows / g.n, fragments=len(frags),
            delay_frames=int(g.frames[first] - g.frames[0]) if first is not None else None,
            delay_detections=first))
    for ci, c in enumerate(run):
        per, covered, _first, _rows = overlap(c, gidx, distance)
        cat, best_name = "none", None
        if per and covered / c.n >= coverage:
            gi = per.most_common(1)[0][0]
            best_name = labelled[gi].name
            cat = labels.get(best_name) or ("unlabelled_verified" if labelled[gi].main else "unlabelled_unverified")
        mx = float(np.median(c.x))
        my = float(np.median(c.y))
        cands.append(dict(video=c.video, name=c.name, main=c.main, category=cat, matched_to=best_name,
                          n=c.n, x=mx, y=my, info=c.info))
    return refs, cands


def score_run(labelled: dict[str, list[Track]], labels: dict[str, str], run: dict[str, list[Track]],
              distance: float = 30.0, coverage: float = 0.3) -> dict:
    refs, cands = [], []
    for video, lt in labelled.items():
        if video not in run:
            continue
        r, c = score_video(lt, labels, run[video], distance, coverage)
        refs += r
        cands += c
    return {"refs": refs, "cands": cands, "videos": sorted(set(labelled) & set(run)),
            "missing_videos": sorted(set(labelled) - set(run)), "coverage": coverage}


# ----------------------------------------------------------------------- stats

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return math.nan, math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def fmt(k: int, n: int) -> str:
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} {100 * p:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]" if n else "n/a (0 labels)"


def hotspots(cands: list[dict], min_videos: int = 3) -> dict[tuple, int]:
    """{(cell x, cell y): number of videos} for unlabelled verified tracks;
    cells present in >= min_videos videos are returned."""
    cells: dict[tuple, set] = defaultdict(set)
    for c in cands:
        if c["main"] and c["category"] in ("none", "unlabelled_verified", "unlabelled_unverified"):
            cells[(int(c["x"] // HOTSPOT_CELL_PX), int(c["y"] // HOTSPOT_CELL_PX))].add(c["video"])
    return {k: len(v) for k, v in cells.items() if len(v) >= min_videos}


def summarise(result: dict) -> dict:
    refs, cands = result["refs"], result["cands"]
    cov = result["coverage"]
    ins = [r for r in refs if r["label"] == "insect"]
    non = [r for r in refs if r["label"] == "not_insect"]
    ver = [c for c in cands if c["main"]]
    lab = [c for c in ver if c["category"] in ("insect", "not_insect")]
    frag = [r["fragments"] for r in ins if r["any_cov"] >= cov]
    delays = [r["delay_frames"] for r in ins if r["delay_frames"] is not None]
    delays_det = [r["delay_detections"] for r in ins if r["delay_detections"] is not None]
    spots = hotspots(cands)
    in_spot = [c for c in ver if c["category"] not in ("insect", "not_insect")
               and (int(c["x"] // HOTSPOT_CELL_PX), int(c["y"] // HOTSPOT_CELL_PX)) in spots]
    return {
        "insects": len(ins), "not_insects": len(non),
        "insect_found_any": sum(r["any_cov"] >= cov for r in ins),
        "insect_found_verified": sum(r["ver_cov"] >= cov for r in ins),
        "not_insect_any_track": sum(r["any_cov"] >= cov for r in non),
        "not_insect_verified": sum(r["ver_cov"] >= cov for r in non),
        "verified_tracks": len(ver),
        "verified_labelled": len(lab),
        "verified_insect": sum(c["category"] == "insect" for c in lab),
        "verified_unlabelled": sum(c["category"] in ("unlabelled_verified", "unlabelled_unverified") for c in ver),
        "verified_no_match": sum(c["category"] == "none" for c in ver),
        "verified_in_hotspots": len(in_spot), "hotspot_cells": len(spots),
        "tracks_total": len(cands),
        "found_insects_for_fragmentation": len(frag),
        "tracks_per_found_insect": float(np.mean(frag)) if frag else math.nan,
        "split_insects": sum(f > 1 for f in frag),
        "start_delay_median_frames": float(np.median(delays)) if delays else math.nan,
        "late_start_10_frames": sum(d >= 10 for d in delays), "late_start_n": len(delays),
        "late_start_10_detections": sum(d >= 10 for d in delays_det),
    }


def paired(refs_a: list[dict], refs_b: list[dict], coverage: float) -> dict:
    """Insects verified in run B but not A (and the reverse), matched by (video, name)."""
    a = {(r["video"], r["name"]): r["ver_cov"] >= coverage for r in refs_a if r["label"] == "insect"}
    b = {(r["video"], r["name"]): r["ver_cov"] >= coverage for r in refs_b if r["label"] == "insect"}
    keys = a.keys() & b.keys()
    return {"gained": sum(b[k] and not a[k] for k in keys), "lost": sum(a[k] and not b[k] for k in keys),
            "n": len(keys)}


def per_video(result: dict) -> list[dict]:
    rows = []
    for v in result["videos"]:
        sub = {"refs": [r for r in result["refs"] if r["video"] == v],
               "cands": [c for c in result["cands"] if c["video"] == v], "coverage": result["coverage"]}
        s = summarise(sub)
        rows.append({"video": v, "insects": s["insects"], "found_verified": s["insect_found_verified"],
                     "tracks": s["tracks_total"], "verified": s["verified_tracks"],
                     "tracks_per_insect": s["tracks_per_found_insect"]})
    return rows


# ---------------------------------------------------------------------- output

def format_report(results: dict[str, dict], names: list[str], show_per_video: bool = False) -> str:
    out = []
    sums = {n: summarise(results[n]) for n in names}
    first = next(iter(results.values()))
    out.append(f"Labelled tracks matched by trajectory (<= distance px, >= {int(100 * first['coverage'])}% of the "
               f"labelled track's detected frames). Per track; recall is of KNOWN insects only.")
    for n in names:
        r = results[n]
        if r["missing_videos"]:
            out.append(f"  note: {n} has no output for {len(r['missing_videos'])} labelled video(s): "
                       + ", ".join(r["missing_videos"][:4]) + (" ..." if len(r["missing_videos"]) > 4 else ""))
    for n in names:
        s = sums[n]
        out.append(f"\n=== {n}  ({len(results[n]['videos'])} videos, {s['tracks_total']} tracks, "
                   f"{s['verified_tracks']} verified)")
        out.append(f"  labelled insects found, any track : {fmt(s['insect_found_any'], s['insects'])}")
        out.append(f"  labelled insects found, verified  : {fmt(s['insect_found_verified'], s['insects'])}")
        out.append(f"  labelled not_insect with a track  : {fmt(s['not_insect_any_track'], s['not_insects'])}   (lower is better)")
        out.append(f"  labelled not_insect verified      : {fmt(s['not_insect_verified'], s['not_insects'])}   (lower is better)")
        out.append(f"  verified tracks that are insects, among those with a label : {fmt(s['verified_insect'], s['verified_labelled'])}")
        out.append(f"  verified tracks no label covers   : {s['verified_unlabelled'] + s['verified_no_match']} of "
                   f"{s['verified_tracks']} ({s['verified_unlabelled']} match an unlabelled track of the labelled run, "
                   f"{s['verified_no_match']} match none)  <- unmeasured")
        if s["hotspot_cells"]:
            out.append(f"    {s['verified_in_hotspots']} of them sit in {s['hotspot_cells']} fixed {HOTSPOT_CELL_PX}px cells "
                       f"that recur across 3+ videos (check these first: static false positives or flowers)")
        if s["found_insects_for_fragmentation"]:
            out.append(f"  tracks per found insect           : {s['tracks_per_found_insect']:.2f}; "
                       f"{fmt(s['split_insects'], s['found_insects_for_fragmentation'])} split into more than one")
        if s["late_start_n"]:
            out.append(f"  start >= 10 frames late           : {fmt(s['late_start_10_frames'], s['late_start_n'])} "
                       f"(median delay {s['start_delay_median_frames']:.0f} frames; "
                       f"{s['late_start_10_detections']} missed >= 10 of the labelled run's detections)")
    if len(names) > 1:
        out.append("\n=== paired against " + names[0] + " (labelled insects verified)")
        for n in names[1:]:
            p = paired(results[names[0]]["refs"], results[n]["refs"], first["coverage"])
            out.append(f"  {n}: gained {p['gained']}, lost {p['lost']} (of {p['n']} insects in both)")
    if show_per_video:
        for n in names:
            out.append(f"\n--- per video: {n}")
            out.append(f"  {'video':36} insects found tracks verified tracks/insect")
            for r in per_video(results[n]):
                tpi = "" if math.isnan(r["tracks_per_insect"]) else f"{r['tracks_per_insect']:.2f}"
                out.append(f"  {r['video']:36} {r['insects']:7} {r['found_verified']:5} {r['tracks']:6} {r['verified']:8} {tpi:>12}")
    return "\n".join(out)


def review_queue(result: dict, run_name: str) -> list[dict]:
    """The run's verified tracks that no label covers, hot-spot ones first,
    ready for the Validation screen or a spreadsheet."""
    spots = hotspots(result["cands"])
    rows = []
    for c in result["cands"]:
        if not c["main"] or c["category"] in ("insect", "not_insect"):
            continue
        cell = (int(c["x"] // HOTSPOT_CELL_PX), int(c["y"] // HOTSPOT_CELL_PX))
        rows.append({
            "run": run_name, "video": c["video"], "file": c["name"], "category": c["category"],
            "matches_labelled_run_track": c["matched_to"] or "", "detected_frames": c["n"],
            "x": round(c["x"]), "y": round(c["y"]),
            "hotspot_videos": spots.get(cell, 0),
            "trait_score": (c["info"] or {}).get("trait_score", ""),
            "dl_confirmed_ratio": (c["info"] or {}).get("dl_confirmed_ratio", ""),
            "confidence": (c["info"] or {}).get("confidence", ""),
        })
    rows.sort(key=lambda r: (-r["hotspot_videos"], r["video"], r["file"]))
    return rows


def write_queue(rows: list[dict], path: str | Path) -> None:
    cols = ["run", "video", "file", "category", "matches_labelled_run_track", "detected_frames", "x", "y",
            "hotspot_videos", "trait_score", "dl_confirmed_ratio", "confidence"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
