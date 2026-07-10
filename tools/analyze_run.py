#!/usr/bin/env python3
"""
analyze_run.py
==============
No-ground-truth diagnostics for a Polytrack output directory.

Polytrack does not have labelled field data to compute precision/recall
against, so this script instead summarizes proxy signals from the CSVs
Polytrack already writes for one processed video:

  - track fragmentation:  track-length distribution, count of very
    short-lived tracks (a proxy for real insects being split into several
    IDs, or for transient noise briefly forming a track)
  - suspected false positives: fraction of saved tracks that are both
    unverified (no secondary/DL confirmation) and short-lived - the
    signature of a wind-blown leaf or shadow that briefly looked like
    motion
  - flower-visit attribution: number of visit "segments" (a maximal run of
    consecutive frames a track spends inside one flower's radius) and how
    many are very short, which is a proxy for jitter/interpolation
    producing spurious visits rather than one real, sustained visit
  - flower coverage, if flower tracking was enabled

Usage
-----
    python tools/analyze_run.py OUTPUT_DIR
    python tools/analyze_run.py --compare BEFORE_DIR AFTER_DIR

OUTPUT_DIR is the per-video directory Polytrack writes to (the one
containing "<name>_verification_Info.csv"), e.g. ".../Polytrack/my_video/".

This script only reads files Polytrack has already written; it never opens
a video or calls into the tracking pipeline, so it is safe to run against
in-progress or partially-cleaned-up output directories.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path


SHORT_TRACK_DEFAULT_FRAMES = 20
SHORT_VISIT_DEFAULT_FRAMES = 3


def find_verification_info(output_dir: Path) -> Path | None:
    matches = sorted(output_dir.glob("*_verification_Info.csv"))
    return matches[0] if matches else None


def load_verification_info(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = {k.strip(): (v.strip() if v is not None else v) for k, v in raw.items()}
            rows.append(
                {
                    "filename": row.get("filename", ""),
                    "verified": row.get("verification") == "True",
                    "confidence": _to_float(row.get("confidence")),
                    "track_length": _to_int(row.get("track_length")),
                    "detected_frames": _to_int(row.get("detected_frames")),
                    "distance": _to_float(row.get("distance")),
                    "displacement": _to_float(row.get("displacement")),
                }
            )
    return rows


def _to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _to_int(value: str | None) -> int | None:
    f = _to_float(value)
    return int(f) if f is not None else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def summarize_tracks(rows: list[dict], short_track_frames: int) -> dict:
    total = len(rows)
    verified = sum(1 for r in rows if r["verified"])
    lengths = [r["track_length"] for r in rows if r["track_length"] is not None]
    short_lived = [r for r in rows if r["track_length"] is not None and r["track_length"] < short_track_frames]
    unverified_short = [r for r in short_lived if not r["verified"]]

    return {
        "total_tracks": total,
        "verified_tracks": verified,
        "verified_ratio": (verified / total) if total else None,
        "track_length_median": statistics.median(lengths) if lengths else None,
        "track_length_p10": _percentile(lengths, 0.10),
        "track_length_p90": _percentile(lengths, 0.90),
        "short_lived_tracks": len(short_lived),
        "short_lived_ratio": (len(short_lived) / total) if total else None,
        "short_lived_unverified_tracks": len(unverified_short),
        "short_lived_unverified_ratio": (len(unverified_short) / total) if total else None,
    }


def load_flower_coverage(output_dir: Path) -> dict | None:
    matches = sorted(output_dir.glob("*_flower_coverage.txt"))
    if not matches:
        return None
    coverage = {}
    with open(matches[0], "r") as f:
        for line in f:
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            coverage[key.strip()] = value.strip()
    return coverage


def _read_track_csv(path: Path) -> list[dict]:
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        return [{k.strip(): v for k, v in row.items()} for row in reader]


def count_flower_visits(output_dir: Path, verification_rows: list[dict], short_visit_frames: int) -> dict:
    """
    Reconstruct visit "segments" from the flower column of each track CSV.

    A segment is a maximal run of consecutive recorded frames a track spends
    associated with the same flower ID. Many short segments for the same
    (insect, flower) pair is the signature of jitter/interpolation producing
    spurious, fragmented visits rather than one sustained one.
    """
    total_segments = 0
    short_segments = 0
    unique_flowers = set()
    tracks_with_visits = 0

    for row in verification_rows:
        filename = row.get("filename")
        if not filename:
            continue
        track_path = output_dir / filename
        if not track_path.exists():
            continue

        records = _read_track_csv(track_path)
        prev_flower = None
        segment_len = 0
        had_visit = False

        def _close_segment():
            nonlocal total_segments, short_segments, segment_len
            if prev_flower is not None:
                total_segments += 1
                if segment_len < short_visit_frames:
                    short_segments += 1

        for record in records:
            flower_raw = (record.get("flower") or "").strip()
            flower = flower_raw if flower_raw not in ("", "None", "nan") else None

            if flower != prev_flower:
                _close_segment()
                segment_len = 0
                prev_flower = flower

            if flower is not None:
                segment_len += 1
                unique_flowers.add(flower)
                had_visit = True

        _close_segment()

        if had_visit:
            tracks_with_visits += 1

    return {
        "visit_segments": total_segments,
        "short_visit_segments": short_segments,
        "short_visit_segment_ratio": (short_segments / total_segments) if total_segments else None,
        "unique_flowers_visited": len(unique_flowers),
        "tracks_with_visits": tracks_with_visits,
    }


def analyze(output_dir: Path, short_track_frames: int, short_visit_frames: int) -> dict:
    info_path = find_verification_info(output_dir)
    if info_path is None:
        return {"output_dir": str(output_dir), "error": "No *_verification_Info.csv found; has this video finished processing?"}

    rows = load_verification_info(info_path)
    result = {"output_dir": str(output_dir), "verification_info": info_path.name}
    result.update(summarize_tracks(rows, short_track_frames))
    result.update(count_flower_visits(output_dir, rows, short_visit_frames))

    coverage = load_flower_coverage(output_dir)
    if coverage:
        result["flower_count"] = coverage.get("FLOWER_NUMBER")
        result["flower_coverage_ratio"] = coverage.get("FLOWER_COVERAGE_RATIO")

    return result


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def print_report(metrics: dict) -> None:
    print(f"Polytrack run diagnostics: {metrics['output_dir']}")
    if "error" in metrics:
        print(f"  ERROR: {metrics['error']}")
        return
    print(f"  Verification info: {metrics['verification_info']}")
    print()
    print("  Track fragmentation / false-positive proxies")
    print(f"    Total saved tracks:              {_fmt(metrics['total_tracks'])}")
    print(f"    Verified tracks:                 {_fmt(metrics['verified_tracks'])} ({_fmt(metrics['verified_ratio'])} ratio)")
    print(f"    Track length (frames) median:    {_fmt(metrics['track_length_median'])}")
    print(f"    Track length p10 / p90:          {_fmt(metrics['track_length_p10'])} / {_fmt(metrics['track_length_p90'])}")
    print(f"    Short-lived tracks:               {_fmt(metrics['short_lived_tracks'])} ({_fmt(metrics['short_lived_ratio'])} ratio)")
    print(f"    Short-lived + unverified:         {_fmt(metrics['short_lived_unverified_tracks'])} ({_fmt(metrics['short_lived_unverified_ratio'])} ratio) <- false-positive proxy")
    print()
    print("  Flower-visit attribution proxies")
    print(f"    Visit segments:                  {_fmt(metrics['visit_segments'])}")
    print(f"    Short visit segments:            {_fmt(metrics['short_visit_segments'])} ({_fmt(metrics['short_visit_segment_ratio'])} ratio) <- fragmentation proxy")
    print(f"    Unique flowers visited:          {_fmt(metrics['unique_flowers_visited'])}")
    print(f"    Tracks with >=1 visit:           {_fmt(metrics['tracks_with_visits'])}")
    if "flower_count" in metrics:
        print()
        print("  Flower tracking")
        print(f"    Flowers detected:                {_fmt(metrics['flower_count'])}")
        print(f"    Flower coverage ratio:           {_fmt(metrics['flower_coverage_ratio'])}")


def print_compare(before: dict, after: dict) -> None:
    print(f"Comparing:\n  before: {before['output_dir']}\n  after:  {after['output_dir']}\n")
    if "error" in before or "error" in after:
        print_report(before)
        print()
        print_report(after)
        return

    rows = [
        ("Total saved tracks", "total_tracks"),
        ("Verified ratio", "verified_ratio"),
        ("Track length median (frames)", "track_length_median"),
        ("Short-lived tracks", "short_lived_tracks"),
        ("Short-lived ratio", "short_lived_ratio"),
        ("Short-lived + unverified (FP proxy)", "short_lived_unverified_tracks"),
        ("Visit segments", "visit_segments"),
        ("Short visit segments", "short_visit_segments"),
        ("Short visit segment ratio", "short_visit_segment_ratio"),
        ("Unique flowers visited", "unique_flowers_visited"),
    ]
    header = f"  {'metric':<38}{'before':>12}{'after':>12}{'delta':>12}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for label, key in rows:
        b = before.get(key)
        a = after.get(key)
        delta = (a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        print(f"  {label:<38}{_fmt(b):>12}{_fmt(a):>12}{_fmt(delta):>12}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", nargs="?", type=str, help="Polytrack per-video output directory")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE_DIR", "AFTER_DIR"), help="Compare two output directories")
    parser.add_argument("--short-track-frames", type=int, default=SHORT_TRACK_DEFAULT_FRAMES,
                         help=f"Track length (frames) below which a track is considered short-lived (default: {SHORT_TRACK_DEFAULT_FRAMES})")
    parser.add_argument("--short-visit-frames", type=int, default=SHORT_VISIT_DEFAULT_FRAMES,
                         help=f"Visit segment length (frames) below which it is considered a fragment (default: {SHORT_VISIT_DEFAULT_FRAMES})")
    args = parser.parse_args()

    if args.compare:
        before = analyze(Path(args.compare[0]), args.short_track_frames, args.short_visit_frames)
        after = analyze(Path(args.compare[1]), args.short_track_frames, args.short_visit_frames)
        print_compare(before, after)
    elif args.output_dir:
        metrics = analyze(Path(args.output_dir), args.short_track_frames, args.short_visit_frames)
        print_report(metrics)
    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
