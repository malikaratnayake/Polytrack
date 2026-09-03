#!/usr/bin/env python3
"""
move_trait_verified.py
=======================
Promotes tracks that TRAIT scored as "insect" but Polytrack's own
DL-confirmation left in a station's unverified/ subdirectory: moves the
track CSV back into the main station directory and updates the matching
row in that station's *_verification_Info.csv (filename path stripped of
its unverified/ prefix, verification flag set True, trait_score/
trait_label backfilled) so the physical layout and the CSV bookkeeping
stay consistent.

Input is the trait_scores.csv written by tools/run_trait_scoring.py.
Tracks with a human_label of "not_insect" in the annotations are never
moved, even if TRAIT disagrees - human ground truth wins.

Usage
-----
    python tools/move_trait_verified.py TRAIT_SCORES_CSV [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path


def load_candidates(trait_scores_path: Path) -> list[dict]:
    candidates = []
    with open(trait_scores_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            if not row["filename"].startswith("unverified/"):
                continue
            if row["trait_label"] != "insect":
                continue
            if row["human_label"] == "not_insect":
                continue
            candidates.append(row)
    return candidates


def update_verification_info(info_path: Path, moves: dict[str, dict], dry_run: bool) -> int:
    """moves: old relative filename -> {"new_filename", "trait_score", "trait_label"}.
    Returns number of rows actually updated."""
    with open(info_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    updated = 0
    for row in rows:
        move = moves.get(row.get("filename"))
        if move is None:
            continue
        row["filename"] = move["new_filename"]
        row["verification"] = "True"
        row["trait_score"] = move["trait_score"]
        row["trait_label"] = move["trait_label"]
        updated += 1

    if updated and not dry_run:
        tmp_path = info_path.with_name(f"{info_path.stem}.tmp{info_path.suffix}")
        with open(tmp_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        tmp_path.replace(info_path)

    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trait_scores_csv", type=str)
    parser.add_argument("--dry-run", action="store_true", help="Report what would move without touching disk")
    args = parser.parse_args()

    trait_scores_path = Path(args.trait_scores_csv)
    candidates = load_candidates(trait_scores_path)
    print(f"Candidates (unverified, trait_label=insect, not human-labelled not_insect): {len(candidates)}")

    by_station: dict[str, list[dict]] = defaultdict(list)
    for row in candidates:
        by_station[row["station"]].append(row)

    total_moved = 0
    total_skipped_exists = 0
    total_skipped_missing = 0
    total_info_rows_updated = 0
    station_stats = []

    for station, rows in sorted(by_station.items()):
        old_path0 = Path(rows[0]["file"])
        unverified_dir = old_path0.parent
        station_dir = unverified_dir.parent
        info_path = station_dir / f"{station}_verification_Info.csv"

        moves_for_info: dict[str, dict] = {}
        moved_this_station = 0
        for row in rows:
            old_path = Path(row["file"])
            new_path = station_dir / old_path.name

            if not old_path.exists():
                total_skipped_missing += 1
                continue
            if new_path.exists():
                total_skipped_exists += 1
                continue

            if not args.dry_run:
                shutil.move(str(old_path), str(new_path))
            moved_this_station += 1
            total_moved += 1
            moves_for_info[row["filename"]] = {
                "new_filename": new_path.name,
                "trait_score": row["trait_score"],
                "trait_label": row["trait_label"],
            }

        if moves_for_info and info_path.exists():
            updated = update_verification_info(info_path, moves_for_info, args.dry_run)
            total_info_rows_updated += updated

        if moved_this_station:
            station_stats.append((station, moved_this_station))

    print(f"\n{'Would move' if args.dry_run else 'Moved'}: {total_moved} track CSVs "
          f"across {len(station_stats)} stations")
    print(f"verification_Info.csv rows {'would be' if args.dry_run else ''} updated: {total_info_rows_updated}")
    if total_skipped_missing:
        print(f"Skipped (source file missing, already moved?): {total_skipped_missing}")
    if total_skipped_exists:
        print(f"Skipped (destination filename already exists): {total_skipped_exists}")

    print("\nPer-station breakdown (station: tracks moved):")
    for station, n in sorted(station_stats, key=lambda x: -x[1])[:20]:
        print(f"  {station}: {n}")
    if len(station_stats) > 20:
        print(f"  ... and {len(station_stats) - 20} more stations")

    return 0


if __name__ == "__main__":
    sys.exit(main())
