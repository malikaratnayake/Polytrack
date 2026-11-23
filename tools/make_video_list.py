#!/usr/bin/env python
"""
Build the list of videos for a batch run (used by run_tracking_array.slurm).

    python tools/make_video_list.py ROOT [ROOT ...] --out videos.txt
        [--exclude-dir NAME ...] [--exclude-name GLOB ...] [--ext .mp4 .mov ...]
        [--duplicates error|first] [--done-in OUTPUT_ROOT] [--per-task N]

Why not just point Polytrack at the top folder: its own search (main.py) is
case-sensitive about extensions, only descends into sub-folders when the top
folder holds no videos, and would also pick up annotated "*_out.mp4" files left
inside the tree. Output folders are named by file stem alone, so two videos with
the same name in different folders would overwrite each other; this tool refuses
that (default) instead of letting it happen quietly.

Writes one absolute path per line, sorted, and prints a folder summary, anything
skipped, and the sbatch line for the array. Exit status 2 if duplicate names
were found and --duplicates error is in force.

  --exclude-dir NAME   skip any folder whose name contains NAME (case-insensitive),
                       e.g. --exclude-dir "ERROR VIDEOS" --exclude-dir Output
  --exclude-name GLOB  skip file names matching GLOB (default: *_out.mp4, ._*)
  --duplicates first   keep the first path (sorted) of each repeated name
  --done-in DIR        leave out videos that already have a finished output
                       (DIR/Polytrack/<name>/run_summary.json), to resubmit the rest
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_EXT = (".mp4", ".avi", ".mov", ".mkv", ".mts", ".m4v", ".h264")
DEFAULT_EXCLUDE_NAMES = ("*_out.mp4", "._*")


def collect_videos(roots, exts=DEFAULT_EXT, exclude_dirs=(), exclude_names=DEFAULT_EXCLUDE_NAMES):
    """(videos, skipped): sorted absolute paths of the videos under `roots`, and
    {reason: count} for what was passed over. A root may also be a single file."""
    exts = {e.lower() for e in exts}
    blocked = [d.lower() for d in exclude_dirs]
    videos, skipped = [], Counter()
    for root in roots:
        root = Path(root).expanduser().resolve()
        candidates = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for p in candidates:
            if p.suffix.lower() not in exts:
                continue
            below = p.relative_to(root).parts[:-1] if root.is_dir() else ()
            if any(part.startswith(".") for part in below):
                skipped["inside a hidden folder"] += 1
                continue
            if any(b in part.lower() for part in below for b in blocked):
                skipped["inside an excluded folder"] += 1
                continue
            if any(fnmatch.fnmatch(p.name, g) for g in exclude_names):
                skipped["excluded file name"] += 1
                continue
            videos.append(p)
    return sorted(set(videos)), dict(skipped)


def find_duplicates(videos):
    """{stem: [paths]} for names that occur more than once (output folders are named by stem)."""
    by_stem = defaultdict(list)
    for v in videos:
        by_stem[v.stem].append(v)
    return {s: ps for s, ps in by_stem.items() if len(ps) > 1}


def drop_duplicates(videos):
    seen, kept = set(), []
    for v in videos:
        if v.stem not in seen:
            seen.add(v.stem)
            kept.append(v)
    return kept


def is_done(video: Path, output_root: Path) -> bool:
    return (Path(output_root) / "Polytrack" / video.stem / "run_summary.json").exists()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", required=True, help="list file to write")
    ap.add_argument("--ext", nargs="+", default=list(DEFAULT_EXT))
    ap.add_argument("--exclude-dir", nargs="+", action="extend", default=[])
    ap.add_argument("--exclude-name", nargs="+", action="extend", default=list(DEFAULT_EXCLUDE_NAMES))
    ap.add_argument("--duplicates", choices=("error", "first"), default="error")
    ap.add_argument("--done-in", help="output root of an earlier run: skip videos it finished")
    ap.add_argument("--per-task", type=int, default=30, help="videos per array task (for the sbatch line)")
    args = ap.parse_args(argv)

    videos, skipped = collect_videos(args.roots, args.ext, args.exclude_dir, args.exclude_name)
    if not videos:
        print("No videos found.", file=sys.stderr)
        return 1

    dups = find_duplicates(videos)
    if dups:
        print(f"{len(dups)} video name(s) occur more than once; output folders are named by file name, "
              "so the copies would overwrite each other:", file=sys.stderr)
        for stem, paths in sorted(dups.items()):
            print(f"  {stem}", file=sys.stderr)
            for p in paths:
                print(f"      {p}", file=sys.stderr)
        if args.duplicates == "error":
            print("Not written. Exclude the extra copies (--exclude-dir / --exclude-name), or use "
                  "--duplicates first to keep the first path of each.", file=sys.stderr)
            return 2
        videos = drop_duplicates(videos)
        print(f"Kept the first path of each ({len(videos)} videos).", file=sys.stderr)

    if args.done_in:
        before = len(videos)
        videos = [v for v in videos if not is_done(v, Path(args.done_in))]
        print(f"{before - len(videos)} already finished in {args.done_in}; {len(videos)} left.")

    per_folder = Counter(str(v.parent) for v in videos)
    print(f"{len(videos)} videos in {len(per_folder)} folders:")
    for folder, n in sorted(per_folder.items()):
        print(f"  {n:5}  {folder}")
    for reason, n in sorted(skipped.items()):
        print(f"  skipped {n}: {reason}")

    out = Path(args.out)
    out.write_text("".join(f"{v}\n" for v in videos))
    tasks = (len(videos) + args.per_task - 1) // args.per_task
    print(f"\nWrote {out}. Submit with, for example:\n"
          f"  VIDEO_LIST={out.resolve()} OUT_ROOT=<output folder> VIDEOS_PER_TASK={args.per_task} \\\n"
          f"    sbatch --array=0-{tasks - 1}%8 run_tracking_array.slurm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
