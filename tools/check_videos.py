#!/usr/bin/env python
"""
Check videos before a batch run.

    python tools/check_videos.py <video or folder> [...] [--ext .mp4 .avi ...]

Opens each video, reads its first frame, and reads near its reported last
frame. Lists unreadable or possibly truncated files so they can be fixed or
excluded before they use a cluster slot. Exit status is 1 if any video cannot
be read at all.
"""
import argparse
import sys
from pathlib import Path

from polytrack.video_check import check_video, summarise

DEFAULT_EXT = (".mp4", ".avi", ".mov", ".mkv", ".mts", ".m4v")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ext", nargs="+", default=list(DEFAULT_EXT))
    args = ap.parse_args()
    exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in args.ext}
    files = []
    for p in map(Path, args.paths):
        files.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in exts) if p.is_dir() else [p])
    results = [check_video(f) for f in files]
    print(summarise(results))
    sys.exit(1 if any(not r["ok"] for r in results) else 0)


if __name__ == "__main__":
    main()
