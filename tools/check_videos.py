#!/usr/bin/env python
"""Check videos are readable before a batch run.

    python tools/check_videos.py <video or folder> [...] [--ext .mp4 .avi ...]

Opens each video, reads its first frame and a frame near its reported end,
and lists unreadable or possibly truncated files. Exit status is 1 if any
video cannot be read at all.
"""
import argparse
import sys
from pathlib import Path

from polytrack.video_check import check_video, summarise
from polytrack.videos import VIDEO_SUFFIXES

DEFAULT_EXT = tuple(sorted(VIDEO_SUFFIXES))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ext", nargs="+", default=list(DEFAULT_EXT))
    args = ap.parse_args()
    exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in args.ext}
    files = []
    for p in map(Path, args.paths):
        files.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in exts and not f.name.startswith(".")) if p.is_dir() else [p])
    results = [check_video(f) for f in files]
    print(summarise(results))
    sys.exit(1 if any(not r["ok"] for r in results) else 0)


if __name__ == "__main__":
    main()
