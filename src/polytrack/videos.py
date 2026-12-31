"""Which files count as videos, and which videos a run will process.

The command line, the desktop app and the tools all use this module, so they
always agree about what is in a folder. Standard library only.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# Lower case; compared with the lower-cased suffix, so .MP4 and .mp4 are the same.
VIDEO_SUFFIXES = frozenset({
    ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".mts", ".m2ts", ".h264", ".mpg", ".mpeg", ".wmv", ".webm",
})

# Earlier results kept while a video is processed again (see results_folder.py).
# Never searched for videos, tracks or labels.
PREVIOUS_DIRNAME = "_previous"

# Every per-video output folder holds this file.
_OUTPUT_MARKER = "config_copy.yaml"


def is_video(path: str | Path) -> bool:
    """True for a video file name. Hidden files (including the ``._`` files
    macOS leaves on camera cards) are never videos."""
    path = Path(path)
    return path.suffix.lower() in VIDEO_SUFFIXES and not path.name.startswith(".")


def in_previous_results(path: str | Path, root: str | Path) -> bool:
    """True when `path` lies in a ``_previous`` folder somewhere below `root`."""
    try:
        parts = Path(path).relative_to(root).parts
    except ValueError:
        return False
    return PREVIOUS_DIRNAME in parts


def find_result_files(root: str | Path, pattern: str) -> list[Path]:
    """Every file below `root` matching `pattern`, sorted, leaving out earlier
    results that are only being kept until their replacement is complete."""
    root = Path(root)
    return sorted(p for p in root.rglob(pattern) if not in_previous_results(p, root))


@dataclass
class VideoSearch:
    videos: list[str] = field(default_factory=list)
    # Videos in sub-folders that are left out because the folder itself has videos.
    ignored_in_subfolders: int = 0


def find_videos(source: str | Path) -> VideoSearch:
    """The videos a run on `source` processes, sorted by file name.

    A video file gives just that file. A folder gives the videos directly in
    it; only when it has none are its sub-folders searched. Polytrack's own
    output folders are skipped, so annotated videos are never tracked again.
    """
    source = Path(source)
    if source.is_file():
        return VideoSearch([str(source)])
    if not source.is_dir():
        return VideoSearch()

    top, nested = [], []
    for folder, subfolders, files in os.walk(source):
        here = Path(folder)
        if here != source and _OUTPUT_MARKER in files:
            subfolders[:] = []
            continue
        subfolders[:] = [d for d in subfolders if d != PREVIOUS_DIRNAME]
        found = [str(here / name) for name in files if is_video(name)]
        (top if here == source else nested).extend(found)

    def order(path: str):
        return os.path.basename(path), path

    if top:
        return VideoSearch(sorted(top, key=order), len(nested))
    return VideoSearch(sorted(nested, key=order))


def output_names(video_paths: list[str]) -> dict[str, str]:
    """{video path: name of its output folder}.

    Normally the file name without its extension. The extension is added
    (``clip_avi``, ``clip_mp4``) where that would make two videos share a folder,
    or put one video's folder inside another's (``day1.mp4`` beside a folder
    ``day1`` that also has videos).
    """
    def key(folder, name: str):
        return str(folder).lower(), name.lower()      # macOS and Windows ignore case

    stems = Counter(key(Path(v).parent, Path(v).stem) for v in video_paths)
    folders = {key(f.parent, f.name) for v in video_paths for f in Path(v).parents}
    names, taken = {}, set()

    def give(video: str, name: str) -> None:
        p, unique, n = Path(video), name, 2
        while key(p.parent, unique) in taken or key(p.parent, unique) in folders:
            unique, n = f"{name}_{n}", n + 1
        taken.add(key(p.parent, unique))
        names[video] = unique

    def plain(video: str) -> bool:
        k = key(Path(video).parent, Path(video).stem)
        return stems[k] == 1 and k not in folders

    for v in video_paths:                             # plain names first: they never change
        if plain(v):
            give(v, Path(v).stem)
    for v in video_paths:
        if not plain(v):
            give(v, f"{Path(v).stem}_{Path(v).suffix.lstrip('.')}")
    return names
