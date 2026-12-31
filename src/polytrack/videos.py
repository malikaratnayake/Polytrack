"""Which files count as videos, and which videos a run will process.

The command line, the desktop app and the tools all use this module, so they
always agree about what is in a folder. Standard library only.
"""

from __future__ import annotations

import fnmatch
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

# Marks a folder of stitched tracks (see track_stitching.py).
STITCH_MAP = "stitch_map.csv"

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
    """Every file below `root` whose name matches `pattern`, sorted. Leaves out
    second copies of the same insects: stitched tracks, and earlier results kept
    until their replacement is complete. To read those, give their own folder."""
    root, found = Path(root), []
    for folder, subfolders, files in os.walk(root):
        here = Path(folder)
        if here != root and STITCH_MAP in files:
            subfolders[:] = []
            continue
        subfolders[:] = [d for d in subfolders if d != PREVIOUS_DIRNAME]
        found += [here / name for name in files if fnmatch.fnmatch(name, pattern)]
    return sorted(found)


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


def relative_output_dirs(video_paths: list[str], input_root: str | Path | None) -> dict[str, str]:
    """{video path: sub-folder it sits in below the input folder, as a POSIX path}.

    A folder of videos in sub-folders is written to the same sub-folders of the
    output (<output>/Polytrack/<sub-folders>/<video name>/), so videos with the
    same name in different folders never share one output folder and the
    input layout is kept. A video directly in the input folder maps to "", so
    a flat input gives a flat output. No input folder (a single
    video file) maps everything to ""."""
    if input_root is None:
        return {v: "" for v in video_paths}
    root = Path(input_root).resolve()
    out: dict[str, str] = {}
    for v in video_paths:
        try:
            rel = Path(v).resolve().parent.relative_to(root)
        except ValueError:      # not under the input folder: keep it flat
            rel = Path(".")
        out[v] = "" if rel == Path(".") else rel.as_posix()
    return out


def output_root(video: str | Path, output: str | None) -> Path:
    """The ``Polytrack`` folder a video's results go in: in the output folder,
    or beside the video when none is set."""
    output = str(output or "").strip()
    return Path(output or Path(video).parent) / "Polytrack"


def output_folders(source: str | Path, output: str | None) -> dict[str, Path]:
    """{video: its output folder} for everything a run on `source` processes."""
    videos = find_videos(source).videos
    names = output_names(videos)
    below = relative_output_dirs(videos, source if output and Path(source).is_dir() else None)
    return {v: output_root(v, output) / below[v] / names[v] for v in videos}
