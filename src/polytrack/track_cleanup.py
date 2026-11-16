"""
track_cleanup.py
================
Offline clean-up of finished tracks (report item 19, offline half).

  find_duplicates   two tracks that sit within `max_distance` of each other
                    on at least `min_overlap_frames` shared frames, and for
                    at least `min_overlap_fraction` of the shorter one's
                    frames, are the same insect recorded twice (typically a
                    shadow or a track that was re-started beside itself).
  smooth_path       centred moving median then mean over detected frames
                    only, gaps left as gaps; reports per-point displacement
                    from the raw position so jitter and real turns can be
                    told apart afterwards.

Pure functions over {frame: (x, y)} paths; tools/clean_tracks.py applies
them to a Polytrack output directory and writes a report without touching
the original CSVs.
"""

from __future__ import annotations

import numpy as np

Path_ = dict[int, tuple[float, float]]


def find_duplicates(tracks: dict[str, Path_], max_distance: float = 12.0,
                    min_overlap_frames: int = 8, min_overlap_fraction: float = 0.6) -> list[tuple[str, str]]:
    """(keep, drop) pairs; the longer track (more points) is kept."""
    ids = sorted(tracks)
    pairs: list[tuple[str, str]] = []
    dropped: set[str] = set()
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if a in dropped or b in dropped:
                continue
            shared = sorted(set(tracks[a]) & set(tracks[b]))
            if len(shared) < min_overlap_frames:
                continue
            close = sum(1 for f in shared if np.hypot(tracks[a][f][0] - tracks[b][f][0],
                                                       tracks[a][f][1] - tracks[b][f][1]) <= max_distance)
            shorter = min(len(tracks[a]), len(tracks[b]))
            if close >= min_overlap_frames and close / shorter >= min_overlap_fraction:
                keep, drop = (a, b) if len(tracks[a]) >= len(tracks[b]) else (b, a)
                pairs.append((keep, drop))
                dropped.add(drop)
    return pairs


def smooth_path(path: Path_, window: int = 5) -> dict[int, tuple[float, float, float]]:
    """frame -> (x_smooth, y_smooth, displacement_from_raw). Window is
    forced odd; edges use the points available."""
    frames = sorted(path)
    if not frames:
        return {}
    window = max(1, window | 1)
    half = window // 2
    xs = np.array([path[f][0] for f in frames], dtype=float)
    ys = np.array([path[f][1] for f in frames], dtype=float)
    out = {}
    for k, f in enumerate(frames):
        lo, hi = max(0, k - half), min(len(frames), k + half + 1)
        sx = float(np.mean(np.sort(xs[lo:hi])[len(xs[lo:hi]) // 4: max(len(xs[lo:hi]) - len(xs[lo:hi]) // 4, 1)]))
        sy = float(np.mean(np.sort(ys[lo:hi])[len(ys[lo:hi]) // 4: max(len(ys[lo:hi]) - len(ys[lo:hi]) // 4, 1)]))
        out[f] = (sx, sy, float(np.hypot(sx - xs[k], sy - ys[k])))
    return out
