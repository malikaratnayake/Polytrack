"""
mot.py
======
Frame-level tracking evaluation (report item 9, tuning-plan item 2).

Compares predicted tracks against frame-level ground truth and reports the
numbers that separate a detector miss from an association break:

  recall / precision   - did every insect-frame get a point, and was every
                         point an insect?
  id_switches          - a ground-truth insect's matched predicted id changed
  fragmentations       - a ground-truth insect's coverage broke and resumed
  MOTA, IDF1           - the usual scalar summaries (CLEAR-MOT and ID
                         measures, Ristani et al. 2016)
  mostly_tracked       - ground-truth tracks covered for >= 80% of their life

Polytrack records one (x, y) point per insect per frame, not a box, so
matching is by centre distance (`match_distance`, pixels) rather than IoU.
HOTA is not implemented; it needs a similarity measure that point tracks do
not have without boxes.

Pure numpy/scipy; no video, no pandas - the loaders in this module accept
plain Python rows so tests and tools can feed either source.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

Point = tuple[float, float]
# frame -> {track_id: (x, y)}
FrameTracks = dict[int, dict[str, Point]]


# ---------------------------------------------------------------- loading

def load_mot_challenge(path: str | Path) -> FrameTracks:
    """MOTChallenge text: frame,id,bb_left,bb_top,bb_width,bb_height,... The
    box centre becomes the point. A 4-column file (frame,id,x,y) is read as
    points directly."""
    out: FrameTracks = defaultdict(dict)
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().startswith("#"):
                continue
            vals = [float(v) for v in row if v.strip() != ""]
            frame, tid = int(vals[0]), str(int(vals[1]))
            if len(vals) >= 6:
                x, y = vals[2] + vals[4] / 2.0, vals[3] + vals[5] / 2.0
            else:
                x, y = vals[2], vals[3]
            out[frame][tid] = (x, y)
    return dict(out)


def load_polytrack_dir(tracks_dir: str | Path) -> FrameTracks:
    """Every per-track CSV (nframe, x, y, ...) under a Polytrack output
    directory; the file stem is the track id. Rows with blank x/y (missing
    frames) are skipped. Post-processed copies are ignored."""
    import pandas as pd

    out: FrameTracks = defaultdict(dict)
    for path in sorted(Path(tracks_dir).rglob("*.csv")):
        if "verification_Info" in path.name or "post_processed" in path.name:
            continue
        try:
            df = pd.read_csv(path, skipinitialspace=True)
        except Exception:
            continue
        if not {"nframe", "x", "y"}.issubset(df.columns):
            continue
        df = df.dropna(subset=["x", "y"])
        for nframe, x, y in zip(df["nframe"], df["x"], df["y"]):
            out[int(nframe)][path.stem] = (float(x), float(y))
    return dict(out)


# ------------------------------------------------------------- evaluation

def _match_frame(gt: dict[str, Point], pred: dict[str, Point], max_dist: float,
                 prev_pairs: dict[str, str]) -> list[tuple[str, str]]:
    """Optimal one-to-one matching within max_dist. Pairs that matched in the
    previous frame get a small distance discount so a tie keeps its identity
    (the CLEAR-MOT convention)."""
    if not gt or not pred:
        return []
    g_ids, p_ids = list(gt), list(pred)
    cost = np.full((len(g_ids), len(p_ids)), 1e6)
    for i, g in enumerate(g_ids):
        for j, p in enumerate(p_ids):
            d = float(np.hypot(gt[g][0] - pred[p][0], gt[g][1] - pred[p][1]))
            if d <= max_dist:
                cost[i, j] = d - (1e-3 if prev_pairs.get(g) == p else 0.0)
    rows, cols = linear_sum_assignment(cost)
    return [(g_ids[i], p_ids[j]) for i, j in zip(rows, cols) if cost[i, j] < 1e5]


def evaluate_tracking(gt: FrameTracks, pred: FrameTracks, match_distance: float = 15.0) -> dict:
    frames = sorted(set(gt) | set(pred))
    tp = fp = fn = id_switches = 0
    gt_total = sum(len(v) for v in gt.values())
    last_pred_for_gt: dict[str, str] = {}
    prev_pairs: dict[str, str] = {}
    gt_frames: dict[str, list[int]] = defaultdict(list)       # frames each gt id exists
    gt_matched: dict[str, set[int]] = defaultdict(set)       # frames each gt id was matched
    pair_tp: dict[tuple[str, str], int] = defaultdict(int)   # for IDF1
    pred_len: dict[str, int] = defaultdict(int)
    gt_len: dict[str, int] = defaultdict(int)

    for frame in frames:
        g, p = gt.get(frame, {}), pred.get(frame, {})
        for tid in g:
            gt_frames[tid].append(frame)
            gt_len[tid] += 1
        for tid in p:
            pred_len[tid] += 1
        pairs = _match_frame(g, p, match_distance, prev_pairs)
        matched_g = {a for a, _ in pairs}
        matched_p = {b for _, b in pairs}
        tp += len(pairs)
        fn += len(g) - len(matched_g)
        fp += len(p) - len(matched_p)
        for a, b in pairs:
            gt_matched[a].add(frame)
            pair_tp[(a, b)] += 1
            if a in last_pred_for_gt and last_pred_for_gt[a] != b:
                id_switches += 1
            last_pred_for_gt[a] = b
        prev_pairs = dict(pairs)

    mostly_tracked = 0
    fragmentations = 0
    for tid, flist in gt_frames.items():
        covered = [f in gt_matched[tid] for f in flist]
        # A fragmentation is a covered -> uncovered transition that is
        # followed by covered frames again.
        for k in range(1, len(covered)):
            if covered[k - 1] and not covered[k] and any(covered[k:]):
                fragmentations += 1
        if covered and sum(covered) / len(covered) >= 0.8:
            mostly_tracked += 1

    # IDF1: best one-to-one assignment between gt ids and predicted ids by
    # matched frames, then F1 over identity-consistent frames.
    g_ids = sorted(gt_len)
    p_ids = sorted(pred_len)
    idtp = 0
    if g_ids and p_ids:
        m = np.zeros((len(g_ids), len(p_ids)))
        gi = {t: i for i, t in enumerate(g_ids)}
        pi = {t: i for i, t in enumerate(p_ids)}
        for (a, b), n in pair_tp.items():
            m[gi[a], pi[b]] = n
        r, c = linear_sum_assignment(-m)
        idtp = int(m[r, c].sum())
    pred_total = sum(pred_len.values())
    idf1 = 2 * idtp / (gt_total + pred_total) if (gt_total + pred_total) else None

    return {
        "gt_points": gt_total, "pred_points": pred_total,
        "tp": tp, "fp": fp, "fn": fn,
        "recall": tp / gt_total if gt_total else None,
        "precision": tp / pred_total if pred_total else None,
        "mota": 1 - (fn + fp + id_switches) / gt_total if gt_total else None,
        "idf1": idf1,
        "id_switches": id_switches,
        "fragmentations": fragmentations,
        "gt_tracks": len(gt_len), "pred_tracks": len(pred_len),
        "mostly_tracked": mostly_tracked,
        "match_distance": match_distance,
    }
