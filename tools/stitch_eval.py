#!/usr/bin/env python3
"""
stitch_eval.py
==============
Ground-truth tuning/evaluation harness for src/polytrack/track_stitching.py, run
against the labelled Motion-Classification dataset. Pass --data, or set
the POLYTRACK_MOTION_CLASSIFICATION_DATA environment variable.

Polytrack itself has no labelled field data to compute real
track-reconstruction metrics against (see analyze_run.py's proxy-only
approach - track length, verification ratio, etc). This script closes that
gap for the stitcher specifically by manufacturing real ground truth: take
a known-good, long insect track, cut it into 2-3 tracklets with a deleted
gap of G frames at each cut (simulating an occlusion/detector miss), and
check whether the stitcher reassembles exactly those pieces without
merging in anything else.

Fragmentation and evaluation both happen per *station* - the filename
prefix shared by every track from one source video (e.g.
"FarmA_L2_S10_250729_110800", from track_classification.csv's
`filepath` column) - mirroring how tools/stitch_tracks.py is actually used:
once per Polytrack output directory / source video, never across videos.
Distractors for a station are every other track (insect and not_insect)
from that same station, so the matcher has to avoid false merges under the
clutter that would really be present in that run.

Usage
-----
    python tools/stitch_eval.py --data /path/to/Motion-Classification/data
    python tools/stitch_eval.py --data ... --sweep
    python tools/stitch_eval.py --data ... --gaps 5,15,30,45,60,90 --min-len 120
    python tools/stitch_eval.py --data ... --param-sweep --gaps 60
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polytrack.track_stitching import StitchConfig, build_tracklet, stitch  # noqa: E402
from polytrack.validation.tracks import load_track_csv, track_points_by_frame  # noqa: E402


def _station_key(stem: str) -> str:
    """Every track from one source video shares a filename prefix ending in
    a purely-numeric insect id (see the Motion-Classification name_mapping)
    - stripping that trailing id groups tracks back into their source
    video/station, which is the population one real Polytrack run would
    actually produce."""
    return re.sub(r"_\d+$", "", stem)


def load_labelled_index(data_dir: Path) -> pd.DataFrame:
    csv_path = data_dir / "track_classification.csv"
    df = pd.read_csv(csv_path)
    df["abspath"] = df["filepath"].apply(lambda p: (data_dir / str(p).lstrip("./")).resolve())
    df["stem"] = df["abspath"].apply(lambda p: p.stem)
    df["station"] = df["stem"].apply(_station_key)
    return df


def detected_length(path: Path) -> int:
    return int(track_points_by_frame(load_track_csv(path)).shape[0])


def fragment_track(df: pd.DataFrame, n_pieces: int, gap: int) -> list[pd.DataFrame] | None:
    """Cut df into n_pieces contiguous pieces, deleting `gap` frames at each
    interior cut (so a downstream Link between adjacent pieces has exactly
    gap = b.first_frame - a.last_frame == gap). Cuts are placed at
    evenly-spaced positions among the track's *detected* points so every
    resulting piece has real geometry at both ends. Returns None if the
    track doesn't have enough detected points to support n_pieces pieces,
    or if the gap removal leaves any piece with fewer than 3 detections."""
    points = track_points_by_frame(df)
    if len(points) < n_pieces * 5:
        return None

    n_cuts = n_pieces - 1
    fractions = np.linspace(0, 1, n_pieces + 1)[1:-1]
    cut_frames = []
    for frac in fractions:
        idx = int(round(frac * (len(points) - 1)))
        idx = min(max(idx, 2), len(points) - 3)
        cut_frames.append(int(points.iloc[idx]["nframe"]))

    pieces = []
    start = int(df["nframe"].min())
    for i in range(n_pieces):
        end = cut_frames[i] if i < n_cuts else int(df["nframe"].max())
        piece = df[(df["nframe"] >= start) & (df["nframe"] <= end)].copy()
        pieces.append(piece)
        if i < n_cuts:
            start = cut_frames[i] + gap

    for piece in pieces:
        if len(track_points_by_frame(piece)) < 3:
            return None
    return pieces


@dataclass
class EvalConfig:
    min_len: int = 120
    max_stations: int = 30
    max_fragment_tracks_per_station: int = 8
    max_distractors_per_station: int = 40
    frag_pieces: tuple[int, ...] = (2, 3)
    seed: int = 0


@dataclass
class StationResult:
    station: str
    n_fragmented_origins: int
    n_fragments: int
    n_distractors: int
    true_pairs: int
    links_correct: int
    links_false: int
    perfect_reconstructions: int
    failed_pairs: list[tuple] = field(default_factory=list)


def evaluate_station(
    df_index: pd.DataFrame,
    station: str,
    cfg: StitchConfig,
    eval_cfg: EvalConfig,
    gap: int,
    rng: np.random.Generator,
) -> StationResult | None:
    station_rows = df_index[df_index["station"] == station]
    stem_to_path = dict(zip(station_rows["stem"], station_rows["abspath"]))
    insect_stems = station_rows.loc[station_rows["label"] == "insect", "stem"].tolist()

    lengths = {stem: detected_length(stem_to_path[stem]) for stem in insect_stems}
    candidates = [stem for stem, n in lengths.items() if n >= eval_cfg.min_len]
    rng.shuffle(candidates)
    candidates = candidates[: eval_cfg.max_fragment_tracks_per_station]
    if not candidates:
        return None

    tracklets = []
    origin_of: dict[str, str | None] = {}
    frag_order: dict[str, list[str]] = {}
    true_pairs = 0
    n_fragmented = 0

    piece_choices = rng.choice(eval_cfg.frag_pieces, size=len(candidates))
    for stem, n_pieces in zip(candidates, piece_choices):
        full_df = load_track_csv(stem_to_path[stem])
        pieces = fragment_track(full_df, int(n_pieces), gap)
        if pieces is None:
            continue
        frag_keys = []
        for i, piece in enumerate(pieces):
            key = f"{stem}__frag{i}"
            t = build_tracklet(key, piece)
            if t is None:
                continue
            tracklets.append(t)
            origin_of[key] = stem
            frag_keys.append(key)
        if len(frag_keys) < 2:
            continue
        n_fragmented += 1
        frag_order[stem] = frag_keys
        true_pairs += len(frag_keys) - 1

    if n_fragmented == 0:
        return None

    distractor_stems = [s for s in station_rows["stem"].tolist() if s not in candidates]
    rng.shuffle(distractor_stems)
    for stem in distractor_stems[: eval_cfg.max_distractors_per_station]:
        d_df = load_track_csv(stem_to_path[stem])
        t = build_tracklet(stem, d_df)
        if t is not None:
            tracklets.append(t)
            origin_of[stem] = None

    if len(tracklets) < 2:
        return None

    chains, accepted, _ = stitch(tracklets, cfg)

    links_correct = 0
    links_false = 0
    failed_pairs = []
    correct_pair_keys = set()
    for link in accepted:
        origin_a, origin_b = origin_of.get(link.a_key), origin_of.get(link.b_key)
        if origin_a is not None and origin_a == origin_b:
            links_correct += 1
            correct_pair_keys.add((link.a_key, link.b_key))
        else:
            links_false += 1

    for stem, frag_keys in frag_order.items():
        for i in range(len(frag_keys) - 1):
            pair = (frag_keys[i], frag_keys[i + 1])
            if pair not in correct_pair_keys:
                failed_pairs.append((stem, gap, pair))

    # A chain reconstructs its origin exactly iff it equals that origin's
    # fragment list in order (no missing pair, no distractor spliced in).
    perfect = 0
    reconstructed = {tuple(c) for c in chains}
    for frag_keys in frag_order.values():
        if tuple(frag_keys) in reconstructed:
            perfect += 1

    return StationResult(
        station=station,
        n_fragmented_origins=n_fragmented,
        n_fragments=sum(len(v) for v in frag_order.values()),
        n_distractors=len(tracklets) - sum(len(v) for v in frag_order.values()),
        true_pairs=true_pairs,
        links_correct=links_correct,
        links_false=links_false,
        perfect_reconstructions=perfect,
        failed_pairs=failed_pairs,
    )


def run_eval(data_dir: Path, cfg: StitchConfig, eval_cfg: EvalConfig, gap: int) -> dict:
    df_index = load_labelled_index(data_dir)
    station_counts = df_index[df_index["label"] == "insect"].groupby("station").size()
    eligible_stations = station_counts[station_counts >= 2].index.tolist()

    rng = np.random.default_rng(eval_cfg.seed)
    rng.shuffle(eligible_stations)
    eligible_stations = eligible_stations[: eval_cfg.max_stations]

    results = []
    for station in eligible_stations:
        # zlib.crc32, not the builtin hash(): str hashing is randomized per
        # process (no PYTHONHASHSEED pinned here), which would silently
        # make --seed non-reproducible run to run.
        station_rng = np.random.default_rng(eval_cfg.seed ^ zlib.crc32(station.encode()))
        result = evaluate_station(df_index, station, cfg, eval_cfg, gap, station_rng)
        if result is not None:
            results.append(result)

    if not results:
        return {
            "gap": gap, "n_stations": 0, "n_origins": 0, "n_pairs": 0,
            "recall": None, "precision": None, "perfect_rate": None,
            "links_correct": 0, "links_false": 0, "failed_pairs": [],
        }

    n_origins = sum(r.n_fragmented_origins for r in results)
    n_pairs = sum(r.true_pairs for r in results)
    links_correct = sum(r.links_correct for r in results)
    links_false = sum(r.links_false for r in results)
    perfect = sum(r.perfect_reconstructions for r in results)
    failed_pairs = [p for r in results for p in r.failed_pairs]

    recall = links_correct / n_pairs if n_pairs else None
    total_links = links_correct + links_false
    precision = links_correct / total_links if total_links else None
    perfect_rate = perfect / n_origins if n_origins else None

    return {
        "gap": gap,
        "n_stations": len(results),
        "n_origins": n_origins,
        "n_pairs": n_pairs,
        "recall": recall,
        "precision": precision,
        "perfect_rate": perfect_rate,
        "links_correct": links_correct,
        "links_false": links_false,
        "failed_pairs": failed_pairs,
    }


def _fmt_pct(value):
    return "-" if value is None else f"{100 * value:5.1f}%"


def print_table(rows: list[dict], label_col: str, label_fmt=str) -> None:
    header = f"{'':>10} {'stations':>8} {'origins':>7} {'pairs':>6} {'recall':>7} {'precision':>9} {'perfect':>8} {'false':>6}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{label_fmt(row[label_col]):>10} {row['n_stations']:>8} {row['n_origins']:>7} "
            f"{row['n_pairs']:>6} {_fmt_pct(row['recall']):>7} {_fmt_pct(row['precision']):>9} "
            f"{_fmt_pct(row['perfect_rate']):>8} {row['links_false']:>6}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_data = os.environ.get("POLYTRACK_MOTION_CLASSIFICATION_DATA")
    parser.add_argument("--data", type=Path, required=default_data is None,
                         default=Path(default_data) if default_data else None,
                         help="Path to the labelled Motion-Classification dataset. Falls back to "
                              "the POLYTRACK_MOTION_CLASSIFICATION_DATA env var if unset.")
    parser.add_argument("--min-len", type=int, default=120, help="Minimum detected frames for a track to be fragmented.")
    parser.add_argument("--max-stations", type=int, default=30)
    parser.add_argument("--max-fragment-tracks-per-station", type=int, default=8)
    parser.add_argument("--max-distractors-per-station", type=int, default=40)
    parser.add_argument("--gaps", type=str, default="30", help="Comma-separated occlusion gap sizes (frames) to test.")
    parser.add_argument("--sweep", action="store_true", help="Report one row per gap value in --gaps.")
    parser.add_argument("--param-sweep", action="store_true", help="At the hardest (largest) gap, also compare a small grid of gate parameters.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jump-distance", type=float, default=50.0)
    parser.add_argument("--max-gap-frames", type=int, default=90)
    parser.add_argument("--heading-max-deg", type=float, default=60.0)
    parser.add_argument("--show-failures", type=int, default=10, help="Print up to N missed true pairs for the hardest gap.")
    args = parser.parse_args()

    if not (args.data / "track_classification.csv").exists():
        parser.error(f"{args.data} does not contain track_classification.csv")

    eval_cfg = EvalConfig(
        min_len=args.min_len,
        max_stations=args.max_stations,
        max_fragment_tracks_per_station=args.max_fragment_tracks_per_station,
        max_distractors_per_station=args.max_distractors_per_station,
        seed=args.seed,
    )
    base_cfg = StitchConfig(
        jump_distance=args.jump_distance,
        max_gap_frames=args.max_gap_frames,
        heading_max_deg=args.heading_max_deg,
    )

    gaps = [int(g) for g in args.gaps.split(",")]
    rows = [run_eval(args.data, base_cfg, eval_cfg, gap) for gap in gaps]

    print(f"\n=== Gap sweep (jump_distance={base_cfg.jump_distance}, "
          f"max_gap_frames={base_cfg.max_gap_frames}, heading_max_deg={base_cfg.heading_max_deg}) ===")
    print_table(rows, "gap", lambda g: f"gap={g}")

    hardest = max(rows, key=lambda r: r["gap"])
    if args.show_failures and hardest["failed_pairs"]:
        print(f"\nSample missed true pairs at gap={hardest['gap']} (up to {args.show_failures}):")
        for stem, gap, (a_key, b_key) in hardest["failed_pairs"][: args.show_failures]:
            print(f"  {stem}  (gap={gap})  {a_key} -/-> {b_key}")

    if args.param_sweep:
        hardest_gap = max(gaps)
        print(f"\n=== Parameter sweep at gap={hardest_gap} ===")
        variants = {
            "baseline": base_cfg,
            "wider_gate (jump_distance x2)": replace(base_cfg, jump_distance=base_cfg.jump_distance * 2),
            "looser_heading (max_deg=120)": replace(base_cfg, heading_max_deg=120.0),
            "stricter_heading (max_deg=30)": replace(base_cfg, heading_max_deg=30.0),
            "higher_speed_gain (x2)": replace(base_cfg, gate_speed_multiplier=base_cfg.gate_speed_multiplier * 2),
        }
        param_rows = []
        for name, cfg in variants.items():
            result = run_eval(args.data, cfg, eval_cfg, hardest_gap)
            result["gap"] = name
            param_rows.append(result)
        print_table(param_rows, "gap", str)


if __name__ == "__main__":
    main()
