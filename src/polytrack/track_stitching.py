"""
track_stitching.py
===================
Offline post-processing that reconstructs full insect trajectories from the
tracklets Polytrack's online tracker leaves fragmented after an occlusion
timeout (see insect_recorder.save_track / max_occlusions). Once a track's
occlusion budget is exceeded it is saved and its id leaves the active pool;
relink_missing_tracks (insect_tracker.py) only rescues a track still inside
that budget, so a later re-detection of the same insect graduates as a brand
new id instead. This module bridges that seam after the fact: it reads the
per-track CSVs a Polytrack run already wrote, links tracklets that are
motion/species-consistent across the gap between them, and re-emits merged
tracks in the same on-disk schema so downstream tooling (analyze_run.py,
evaluate_annotations.py, the Validation UI) works on the result unchanged.

This module never runs the tracker or opens a video; it is a disk-to-disk
(or in-memory, for tools/stitch_eval.py) transform of tracker output.

Pipeline
--------
1. build_tracklet / load_tracklets_from_dir - load a tracklet's trajectory
   and derive its endpoint position/velocity, species, and DL-confirmation.
2. generate_candidate_links - directed A->B link proposals gated on timing,
   motion prediction (mirrors insect_tracker._build_gate_vector), heading
   consistency, and species.
3. resolve_chains - global one-predecessor/one-successor assignment via
   scipy.optimize.linear_sum_assignment over the candidate links.
4. merge_tracklets / write_stitched_run - concatenate each chain's rows in
   frame order, linearly bridging the gap between consecutive members.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from polytrack.track_verification import is_verified, track_spread
from polytrack.validation.discovery import discover_verification_rows, norm_path
from polytrack.validation.tracks import load_track_csv, track_points_by_frame

STITCH_METHOD = "stitch"

# Polytrack's own naming convention (see insect_recorder.save_track):
# <output_dir_basename>_<species>_<insect_num>.csv. species is always a
# single config-declared label (no underscores), insect_num is always
# digits (see generate_insect_num), so parsing from the right is
# unambiguous even when the output-dir basename itself contains underscores.
_TRACK_NAME_RE = re.compile(r"^(?P<prefix>.+)_(?P<species>[^_]+)_(?P<insect_num>\d+)$")

# Other CSVs Polytrack/this module writes alongside per-track CSVs under the
# same directory - never treated as a tracklet to load.
_NON_TRACK_SUFFIXES = ("-post_processed", "_verification_Info", "_stitch_map", "_flower_positions")


@dataclass
class StitchConfig:
    # Base association distance (px/frame gap of 0). Tuned via
    # tools/stitch_eval.py against the Motion-Classification ground-truth
    # harness: config.yaml's own jump_distance[0]=50 (tuned for frame-to-
    # frame association) is measurably looser than optimal for stitching
    # tracklet endpoints - 35 gave better precision at no recall cost,
    # since the heading term below (not the spatial gate) was the binding
    # constraint on recall in every configuration tested.
    jump_distance: float = 35.0
    # Same adaptive-gate shape as insect_tracker._build_gate_vector: widen
    # with the tracklet's own exit speed and with the gap length, capped.
    gate_speed_multiplier: float = 2.0
    gate_missing_growth_px: float = 5.0
    gate_missing_growth_cap_frames: int = 10
    gate_max_multiplier: float = 3.0
    # Longest gap (frames) between tracklets worth even considering.
    max_gap_frames: int = 60
    # Hard reject: max angle (degrees) between a tracklet's own heading and
    # the bridging vector to the next tracklet's start. 150, not the
    # initially-assumed 60, per stitch_eval evidence: real insect flight
    # turns/hovers enough near a fragmentation seam that a tight hard cutoff
    # rejected most true pairs outright, which *also* hurt precision (the
    # assignment then had to settle for a worse alternative link instead of
    # leaving the tracklet unmatched). A generous hard bound plus the soft
    # w_heading cost below let the global assignment rank plausibility
    # instead of using a binary cliff - this alone roughly doubled recall at
    # every gap size tested while also improving precision.
    heading_max_deg: float = 150.0
    # Soft cost weights (tie-breakers within the assignment, not hard gates
    # except where noted above).
    w_heading: float = 2.0
    w_appearance: float = 0.0
    # Ceiling on total link cost. None => derived per-link from the gate.
    max_link_cost: float | None = None
    # Forbid a link between two DL-confirmed tracklets of different species.
    species_strict: bool = True
    # Points used to fit exit/entry velocity by least squares.
    velocity_window: int = 5


@dataclass
class Tracklet:
    key: str
    df: pd.DataFrame  # full raw per-frame rows (incl. internal gap rows), sorted by nframe
    species: str | None
    dl_confirmed: bool
    first_frame: int
    last_frame: int
    first_pos: np.ndarray
    last_pos: np.ndarray
    head_velocity: np.ndarray
    tail_velocity: np.ndarray
    detected_frames: int
    source_path: Path | None = None


@dataclass
class Link:
    a_key: str
    b_key: str
    gap: int
    spatial_cost: float
    heading_deg: float | None
    appearance_cost: float | None
    total_cost: float


def _fit_velocity(points: pd.DataFrame) -> np.ndarray:
    """Least-squares velocity (px/frame) over a short window of points.
    A single point can't imply a heading; a degenerate (all-same-frame)
    window can't either - both return zero rather than raising, since a
    zero-velocity tracklet end is a legitimate (if ambiguous) case, not an
    error."""
    n = len(points)
    if n < 2:
        return np.zeros(2)
    frames = points["nframe"].to_numpy(dtype=float)
    if frames.max() == frames.min():
        return np.zeros(2)
    vx = np.polyfit(frames, points["x"].to_numpy(dtype=float), 1)[0]
    vy = np.polyfit(frames, points["y"].to_numpy(dtype=float), 1)[0]
    return np.array([vx, vy])


def build_tracklet(
    key: str,
    df: pd.DataFrame,
    species: str | None = None,
    dl_confirmed: bool = False,
    source_path: Path | None = None,
    velocity_window: int = 5,
) -> Tracklet | None:
    """Derive a Tracklet's endpoint geometry from its full per-frame rows.
    Returns None if the tracklet has no detected (non-gap) positions at
    all - nothing to link on."""
    points = track_points_by_frame(df)
    if points.empty:
        return None
    first = points.iloc[0]
    last = points.iloc[-1]
    return Tracklet(
        key=key,
        df=df.sort_values("nframe").reset_index(drop=True),
        species=species,
        dl_confirmed=dl_confirmed,
        first_frame=int(first["nframe"]),
        last_frame=int(last["nframe"]),
        first_pos=np.array([float(first["x"]), float(first["y"])]),
        last_pos=np.array([float(last["x"]), float(last["y"])]),
        head_velocity=_fit_velocity(points.head(velocity_window)),
        tail_velocity=_fit_velocity(points.tail(velocity_window)),
        detected_frames=len(points),
        source_path=source_path,
    )


def _parse_species(stem: str) -> str | None:
    match = _TRACK_NAME_RE.match(stem)
    return match.group("species") if match else None


def discover_track_csvs(tracks_dir: Path) -> list[Path]:
    paths = []
    for path in sorted(Path(tracks_dir).rglob("*.csv")):
        if any(path.stem.endswith(suffix) for suffix in _NON_TRACK_SUFFIXES):
            continue
        paths.append(path)
    return paths


def load_tracklets_from_dir(tracks_dir: Path, velocity_window: int = 5) -> list[Tracklet]:
    """Load every track CSV under tracks_dir as a Tracklet, enriching with
    species (parsed from Polytrack's filename convention) and DL-confirmation
    (joined from any *_verification_Info.csv rows present)."""
    tracks_dir = Path(tracks_dir)
    # Keyed by resolved absolute path rather than the raw "filename" field -
    # unverified tracks record a relative "unverified/<name>.csv" filename
    # (see Recorder.save_track), which collides with nothing when matched
    # against a bare path.name.
    verification_by_path = {row["file"]: row for row in discover_verification_rows(tracks_dir)}

    tracklets = []
    for path in discover_track_csvs(tracks_dir):
        df = load_track_csv(path)
        info = verification_by_path.get(norm_path(str(path)))
        tracklet = build_tracklet(
            key=path.stem,
            df=df,
            species=_parse_species(path.stem),
            dl_confirmed=bool(info and info.get("verified")),
            source_path=path,
            velocity_window=velocity_window,
        )
        if tracklet is not None:
            tracklets.append(tracklet)
    return tracklets


def _adaptive_gate(cfg: StitchConfig, speed: float, gap: int) -> float:
    """Same shape as insect_tracker._build_gate_vector's per-track gate:
    widens with exit speed and with gap length, capped at a multiple of the
    base jump distance so a long-missing or fast-noisy tracklet can't grow a
    gate wide enough to steal a link that plausibly belongs elsewhere."""
    missing = min(gap, cfg.gate_missing_growth_cap_frames)
    gate = cfg.jump_distance + cfg.gate_speed_multiplier * speed + cfg.gate_missing_growth_px * missing
    return min(gate, cfg.jump_distance * cfg.gate_max_multiplier)


def _heading_deviation_deg(tail_velocity: np.ndarray, bridge_vector: np.ndarray, head_velocity: np.ndarray) -> float | None:
    """Worst-case angle (degrees) between the bridging vector (A's exit ->
    B's entry) and either endpoint's own heading. None if the bridge has
    ~zero length or both tracklets are ~stationary - heading is simply
    undefined then, not a hard fail (callers treat None as "no penalty,
    can't judge either way")."""
    bridge_norm = float(np.hypot(*bridge_vector))
    if bridge_norm < 1e-6:
        return None
    angles = []
    for velocity in (tail_velocity, head_velocity):
        speed = float(np.hypot(*velocity))
        if speed < 1e-6:
            continue
        cos = float(np.dot(velocity, bridge_vector)) / (speed * bridge_norm)
        angles.append(math.degrees(math.acos(min(1.0, max(-1.0, cos)))))
    return max(angles) if angles else None


def generate_candidate_links(
    tracklets: list[Tracklet],
    cfg: StitchConfig,
    appearance_fn=None,
) -> list[Link]:
    """Every directed A->B link that survives the temporal, motion,
    heading, and species gates. appearance_fn(a, b) -> float | None is an
    optional extra cost term (e.g. a crop-histogram distance); left None,
    stitching runs on motion + species alone."""
    links = []
    for a in tracklets:
        for b in tracklets:
            if a is b:
                continue
            gap = b.first_frame - a.last_frame
            if gap < 1 or gap > cfg.max_gap_frames:
                continue
            if (
                cfg.species_strict
                and a.dl_confirmed
                and b.dl_confirmed
                and a.species
                and b.species
                and a.species != b.species
            ):
                continue

            speed = float(np.hypot(*a.tail_velocity))
            predicted = a.last_pos + a.tail_velocity * gap
            spatial_cost = float(np.hypot(*(predicted - b.first_pos)))
            gate = _adaptive_gate(cfg, speed, gap)
            if spatial_cost > gate:
                continue

            bridge_vector = b.first_pos - a.last_pos
            heading_deg = _heading_deviation_deg(a.tail_velocity, bridge_vector, b.head_velocity)
            if heading_deg is not None and heading_deg > cfg.heading_max_deg:
                continue

            appearance_cost = appearance_fn(a, b) if appearance_fn else None
            total_cost = (
                spatial_cost
                + cfg.w_heading * (heading_deg or 0.0)
                + cfg.w_appearance * (appearance_cost or 0.0)
            )
            max_cost = cfg.max_link_cost if cfg.max_link_cost is not None else gate + cfg.w_heading * cfg.heading_max_deg
            if total_cost > max_cost:
                continue

            links.append(Link(a.key, b.key, gap, spatial_cost, heading_deg, appearance_cost, total_cost))
    return links


def resolve_chains(tracklets: list[Tracklet], links: list[Link]) -> tuple[list[list[str]], list[Link]]:
    """Global one-predecessor/one-successor assignment over the candidate
    links (a tail x head cost matrix solved with the Hungarian algorithm),
    then walk the accepted A->B pointers into chains. Chains can't cycle:
    every accepted link goes strictly forward in frame (gap >= 1 in
    generate_candidate_links), so the successor graph is a DAG."""
    keys = [t.key for t in tracklets]
    if not keys:
        return [], []
    index = {key: i for i, key in enumerate(keys)}
    n = len(keys)
    big = 1e9
    cost = np.full((n, n), big)
    best_link: dict[tuple[int, int], Link] = {}
    for link in links:
        i, j = index[link.a_key], index[link.b_key]
        if link.total_cost < cost[i, j]:
            cost[i, j] = link.total_cost
            best_link[(i, j)] = link

    row_ind, col_ind = linear_sum_assignment(cost)
    accepted = []
    successor: dict[str, str] = {}
    for i, j in zip(row_ind, col_ind):
        if cost[i, j] >= big:
            continue
        link = best_link[(i, j)]
        accepted.append(link)
        successor[link.a_key] = link.b_key

    predecessor_keys = {link.b_key for link in accepted}
    chains = []
    visited = set()
    for t in tracklets:
        if t.key in predecessor_keys or t.key in visited:
            continue
        chain = [t.key]
        visited.add(t.key)
        cur = t.key
        while cur in successor and successor[cur] not in visited:
            cur = successor[cur]
            chain.append(cur)
            visited.add(cur)
        chains.append(chain)
    return chains, accepted


def _bridge_gap(a: Tracklet, b: Tracklet) -> pd.DataFrame | None:
    """Linearly interpolated rows for the frames between two stitched
    tracklets that Polytrack never wrote (the insect went undetected across
    the seam). Tagged detection_method="stitch" so they're distinguishable
    from real detections on inspection."""
    gap = b.first_frame - a.last_frame
    if gap <= 1:
        return None
    frames = np.arange(a.last_frame + 1, b.first_frame)
    t_frac = (frames - a.last_frame) / gap
    xs = a.last_pos[0] + t_frac * (b.first_pos[0] - a.last_pos[0])
    ys = a.last_pos[1] + t_frac * (b.first_pos[1] - a.last_pos[1])
    row = {
        "nframe": frames,
        "x": np.round(xs).astype(int),
        "y": np.round(ys).astype(int),
    }
    extra_columns = (set(a.df.columns) | set(b.df.columns)) - {"nframe", "x", "y"}
    for col in extra_columns:
        row[col] = "stitch" if col == "detection_method" else None
    return pd.DataFrame(row)


def merge_tracklets(chain_keys: list[str], by_key: dict[str, Tracklet]) -> pd.DataFrame:
    """Concatenate a chain's per-frame rows in frame order, bridging the
    gap between consecutive members. A singleton chain returns its one
    tracklet's rows unchanged."""
    parts = [by_key[chain_keys[0]].df]
    for i in range(len(chain_keys) - 1):
        a, b = by_key[chain_keys[i]], by_key[chain_keys[i + 1]]
        bridge = _bridge_gap(a, b)
        if bridge is not None:
            parts.append(bridge)
        parts.append(b.df)
    with warnings.catch_warnings():
        # A bridge frame's optional columns (flower/confidence/...) are
        # entirely None - harmless (pandas warns only about how a future
        # version will pick the resulting dtype, not about the values).
        warnings.filterwarnings("ignore", category=FutureWarning)
        merged = pd.concat(parts, ignore_index=True)
    return merged.sort_values("nframe").reset_index(drop=True)


def stitch(
    tracklets: list[Tracklet],
    cfg: StitchConfig,
    appearance_fn=None,
) -> tuple[list[list[str]], list[Link], dict[str, pd.DataFrame]]:
    """Run the full pipeline (stages 2-4) over an already-loaded set of
    tracklets. Returns (chains, accepted_links, merged_by_chain_head) where
    merged_by_chain_head keys each chain's merged DataFrame by its first
    member's key."""
    links = generate_candidate_links(tracklets, cfg, appearance_fn)
    chains, accepted = resolve_chains(tracklets, links)
    by_key = {t.key: t for t in tracklets}
    merged = {chain[0]: merge_tracklets(chain, by_key) for chain in chains}
    return chains, accepted, merged


_POLYTRACK_COLUMN_ORDER = (
    "nframe", "x", "y", "flower", "insect_area", "detection_method", "confidence",
    "yolo_x", "yolo_y", "yolo_w", "yolo_h",
)


def _reorder_for_polytrack_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Column order matching Polytrack's own per-track CSV schema (see
    insect_recorder.save_track). Only reorders columns actually present -
    inputs from other sources (e.g. the Motion-Classification dataset) may
    carry only a subset (nframe, x, y)."""
    ordered = [c for c in _POLYTRACK_COLUMN_ORDER if c in df.columns]
    remaining = [c for c in df.columns if c not in ordered]
    return df[ordered + remaining]


VERIFICATION_COLUMNS = (
    "filename", "verification", "confidence", "track_length", "detected_frames",
    "distance", "displacement", "dl_confirmed_ratio", "trait_score", "trait_label",
    "confidence_mean", "confidence_median", "dl_detection_count",
    "spread",
)


def _fmt(value, digits: int = 6) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _verification_row(filename: str, merged: pd.DataFrame,
                      verified_ratio_threshold: float = 0.25,
                      stationary_max_displacement: float = 6.0,
                      stationary_min_spread: float = 0.0) -> dict:
    """Best-effort *_verification_Info.csv row for a merged track, matching
    insect_recorder.VERIFICATION_COLUMNS so analyze_run.py and
    evaluate_annotations.py read it unchanged. TRAIT scoring and the
    original threshold-based `verified` flag are the online tracker's job,
    not this module's. `verification` uses the same rule as the recorder
    (track_verification.is_verified), and trait_score/
    trait_label are always blank."""
    has_xy = "x" in merged.columns and "y" in merged.columns
    valid = merged.dropna(subset=["x", "y"]) if has_xy else merged.iloc[0:0]
    if valid.empty:
        row = {col: "" for col in VERIFICATION_COLUMNS}
        row["filename"] = filename
        row["track_length"] = 0
        row["detected_frames"] = 0
        return row

    first, last = valid.iloc[0], valid.iloc[-1]
    track_length = int(last["nframe"] - first["nframe"] + 1)
    detected_frames = len(valid)
    displacement = float(np.hypot(last["x"] - first["x"], last["y"] - first["y"]))
    spread = track_spread(valid["x"].astype(float), valid["y"].astype(float))
    diffs = valid[["x", "y"]].astype(float).diff().dropna()
    distance = float(np.hypot(diffs["x"], diffs["y"]).sum()) if not diffs.empty else 0.0

    dl_confirmed_ratio = confidence_mean = confidence_median = None
    dl_detection_count = 0
    if "detection_method" in valid.columns:
        real_rows = valid[valid["detection_method"] != STITCH_METHOD]
        dl_rows = valid[valid["detection_method"] == "dl"]
        if len(real_rows) > 0:
            dl_confirmed_ratio = len(dl_rows) / len(real_rows)
        if "confidence" in valid.columns and len(dl_rows) > 0:
            conf = pd.to_numeric(dl_rows["confidence"], errors="coerce").dropna()
            if len(conf) > 0:
                confidence_mean = float(conf.mean())
                confidence_median = float(conf.median())
                dl_detection_count = int(len(conf))

    return {
        "filename": filename,
        "verification": str(is_verified(
            dl_detection_count > 0, dl_confirmed_ratio, displacement,
            verified_ratio_threshold, stationary_max_displacement,
            spread=spread, min_spread=stationary_min_spread)),
        "confidence": "",
        "track_length": track_length,
        "detected_frames": detected_frames,
        "distance": _fmt(distance, 3),
        "displacement": _fmt(displacement, 3),
        "dl_confirmed_ratio": _fmt(dl_confirmed_ratio),
        "trait_score": "",
        "trait_label": "",
        "confidence_mean": _fmt(confidence_mean),
        "confidence_median": _fmt(confidence_median),
        "dl_detection_count": dl_detection_count,
        "spread": _fmt(spread, 3),
    }


def _infer_video_name(tracklets: list[Tracklet], out_dir: Path) -> str:
    """Match the video_name prefix insect_recorder._append_verification_info
    used for the original run, so the stitched verification file sits next
    to the stitched track CSVs under the name analyze_run.py already knows
    how to find (<video_name>_verification_Info.csv)."""
    for t in tracklets:
        if t.source_path is None:
            continue
        parent = t.source_path.parent
        existing = sorted(parent.glob("*_verification_Info.csv"))
        if existing:
            return existing[0].name[: -len("_verification_Info.csv")]
        return parent.name
    return out_dir.parent.name or out_dir.name


def write_stitched_run(tracklets: list[Tracklet], chains: list[list[str]], accepted: list[Link], out_dir: Path,
                       verified_ratio_threshold: float = 0.25,
                       stationary_max_displacement: float = 6.0,
                       stationary_min_spread: float = 0.0) -> Path:
    """Write every chain's merged trajectory as a CSV under out_dir (same
    Polytrack schema as the input, so analyze_run.py, evaluate_annotations.py,
    and the Validation UI can run on it unchanged), a regenerated
    <video_name>_verification_Info.csv, and a stitch_map.csv (one row per
    original tracklet, with its resulting merged id and, for every link in
    its chain, the cost breakdown that justified it) for auditability. A
    merged track keeps its earliest member's own filename stem as its new
    id, for continuity with the original run. Returns the stitch_map.csv
    path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_key = {t.key: t for t in tracklets}
    link_by_pair = {(link.a_key, link.b_key): link for link in accepted}
    video_name = _infer_video_name(tracklets, out_dir)

    map_rows = []
    verification_rows = []
    for chain in chains:
        new_id = chain[0]
        merged = _reorder_for_polytrack_schema(merge_tracklets(chain, by_key))
        merged.to_csv(out_dir / f"{new_id}.csv", index=False)
        verification_rows.append(_verification_row(f"{new_id}.csv", merged,
                                                   verified_ratio_threshold, stationary_max_displacement,
                                                   stationary_min_spread))

        for i, old_id in enumerate(chain):
            link = link_by_pair.get((old_id, chain[i + 1])) if i + 1 < len(chain) else None
            map_rows.append({
                "old_id": old_id,
                "new_id": new_id,
                "next_old_id": chain[i + 1] if i + 1 < len(chain) else None,
                "gap": link.gap if link else None,
                "link_cost": link.total_cost if link else None,
                "spatial_cost": link.spatial_cost if link else None,
                "heading_deg": link.heading_deg if link else None,
                "appearance_cost": link.appearance_cost if link else None,
            })

    pd.DataFrame(verification_rows, columns=VERIFICATION_COLUMNS).to_csv(
        out_dir / f"{video_name}_verification_Info.csv", index=False
    )

    map_path = out_dir / "stitch_map.csv"
    pd.DataFrame(map_rows).to_csv(map_path, index=False)
    return map_path
