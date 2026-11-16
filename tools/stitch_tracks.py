#!/usr/bin/env python3
"""
stitch_tracks.py
================
CLI wrapper around src/polytrack/track_stitching.py: reconstructs full insect
trajectories from the tracklets a Polytrack run left fragmented after
occlusion timeouts (see track_stitching.py's module docstring for why).

Reads a Polytrack output directory's per-track CSVs (and any
*_verification_Info.csv present, for species/DL-confirmation), stitches
tracklets, and writes the result to a subdirectory alongside the raw
output - the raw output is never modified, so tools/analyze_run.py
--compare TRACKS_DIR TRACKS_DIR/<out-subdir> reports the before/after
fragmentation delta, and evaluate_annotations.py / the Validation UI can
be pointed at either directory unchanged.

Usage
-----
    python tools/stitch_tracks.py TRACKS_DIR
    python tools/stitch_tracks.py TRACKS_DIR --out stitched --dry-run
    python tools/stitch_tracks.py TRACKS_DIR --max-gap-frames 60 --jump-distance 35
    python tools/stitch_tracks.py TRACKS_DIR --config path/to/your_config.yaml

--config reads that Polytrack config's top-level `stitching:` block (see
config/config.yaml) as defaults; any --flag passed on the command line
overrides the corresponding config value.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

import yaml

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polytrack.appearance import load_appearance_fn
from polytrack.track_stitching import (  # noqa: E402
    StitchConfig,
    load_tracklets_from_dir,
    resolve_chains,
    generate_candidate_links,
    write_stitched_run,
)

# CLI flag name -> StitchConfig field name, for everything sourceable from
# either config.yaml's `stitching:` block or an explicit --flag override.
_CONFIG_FIELDS = (
    "jump_distance", "max_gap_frames", "heading_max_deg", "w_heading", "w_appearance",
    "gate_speed_multiplier", "gate_missing_growth_px", "gate_max_multiplier",
    "species_strict",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tracks_dir", type=Path, help="A Polytrack output directory (or tree of them).")
    parser.add_argument("--config", type=Path, default=None, help="Polytrack config.yaml to read a `stitching:` block from.")
    parser.add_argument("--out", default="stitched", help="Output subdirectory name under tracks_dir (default: stitched).")
    parser.add_argument("--dry-run", action="store_true", help="Print the proposed stitch_map without writing merged tracks.")
    # Left as None by default so we can tell "not passed" apart from "passed
    # with StitchConfig's own default" when layering config.yaml underneath.
    parser.add_argument("--jump-distance", type=float, default=None)
    parser.add_argument("--max-gap-frames", type=int, default=None)
    parser.add_argument("--heading-max-deg", type=float, default=None)
    parser.add_argument("--w-heading", type=float, default=None)
    parser.add_argument("--w-appearance", type=float, default=None,
                        help="weight of the colour-signature distance (needs appearance.npz from a run with insect_tracking.track_appearance)")
    parser.add_argument("--gate-speed-multiplier", type=float, default=None)
    parser.add_argument("--gate-missing-growth-px", type=float, default=None)
    parser.add_argument("--gate-max-multiplier", type=float, default=None)
    parser.add_argument("--no-species-strict", action="store_true", help="Allow linking confirmed tracklets of different species.")
    args = parser.parse_args()

    if not args.tracks_dir.exists():
        parser.error(f"{args.tracks_dir} does not exist")

    cfg_kwargs = {}
    if args.config is not None:
        with open(args.config) as f:
            yaml_config = yaml.safe_load(f) or {}
        stitching_block = yaml_config.get("stitching") or {}
        cfg_kwargs.update({k: v for k, v in stitching_block.items() if k in _CONFIG_FIELDS})

    if args.no_species_strict:
        cfg_kwargs["species_strict"] = False
    for name in _CONFIG_FIELDS:
        if name == "species_strict":
            continue
        cli_value = getattr(args, name)
        if cli_value is not None:
            cfg_kwargs[name] = cli_value

    valid_fields = {f.name for f in fields(StitchConfig)}
    cfg = StitchConfig(**{k: v for k, v in cfg_kwargs.items() if k in valid_fields})

    tracklets = load_tracklets_from_dir(args.tracks_dir)
    print(f"Loaded {len(tracklets)} tracklets from {args.tracks_dir}")
    if len(tracklets) < 2:
        print("Nothing to stitch.")
        return

    appearance_fn = load_appearance_fn(args.tracks_dir) if cfg.w_appearance else None
    if cfg.w_appearance and appearance_fn is None:
        print(f"w_appearance is set but {args.tracks_dir}/appearance.npz does not exist; "
              "run Polytrack with insect_tracking.track_appearance: true to create it.")
    links = generate_candidate_links(tracklets, cfg, appearance_fn)
    chains, accepted = resolve_chains(tracklets, links)
    n_merged = sum(1 for c in chains if len(c) > 1)
    print(f"{len(links)} candidate links -> {len(accepted)} accepted -> {n_merged} tracklets merged into "
          f"{n_merged} stitched tracks (from {sum(len(c) for c in chains if len(c) > 1)} originals)")

    if args.dry_run:
        print("\nold_id -> new_id (next_old_id, gap, link_cost)")
        for chain in chains:
            if len(chain) == 1:
                continue
            new_id = chain[0]
            for i, old_id in enumerate(chain):
                nxt = chain[i + 1] if i + 1 < len(chain) else None
                link = next((l for l in accepted if l.a_key == old_id and l.b_key == nxt), None)
                gap = link.gap if link else "-"
                cost = f"{link.total_cost:.1f}" if link else "-"
                print(f"  {old_id} -> {new_id}  (next={nxt}, gap={gap}, cost={cost})")
        print("\n--dry-run: no files written.")
        return

    out_dir = args.tracks_dir / args.out
    map_path = write_stitched_run(tracklets, chains, accepted, out_dir)
    print(f"\nWrote {len(chains)} tracks to {out_dir}")
    print(f"Wrote stitch map to {map_path}")


if __name__ == "__main__":
    main()
