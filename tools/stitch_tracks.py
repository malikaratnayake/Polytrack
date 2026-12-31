#!/usr/bin/env python3
"""Reconnect tracks that an occlusion split into several ids.

Reads a Polytrack output folder's track CSVs (and ``*_verification_Info.csv``
for species and DL confirmation), links tracklets whose motion and species
are consistent across the gap, and writes the stitched tracks to a
sub-folder. The raw output is never modified, so
``tools/analyze_run.py --compare TRACKS_DIR TRACKS_DIR/stitched`` shows the
effect, and the Validation screen can load either folder.

Usage
-----
    python tools/stitch_tracks.py TRACKS_DIR
    python tools/stitch_tracks.py TRACKS_DIR --out stitched --dry-run
    python tools/stitch_tracks.py TRACKS_DIR --max-gap-frames 60 --jump-distance 35
    python tools/stitch_tracks.py TRACKS_DIR --config path/to/your_config.yaml

``--config`` takes defaults from the config's ``stitching:`` block; flags
given on the command line override them. A folder with several videos is
stitched one video at a time, each into its own sub-folder.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polytrack.config.project import load_config  # noqa: E402
from polytrack.track_stitching import StitchConfig, stitch_results, stitch_settings  # noqa: E402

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

    base, rules = stitch_settings(load_config(args.config) if args.config else {})
    cfg_kwargs = asdict(base)

    if args.no_species_strict:
        cfg_kwargs["species_strict"] = False
    for name in _CONFIG_FIELDS:
        if name == "species_strict":
            continue
        cli_value = getattr(args, name)
        if cli_value is not None:
            cfg_kwargs[name] = cli_value

    cfg = StitchConfig(**cfg_kwargs)

    try:
        results = stitch_results(args.tracks_dir, cfg, rules, out=str(args.out), dry_run=args.dry_run)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if not results:
        print(f"No tracks found in {args.tracks_dir}")
    for r in results:
        merged = [c for c in r.chains if len(c) > 1]
        print(f"{r.folder}: {r.tracklets} tracks, {r.candidates} candidate links, {len(r.accepted)} accepted: "
              f"{sum(map(len, merged))} tracks joined into {len(merged)}")
        if cfg.w_appearance and not (r.folder / "appearance.npz").exists():
            print("  w_appearance is set but there is no appearance.npz; run Polytrack with "
                  "insect_tracking.track_appearance: true to create it.")
        if args.dry_run and merged:
            print("  old_id -> new_id (next_old_id, gap, link_cost)")
            for chain in merged:
                for i, old_id in enumerate(chain):
                    nxt = chain[i + 1] if i + 1 < len(chain) else None
                    link = next((k for k in r.accepted if k.a_key == old_id and k.b_key == nxt), None)
                    print(f"  {old_id} -> {chain[0]}  (next={nxt}, gap={link.gap if link else '-'}, "
                          f"cost={f'{link.total_cost:.1f}' if link else '-'})")
        if r.map_path:
            print(f"  wrote {r.tracks} tracks to {r.map_path.parent}")
    if args.dry_run:
        print("--dry-run: no files written.")


if __name__ == "__main__":
    main()
