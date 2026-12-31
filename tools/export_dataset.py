#!/usr/bin/env python
"""Export a YOLO training dataset from your Validation labels.

    python tools/export_dataset.py --tracks <run dir> --videos <video dir> --out dataset \
        [--sample-rate 5] [--keep-species] [--hard-negatives 500] [--motion-out DIR]

Tracks labelled insect become boxes (one class per species with
``--keep-species``). ``--hard-negatives N`` adds up to N background images,
with empty label files, from tracks labelled not_insect (only frames that
contain no labelled insect). A manifest.json records what went in.
``--motion-out DIR`` also writes the motion-aware version (see
tools/export_motion_dataset.py). Keep a test set that is never used for
training. Same as the Validation screen's "Create dataset" dialog.
"""
import argparse
from pathlib import Path

from polytrack.validation.dataset import (convert_to_motion_dataset, generate_hard_negatives,
                                          generate_yolo_dataset, write_manifest)
from polytrack.validation.discovery import default_labels_path, discover_verification_rows, join_labels, labels_for_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels")
    ap.add_argument("--sample-rate", type=int, default=5)
    ap.add_argument("--keep-species", action="store_true")
    ap.add_argument("--hard-negatives", type=int, default=0)
    ap.add_argument("--motion-out")
    args = ap.parse_args()

    tracks_dir = Path(args.tracks)
    rows = discover_verification_rows(tracks_dir)
    joined = join_labels(rows, labels_for_rows(
        rows, Path(args.labels) if args.labels else default_labels_path(tracks_dir)))
    insects = [r for r in joined if r["human_positive"]]
    others = [r for r in joined if not r["human_positive"]]
    out = Path(args.out)

    r = generate_yolo_dataset(insects, out, args.sample_rate, Path(args.videos), keep_species=args.keep_species)
    print(f"{r.images_written} insect images from {r.tracks_used} tracks")
    write_manifest(out, insect_tracks=len(insects), not_insect_tracks=len(others),
                   sample_rate=args.sample_rate, keep_species=args.keep_species)
    if args.hard_negatives:
        n = generate_hard_negatives(others, insects, out, args.sample_rate, Path(args.videos), args.hard_negatives)
        print(f"{n.images_written} hard-negative images from {n.tracks_used} tracks")
    if args.motion_out:
        m = convert_to_motion_dataset(out, Path(args.motion_out), Path(args.videos))
        print(f"{m.images_written} motion-aware images in {args.motion_out}")


if __name__ == "__main__":
    main()
