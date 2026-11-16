#!/usr/bin/env python
"""
Convert a YOLO dataset exported from the Validation screen into
motion-aware training images (three channels: frame, last difference,
difference before that).

    python tools/export_motion_dataset.py --dataset <dir> --videos <dir with the source videos> --out <new dir>

Train the detector on --out, then set dl_detection.motion_input: true. See
polytrack/motion_input.py for what the channels are and the caveats.
"""
import argparse
from pathlib import Path

from polytrack.validation.dataset import convert_to_motion_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    r = convert_to_motion_dataset(Path(args.dataset), Path(args.out), Path(args.videos))
    print(f"{r.images_written} images written, {r.skipped_no_video} skipped (video not found), {len(r.errors)} errors")
    for e in r.errors[:10]:
        print("  ", e)


if __name__ == "__main__":
    main()
