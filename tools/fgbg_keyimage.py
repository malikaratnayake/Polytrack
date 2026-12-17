#!/usr/bin/env python3
"""
Condense a video into a small set of representative "key images" by
accumulating the foreground-change areas that Polytrack's FGBG detector
already computes.

The FGBG stage here is a faithful reimplementation of
src/polytrack/insect_tracker.py::FGBG_Detector (MOG2 -> dilate -> threshold ->
21x21 majority filter -> contours -> min/max area gate), including the
scene-activity EMA that scales the effective minimum blob area. Settings
are read from a Polytrack YAML config so this stays in step with whatever
the tracker itself is running.

The point is edge deployment: a Raspberry Pi cannot ship 1.1 GB of video
per 15 minutes, but it can ship a handful of PNGs that say where insects
went and what the scene looked like.

Usage:
    python tools/fgbg_keyimage.py VIDEO --config path/to/your_config.yaml --output DIR
    python tools/fgbg_keyimage.py VIDEO --stride 3 --max-frames 3000   # quick look
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polytrack import fgbg_resolution  # noqa: E402  - see SRC_DIR insertion above


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

DEFAULTS = {
    "model": "MOG2",
    "downscale_factor": 1,          # int, or "auto" - see docs/low-res-fgbg-plan.md
    "downscale_max": 3,
    "downscale_min_height": 360,
    "downscale_area_tolerance": 1.0,
    "dilate_kernel_size": 4,
    "movement_threshold": 80,
    "detect_shadows": False,
    "warmup_frames": 5,
    "min_blob_area": 15,
    "max_blob_area": 5000,
    "activity_ema_alpha": 0.05,
    "activity_gain": 40.0,
    "activity_scale_cap": 4.0,
    "wind_excess_blob_margin": 5,
    "wind_dispersion_grid": 8,
    "wind_min_cell_fraction": 0.2,
    "wind_cluster_blob_threshold": 6,
}


def load_fgbg_settings(config_path: Path | None) -> dict:
    """Pull the FGBG-relevant knobs out of a Polytrack config, falling back
    to the same defaults the tracker ships with."""
    settings = dict(DEFAULTS)
    if config_path is None:
        return settings

    with open(config_path) as fh:
        cfg = yaml.safe_load(fh) or {}

    tracking = cfg.get("insect_tracking", {}) or {}
    for key in ("min_blob_area", "max_blob_area"):
        if key in tracking:
            settings[key] = tracking[key]

    fgbg = (tracking.get("detector_properties", {}) or {}).get("fgbg_detection", {}) or {}
    model = fgbg.get("model")
    if isinstance(model, list) and model:
        settings["model"] = model[0]
    elif isinstance(model, str):
        settings["model"] = model

    for key in ("downscale_factor", "downscale_max", "downscale_min_height",
                "downscale_area_tolerance", "dilate_kernel_size", "movement_threshold",
                "detect_shadows", "warmup_frames", "activity_ema_alpha",
                "activity_gain", "activity_scale_cap", "wind_excess_blob_margin",
                "wind_dispersion_grid", "wind_min_cell_fraction",
                "wind_cluster_blob_threshold"):
        if key in fgbg:
            settings[key] = fgbg[key]

    return settings


# ----------------------------------------------------------------------------
# FGBG stage - mirrors src/polytrack/insect_tracker.py::FGBG_Detector
# ----------------------------------------------------------------------------

class FGBGStage:
    """Foreground mask + accepted blobs for one frame, matching the tracker.

    downscale_factor/dilate_kernel_size/majority-window derivation goes
    through polytrack.fgbg_resolution - the SAME module insect_tracker.py
    uses - rather than a second, independently-drifting reimplementation
    of that arithmetic. See docs/low-res-fgbg-plan.md.
    """

    def __init__(self, settings: dict, resolution: tuple[int, int] | None = None):
        self.model = settings["model"]
        self.movement_threshold = int(settings["movement_threshold"])
        self.warmup_frames = int(settings["warmup_frames"])
        self.min_blob_area = float(settings["min_blob_area"])
        self.max_blob_area = float(settings["max_blob_area"])

        self.activity_ema_alpha = float(settings["activity_ema_alpha"])
        self.activity_gain = float(settings["activity_gain"])
        self.activity_scale_cap = float(settings["activity_scale_cap"])
        self.activity_ema: float | None = None
        self.activity_scale = 1.0
        self.last_activity_ratio = 0.0

        self.wind_excess_blob_margin = int(settings["wind_excess_blob_margin"])
        self.wind_dispersion_grid = int(settings["wind_dispersion_grid"])
        self.wind_min_cell_fraction = float(settings["wind_min_cell_fraction"])
        self.wind_cluster_blob_threshold = int(settings["wind_cluster_blob_threshold"])

        self.warmup_count = 0
        self.prev_frame: np.ndarray | None = None

        if self.model == "MOG2":
            self.mog2 = cv2.createBackgroundSubtractorMOG2(
                history=100, varThreshold=100,
                detectShadows=bool(settings["detect_shadows"]),
            )
        else:
            self.mog2 = None

        dilate_kernel_size = int(settings["dilate_kernel_size"])
        raw_factor = settings["downscale_factor"]
        if isinstance(raw_factor, str) and raw_factor.strip().lower() == "auto":
            if resolution is None:
                raise ValueError("downscale_factor: auto requires the video's resolution")
            self.downscale_factor, calibration = fgbg_resolution.select_downscale(
                resolution=resolution,
                min_blob_area=self.min_blob_area,
                dilate_kernel_size=dilate_kernel_size,
                downscale_max=int(settings.get("downscale_max", 3)),
                downscale_min_height=int(settings.get("downscale_min_height", 360)),
                downscale_area_tolerance=float(settings.get("downscale_area_tolerance", 1.0)),
                movement_threshold=self.movement_threshold,
            )
            print(f"downscale_factor: auto -> {self.downscale_factor} (calibration: {calibration})",
                  file=sys.stderr)
        else:
            self.downscale_factor = int(raw_factor)

        dilate_s, ksize_s = fgbg_resolution.derive_stage_params(self.downscale_factor, dilate_kernel_size)
        self.dilation_kernel = np.ones((dilate_s, dilate_s), dtype=np.uint8)
        self.majority_ksize = ksize_s
        self.fx = self.fy = 1.0 / self.downscale_factor

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.downscale_factor != 1:
            gray = cv2.resize(gray, dsize=None, fx=self.fx, fy=self.fy, interpolation=cv2.INTER_AREA)
        return gray

    def foreground_mask(self, gray: np.ndarray) -> np.ndarray:
        if self.model != "MOG2" and self.prev_frame is None:
            self.prev_frame = gray

        if self.model == "MOG2":
            diff = self.mog2.apply(gray)
            self.warmup_count += 1
            if self.warmup_count <= self.warmup_frames:
                return np.zeros_like(gray)
        else:
            diff = cv2.absdiff(gray, self.prev_frame)

        dilated = cv2.dilate(diff, kernel=self.dilation_kernel)
        _, threshed = cv2.threshold(dilated, self.movement_threshold, 255, cv2.THRESH_BINARY)

        # Majority filter, bit-identical to medianBlur(k) on a binary mask
        # but computed ~3x faster with an integral image. k is 21 at
        # downscale_factor 1, scaled down with the dilation kernel at a
        # larger factor (fgbg_resolution.derive_stage_params) - see
        # docs/low-res-fgbg-plan.md §1.2 for why this must shrink with the
        # frame instead of staying fixed at 21 processing-resolution pixels.
        k = self.majority_ksize
        dilated_mask = cv2.dilate(threshed, kernel=self.dilation_kernel)
        window_sum = cv2.boxFilter(dilated_mask, cv2.CV_32S, (k, k),
                                   normalize=False, borderType=cv2.BORDER_REPLICATE)
        mask = cv2.compare(window_sum, (k * k // 2 + 1) * 255, cv2.CMP_GE)

        self.activity_scale = self._update_activity(mask)

        if self.model != "MOG2":
            self.prev_frame = gray

        return mask

    def _update_activity(self, mask: np.ndarray) -> float:
        ratio = float(np.count_nonzero(mask)) / float(mask.size)
        self.last_activity_ratio = ratio
        if self.activity_ema is None:
            self.activity_ema = ratio
            return 1.0
        excess = max(0.0, ratio - self.activity_ema)
        self.activity_ema = (self.activity_ema_alpha * ratio
                             + (1.0 - self.activity_ema_alpha) * self.activity_ema)
        return 1.0 + min(excess * self.activity_gain, self.activity_scale_cap - 1.0)

    def blobs(self, mask: np.ndarray) -> list[tuple]:
        """Contours passing the same area gate the tracker applies.
        Returns (cx, cy, area, w, h, contour) in full-resolution coordinates."""
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        scaled_min_area = self.min_blob_area * self.activity_scale

        accepted = []
        for c in contours:
            cog, box_dims, _ = cv2.minAreaRect(c)
            cog = [int(v * self.downscale_factor) for v in cog]
            box_dims = [int(v * self.downscale_factor) for v in box_dims]
            area = box_dims[0] * box_dims[1]
            if scaled_min_area < area < self.max_blob_area:
                accepted.append((cog[0], cog[1], area, box_dims[0], box_dims[1], c))
        return accepted

    def is_wind_frame(self, blobs: list[tuple], frame_h: int, frame_w: int) -> bool:
        """
        Same two patterns InsectTracker._detect_wind_mode uses: scene-wide
        sway (blobs spread across many grid cells) or a localized rustling
        clump (blobs packed into one cell), both gated on an excess blob
        count. There are no tracked insects here, so the excess gate is
        against the margin alone.

        A single 15-minute video of a polytunnel is ~2% wind frames, but
        those frames carry ~25x the blobs of a calm one - accumulate them
        and they bury every real visit under moving foliage.
        """
        n = len(blobs)
        if n <= self.wind_excess_blob_margin:
            return False

        pts = np.array([(b[0], b[1]) for b in blobs], dtype=float)
        g = self.wind_dispersion_grid
        xs = np.clip((pts[:, 0] / max(frame_w, 1) * g).astype(int), 0, g - 1)
        ys = np.clip((pts[:, 1] / max(frame_h, 1) * g).astype(int), 0, g - 1)

        cells = list(zip(xs.tolist(), ys.tolist()))
        dispersion = len(set(cells)) / float(g * g)
        counts = np.bincount(ys * g + xs, minlength=g * g)
        max_cell = int(counts.max())

        return (dispersion >= self.wind_min_cell_fraction
                or max_cell >= self.wind_cluster_blob_threshold)


# ----------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------

def normalise_counts(counts: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    """Counts are extremely long-tailed (a swaying leaf dwarfs a bee visit).
    Clip at a high percentile of the non-zero population and sqrt-stretch so
    single visits stay visible next to persistent motion."""
    nz = counts[counts > 0]
    if nz.size == 0:
        return np.zeros(counts.shape, dtype=np.uint8)
    hi = float(np.percentile(nz, percentile))
    if hi <= 0:
        hi = float(nz.max())
    scaled = np.clip(counts.astype(np.float32) / max(hi, 1e-6), 0.0, 1.0)
    return (np.sqrt(scaled) * 255).astype(np.uint8)


def colourise(counts: np.ndarray, colormap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
    heat = cv2.applyColorMap(normalise_counts(counts), colormap)
    heat[counts == 0] = 0
    return heat


def overlay_heat(background: np.ndarray, counts: np.ndarray,
                 colormap: int = cv2.COLORMAP_TURBO, strength: float = 0.85) -> np.ndarray:
    """Alpha-blend the heat map over the clean plate, with alpha proportional
    to activity so untouched scene stays fully visible."""
    heat = cv2.applyColorMap(normalise_counts(counts), colormap)
    alpha = (normalise_counts(counts).astype(np.float32) / 255.0 * strength)[..., None]
    out = background.astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha
    return out.astype(np.uint8)


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 42), (0, 0, 0), -1)
    cv2.putText(out, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------
# Main pass
# ----------------------------------------------------------------------------

def process(video_path: Path, settings: dict, out_dir: Path, stride: int,
            max_frames: int | None, median_samples: int, keep_top: int,
            write_stats: bool, reject_wind: bool = True,
            max_crops: int = 400) -> dict:

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir.mkdir(parents=True, exist_ok=True)

    stage = FGBGStage(settings, resolution=(width, height))

    fg_counts = np.zeros((height, width), dtype=np.uint32)     # every foreground pixel
    blob_counts = np.zeros((height, width), dtype=np.uint32)   # only area-gated blobs
    union_mask = np.zeros((height, width), dtype=np.uint8)

    colour_bg = np.zeros((height, width, 3), dtype=np.float32)  # running mean plate
    bg_initialised = False

    trail = None            # clean plate with every accepted blob painted in
    trail_pending = []      # (frame, mask) pairs applied after the plate exists

    median_stack: list[np.ndarray] = []
    median_at = set()
    if median_samples > 0 and total_frames > 0:
        median_at = {int(i) for i in np.linspace(0, max(total_frames - 1, 0),
                                                 median_samples, dtype=int)}

    top_frames: list[tuple[int, int, np.ndarray, list]] = []   # (n_blobs, idx, frame, blobs)
    stats_rows = []

    # Compact, non-pixel representations of the same activity. These are what
    # you actually ship off an edge device: an event log and a coarse
    # occupancy grid are orders of magnitude smaller than any image, and
    # unlike an image they are directly analysable.
    events: list[tuple] = []
    grid_h, grid_w = 36, 64
    occupancy = np.zeros((grid_h, grid_w), dtype=np.uint32)
    crops: list[np.ndarray] = []
    last_crop_at: dict[tuple[int, int], int] = {}

    processed = 0
    wind_frames = 0
    read_idx = -1
    t0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        read_idx += 1

        if read_idx in median_at and len(median_stack) < median_samples:
            median_stack.append(frame.copy())

        if stride > 1 and read_idx % stride != 0:
            continue
        if max_frames is not None and processed >= max_frames:
            break

        gray = stage.preprocess(frame)
        mask = stage.foreground_mask(gray)

        if stage.downscale_factor != 1:
            mask_full = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        else:
            mask_full = mask

        binary = (mask_full > 0)
        fg_counts += binary
        union_mask[binary] = 255

        blobs = stage.blobs(mask)
        windy = reject_wind and stage.is_wind_frame(blobs, height, width)
        if windy:
            wind_frames += 1

        blob_layer = np.zeros((height, width), dtype=np.uint8)
        if not windy:
            for _cx, _cy, _area, _w, _h, contour in blobs:
                pts = contour if stage.downscale_factor == 1 else (contour * stage.downscale_factor)
                cv2.drawContours(blob_layer, [pts.astype(np.int32)], -1, 255, thickness=cv2.FILLED)
        blob_binary = blob_layer > 0
        blob_counts += blob_binary

        # Clean colour plate: a running mean converges to the static scene
        # because insects are transient at any given pixel.
        if not bg_initialised:
            colour_bg = frame.astype(np.float32)
            bg_initialised = True
        else:
            cv2.accumulateWeighted(frame, colour_bg, 0.02)

        # Paint accepted blobs onto the trail composite so every visitor in
        # the whole video shows up in one frame.
        if trail is None:
            trail_pending.append((frame.copy(), blob_binary.copy()))
            if len(trail_pending) >= 30:
                trail = colour_bg.astype(np.uint8).copy()
                for pending_frame, pending_mask in trail_pending:
                    trail[pending_mask] = pending_frame[pending_mask]
                trail_pending.clear()
        else:
            trail[blob_binary] = frame[blob_binary]

        if not windy:
            for cx, cy, area, bw, bh, _c in blobs:
                events.append((read_idx, round(read_idx / fps, 2), cx, cy, int(area)))
                gy = min(int(cy / height * grid_h), grid_h - 1)
                gx = min(int(cx / width * grid_w), grid_w - 1)
                occupancy[gy, gx] += 1

                # One crop per grid cell per ~2 s: enough to show what visited
                # without saving the same hovering bee hundreds of times.
                if len(crops) < max_crops and read_idx - last_crop_at.get((gy, gx), -10**9) > int(fps * 2):
                    half = 48
                    y0, y1 = max(cy - half, 0), min(cy + half, height)
                    x0, x1 = max(cx - half, 0), min(cx + half, width)
                    crop = frame[y0:y1, x0:x1]
                    if crop.size and crop.shape[0] > 16 and crop.shape[1] > 16:
                        crops.append(cv2.resize(crop, (96, 96)))
                        last_crop_at[(gy, gx)] = read_idx

        if len(blobs) > 0 and not windy:
            entry = (len(blobs), read_idx, frame.copy(), blobs)
            if len(top_frames) < keep_top:
                top_frames.append(entry)
                top_frames.sort(key=lambda e: e[0], reverse=True)
            elif len(blobs) > top_frames[-1][0]:
                top_frames[-1] = entry
                top_frames.sort(key=lambda e: e[0], reverse=True)

        if write_stats:
            stats_rows.append({
                "frame": read_idx,
                "time_s": round(read_idx / fps, 3),
                "n_blobs": len(blobs),
                "wind_frame": int(windy),
                "blob_area_total": int(sum(b[2] for b in blobs)),
                "fg_pixel_ratio": round(stage.last_activity_ratio, 6),
                "activity_scale": round(stage.activity_scale, 4),
            })

        processed += 1
        if processed % 500 == 0:
            rate = processed / (time.perf_counter() - t0)
            print(f"  {processed} frames processed ({rate:.1f} fps) "
                  f"[frame {read_idx}/{total_frames}]", flush=True)

    cap.release()
    elapsed = time.perf_counter() - t0

    if trail is None:
        trail = colour_bg.astype(np.uint8).copy()
        for pending_frame, pending_mask in trail_pending:
            trail[pending_mask] = pending_frame[pending_mask]

    mean_plate = colour_bg.astype(np.uint8)

    # ---- write outputs -----------------------------------------------------
    written = []

    def save(name: str, img: np.ndarray):
        path = out_dir / name
        cv2.imwrite(str(path), img)
        written.append(path.name)

    if median_stack:
        median_plate = np.median(np.stack(median_stack, axis=0), axis=0).astype(np.uint8)
        save("01_background_median.png", median_plate)
        base_plate = median_plate
    else:
        base_plate = mean_plate

    save("02_background_running_mean.png", mean_plate)

    if stage.model == "MOG2":
        mog_bg = stage.mog2.getBackgroundImage()
        if mog_bg is not None:
            if mog_bg.ndim == 2:
                mog_bg = cv2.cvtColor(mog_bg, cv2.COLOR_GRAY2BGR)
            save("03_background_mog2.png", mog_bg)

    save("04_fg_change_heatmap.png", colourise(fg_counts))
    save("05_fg_change_overlay.png", overlay_heat(base_plate, fg_counts))
    save("06_fg_change_union_mask.png", union_mask)
    save("07_blob_heatmap.png", colourise(blob_counts, cv2.COLORMAP_INFERNO))
    save("08_blob_overlay.png", overlay_heat(base_plate, blob_counts, cv2.COLORMAP_INFERNO))
    save("09_visitor_trail_composite.png", trail)

    if top_frames:
        n_blobs, idx, frame, blobs = top_frames[0]
        save("10_keyframe_peak_activity.png", frame)
        annotated = frame.copy()
        for cx, cy, area, bw, bh, _c in blobs:
            half_w, half_h = max(bw // 2, 6) + 8, max(bh // 2, 6) + 8
            cv2.rectangle(annotated, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h),
                          (0, 220, 255), 2)
        annotated = label(annotated, f"frame {idx}  t={idx / fps:.1f}s  blobs={n_blobs}")
        save("11_keyframe_peak_annotated.png", annotated)

        for rank, (nb, fidx, fr, _b) in enumerate(top_frames[1:], start=2):
            save(f"12_keyframe_rank{rank}_f{fidx}.png",
                 label(fr, f"frame {fidx}  t={fidx / fps:.1f}s  blobs={nb}"))

    # A single contact sheet is usually what actually gets shipped off the Pi.
    tiles = [
        label(cv2.resize(base_plate, (width // 2, height // 2)), "clean scene"),
        label(cv2.resize(overlay_heat(base_plate, blob_counts, cv2.COLORMAP_INFERNO),
                         (width // 2, height // 2)), "insect-blob activity"),
        label(cv2.resize(trail, (width // 2, height // 2)), "visitor trail composite"),
        label(cv2.resize(overlay_heat(base_plate, fg_counts), (width // 2, height // 2)),
              "all foreground change"),
    ]
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    save("00_contact_sheet.png", sheet)

    # ---- compact non-pixel representations ---------------------------------
    # Sizes matter more than looks here: these are the payloads a Pi can
    # afford to keep or transmit for every 15-minute video.
    np.save(out_dir / "occupancy_grid.npy", occupancy)
    written.append("occupancy_grid.npy")

    occ_vis = cv2.resize(colourise(occupancy.astype(np.uint32), cv2.COLORMAP_INFERNO),
                         (width, height), interpolation=cv2.INTER_NEAREST)
    save("13_occupancy_grid.png", overlay_heat(base_plate, cv2.resize(
        occupancy.astype(np.uint32), (width, height), interpolation=cv2.INTER_NEAREST),
        cv2.COLORMAP_INFERNO))
    del occ_vis

    with open(out_dir / "blob_events.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "x", "y", "area_px"])
        w.writerows(events)
    written.append("blob_events.csv")

    if crops:
        cols = int(np.ceil(np.sqrt(len(crops))))
        rows_n = int(np.ceil(len(crops) / cols))
        sheet_img = np.zeros((rows_n * 96, cols * 96, 3), dtype=np.uint8)
        for i, c in enumerate(crops):
            r, cc = divmod(i, cols)
            sheet_img[r * 96:(r + 1) * 96, cc * 96:(cc + 1) * 96] = c
        save("14_visitor_crops.png", sheet_img)
        cv2.imwrite(str(out_dir / "14_visitor_crops.jpg"), sheet_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        written.append("14_visitor_crops.jpg")

    if write_stats and stats_rows:
        stats_path = out_dir / "frame_stats.csv"
        with open(stats_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(stats_rows[0].keys()))
            writer.writeheader()
            writer.writerows(stats_rows)
        written.append(stats_path.name)

    active_frames = sum(1 for r in stats_rows if r["n_blobs"] > 0) if stats_rows else None
    summary = {
        "video": str(video_path),
        "resolution": [width, height],
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "frames_processed": processed,
        "wind_frames_rejected": wind_frames,
        "wind_rejection": reject_wind,
        "stride": stride,
        "elapsed_s": round(elapsed, 2),
        "throughput_fps": round(processed / elapsed, 2) if elapsed > 0 else None,
        "settings": settings,
        "fg_pixels_ever_active": int(np.count_nonzero(fg_counts)),
        "fg_frame_coverage_pct": round(100.0 * np.count_nonzero(fg_counts) / fg_counts.size, 2),
        "blob_pixels_ever_active": int(np.count_nonzero(blob_counts)),
        "blob_frame_coverage_pct": round(100.0 * np.count_nonzero(blob_counts) / blob_counts.size, 3),
        "frames_with_blobs": active_frames,
        "blob_events": len(events),
        "visitor_crops": len(crops),
        "occupancy_grid_shape": [grid_h, grid_w],
        "peak_blob_frames": [{"frame": e[1], "time_s": round(e[1] / fps, 2), "n_blobs": e[0]}
                             for e in top_frames],
        "outputs": sorted(written),
    }
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--config", type=Path, default=None,
                   help="Polytrack YAML config to read FGBG settings from.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=1,
                   help="Process every Nth frame (decode is still sequential).")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--median-samples", type=int, default=21,
                   help="Frames sampled across the video for the median clean plate (0 disables).")
    p.add_argument("--keep-top", type=int, default=5,
                   help="How many peak-activity keyframes to retain.")
    p.add_argument("--no-stats", action="store_true")
    p.add_argument("--no-wind-rejection", action="store_true",
                   help="Accumulate every frame, including wind gusts (much noisier key images).")
    args = p.parse_args(argv)

    if not args.video.exists():
        raise SystemExit(f"Video not found: {args.video}")

    settings = load_fgbg_settings(args.config)
    print(f"FGBG settings: {settings}", flush=True)

    summary = process(args.video, settings, args.output, args.stride,
                      args.max_frames, args.median_samples, args.keep_top,
                      not args.no_stats, not args.no_wind_rejection)

    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
