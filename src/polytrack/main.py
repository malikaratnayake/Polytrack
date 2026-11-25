"""
main.py
=======
Entry point for Polytrack – an insect tracking and pollination monitoring tool.

Usage
-----
    python main.py [--config PATH] [--input-dir PATH] [--output-dir PATH]
                   [--override-output] [--skip-existing] [--start-frame N]
                   [--num-workers N] [--gpu-ids 0,1,2]

Flow
----
1. Parse CLI arguments and load the YAML configuration.
2. Discover all compatible video files in the source directory (or use a
   single file path directly).
3. For each video, call ``main()`` which:
   a. Resolves the output directory.
   b. Detects the best available compute device (CUDA > MPS > CPU).
   c. Instantiates InsectTracker, Recorder, FlowerTracker, FlowerRecorder.
   d. Runs ``TracknRecord.run()`` frame-by-frame until the video ends or
      the user presses 'q'.
   e. Saves all in-progress tracks, flower data, and a trajectory plot.

With ``--num-workers`` > 1, videos are distributed across that many worker
processes (each with its own CUDA context) instead of being processed one
at a time - the GPU is mostly idle during any single video (background
subtraction only triggers a DL detector call on a fraction of frames), so
running several videos concurrently uses that idle capacity for close to
linear batch-throughput scaling. ``--gpu-ids`` optionally round-robins
workers across multiple GPUs (e.g. ``--num-workers 8 --gpu-ids 0,1,2,3``
runs 8 workers, 2 per GPU on a 4-GPU host).
"""

import os
import sys

# Must happen before torch is imported anywhere in this process (directly here,
# transitively via detection_backends' RF-DETR .pt content-sniffing during
# validate_config, or via a worker's own device auto-detection) - PyTorch reads
# this env var when it initializes the MPS backend, not per-op, so setting it
# any later (e.g. inside RFDETRBackend once a model is actually constructed) is
# too late to help RF-DETR's antialiased-resize op on Apple Silicon. See
# detection_backends._enable_mps_fallback_if_needed for the op-level detail;
# this is a no-op on CUDA/CPU and won't override a value the user already set.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import logging
import time
import yaml
import shutil
import bisect
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from itertools import product
import importlib
import cv2
import numpy as np
from polytrack.insect_tracker import InsectTracker
from polytrack.insect_recorder import Recorder
from polytrack.event_logger import EventLogger
from polytrack.flower_tracker import FlowerTracker
from polytrack.flower_recorder import FlowerRecorder
from polytrack.detection_backends import resolve_backend, UnsupportedArchitectureError
from polytrack.config.loader import validate_schema
import argparse

LOGGER = logging.getLogger()


class Config:
    """
    Class to hold system configuration parameters.
    """
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                # Recursively convert nested dictionaries into Config objects
                value = Config(value)
            setattr(self, key, value)

    def to_dict(self):
        """
        Convert the Config instance back to a dictionary.
        """
        return {
            key: value.to_dict() if isinstance(value, Config) else value
            for key, value in self.__dict__.items()
        }

class TracknRecord():

    # Frames at the start of a video excluded from the slow-frame count (GPU
    # model load and cuDNN tuning happen on them). Their time is kept in
    # run_summary stats as warmup_seconds.
    SLOW_FRAME_WARMUP = 30

    def __init__(self,
                 video_source: str,
                 RecordTracks: Recorder,
                 TrackInsects: InsectTracker,
                 TrackFlowers: FlowerTracker,
                 RecordFlowers: FlowerRecorder,
                 compressed_video: bool,
                 info_filename: str,
                 skip_frames: bool,
                 flower_detection_interval:int,
                 start_frame: int = 0,
                 video_index: int | None = None,
                 total_videos: int | None = None,
                 live_progress: bool = True,
                 config_settings_hash: str | None = None) -> None:

        self.video_source = video_source
        self.config_settings_hash = config_settings_hash
        self.RecordTracks = RecordTracks
        self.TrackInsects = TrackInsects
        self.TrackFlowers = TrackFlowers
        self.RecordFlowers = RecordFlowers
        self.compressed_video = compressed_video
        self.info_filename = info_filename
        self.flower_detection_interval = flower_detection_interval
        self.skip_frames = skip_frames
        self.video_index = video_index
        self.total_videos = total_videos
        # Only poll the GUI (cv2.waitKey) when a display window is actually shown.
        # A frame_pipe means the UI is showing frames in its own preview panel
        # instead, so no native OpenCV window exists to service or quit via 'q'.
        self.show_video_output = bool(getattr(RecordTracks, "show_video_output", False)) and not getattr(RecordTracks, "frame_pipe", None)
        # A single process overwriting its own terminal line (\r, no newline)
        # reads fine. Several parallel-worker processes doing that on the same
        # shared stdout interleave into garbage, so parallel runs (live_progress
        # =False) print a plain line per update instead, less frequently.
        self.live_progress = live_progress
        self.progress_interval = 30 if live_progress else 300
        try:
            from polytrack.video_check import check_video
            self.video_check = check_video(self.video_source)
            for issue in self.video_check["issues"]:
                LOGGER.warning(f"Video check: {Path(self.video_source).name}: {issue}")
        except Exception as exc:  # pragma: no cover - diagnostics only
            self.video_check = None
            LOGGER.debug(f"Video check skipped: {exc}")
        self.vid = cv2.VideoCapture(self.video_source)
        self.total_frames = int(self.vid.get(cv2.CAP_PROP_FRAME_COUNT)) if self.vid is not None else 0
        LOGGER.info(f"Processing video: {self.video_source}")

        # start_frame is the 1-indexed frame number to begin processing at (the
        # same numbering shown in progress output and recorded to CSVs), so seek
        # to start_frame - 1 (CAP_PROP_POS_FRAMES is 0-indexed) to make it the
        # first frame read. first_nframe lets run() re-trigger the "first frame"
        # flower detection below even when that first frame isn't frame 1.
        self.start_frame = max(0, int(start_frame or 0))
        self.first_nframe = 1
        if self.start_frame > 1:
            if self.vid is not None and self.vid.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame - 1):
                LOGGER.info(f"Starting {self.video_source} from frame {self.start_frame}.")
                self.first_nframe = self.start_frame
            else:
                LOGGER.warning(f"Could not seek {self.video_source} to frame {self.start_frame}; starting from the beginning instead.")
                self.start_frame = 0

        if self.compressed_video:
            _, _, self.full_frame_numbers = self.TrackInsects.get_compression_details(self.video_source, self.info_filename)

    def _write_run_summary(self, saved_count: int, saved_verified: int, duration_seconds: float) -> None:
        """Provenance stamp and health counters (report item 7). Never lets a
        summary failure break a finished run."""
        try:
            from polytrack.run_summary import write_run_summary
            if hasattr(self.TrackInsects, "close_detection_cache"):
                self.TrackInsects.close_detection_cache()   # idempotent; adds cache stats
            stats = dict(getattr(self.TrackInsects, "run_stats", {}))
            for key in [k for k in stats if k.startswith("seconds_") or k == "slowest_frame_seconds"]:
                stats[key] = round(float(stats[key]), 2)
            try:
                import resource, sys as _sys
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                stats["peak_rss_mb"] = round(rss / (1024 * 1024 if _sys.platform == "darwin" else 1024), 1)
            except Exception:  # pragma: no cover - not available on every platform
                pass
            if getattr(self, "video_check", None):
                stats["video_check"] = {k: self.video_check[k] for k in ("ok", "issues", "frames", "fps", "width", "height")}
            stats.update(dict(getattr(self.RecordTracks, "track_stats", {})))
            if hasattr(self.RecordTracks, "settings_snapshot"):
                stats["tracking_settings"] = self.RecordTracks.settings_snapshot()
                stats["tracking_settings"].update({
                    "wind_local": bool(getattr(self.TrackInsects, "wind_local", False)),
                    "lowconf_fill": bool(getattr(self.TrackInsects, "lowconf_fill", False)),
                    "lowconf_fill_gate_scale": getattr(self.TrackInsects, "lowconf_fill_gate_scale", None),
                    "lowconf_fill_max_frames": getattr(self.TrackInsects, "lowconf_fill_max_frames", None),
                    "wind_local_cell_blobs": getattr(self.TrackInsects, "wind_local_cell_blobs", None),
                })
            stats.update({
                "tracks_saved": saved_count,
                "tracks_saved_verified": saved_verified,
                "dl_enabled": bool(getattr(self.TrackInsects, "dl_detector", False)),
                "duration_seconds": round(duration_seconds, 2),
            })
            log = getattr(self.TrackInsects, "scene_log", None)
            if log is not None:
                from polytrack.scene_log import health_flags as camera_flags
                log.write_csv(Path(self.RecordTracks.output_directory) / "scene_index.csv")
                stats["camera_flags"] = camera_flags(log.rows)
            write_run_summary(video_source=self.video_source,
                              output_directory=self.RecordTracks.output_directory,
                              stats=stats,
                              model_paths=getattr(self.TrackInsects, "model_paths", []),
                              config_settings_hash=self.config_settings_hash)
        except Exception as exc:  # pragma: no cover - diagnostics only
            LOGGER.warning(f"Could not write run summary: {exc}")

    def _note_frame_timing(self, nframe: int, read_s: float, track_s: float, record_s: float) -> None:
        """Per-stage seconds into the run counters, and a WARNING with the
        stage breakdown for any frame slower than slow_frame_warn_seconds, so
        a stalled or crawling video is visible in its own log while it is
        still running (the run summary is only written at the end)."""
        stats = self.TrackInsects.__dict__.setdefault("run_stats", {})
        stats["seconds_read"] = stats.get("seconds_read", 0.0) + read_s
        stats["seconds_track"] = stats.get("seconds_track", 0.0) + track_s
        stats["seconds_record"] = stats.get("seconds_record", 0.0) + record_s
        total = read_s + track_s + record_s
        stats["frames_timed"] = stats.get("frames_timed", 0) + 1
        if stats["frames_timed"] <= self.SLOW_FRAME_WARMUP:
            # The first frames of a process load the model onto the GPU and
            # tune cuDNN (77 s on frame 6 of the first site A video, never
            # again). They are logged but kept out of the slow-frame count and
            # the slowest-frame figure, which are for stalls during tracking.
            stats["warmup_seconds"] = round(stats.get("warmup_seconds", 0.0) + total, 3)
            limit = float(getattr(self.TrackInsects, "slow_frame_warn_seconds", 20.0) or 0.0)
            if limit > 0 and total > limit:
                LOGGER.warning(f"Slow warm-up frame {nframe}: {total:.1f}s (read {read_s:.1f}s, "
                               f"tracker {track_s:.1f}s, recorder {record_s:.1f}s); not counted as a slow frame")
            return
        if total > stats.get("slowest_frame_seconds", 0.0):
            stats["slowest_frame_seconds"] = round(total, 3)
            stats["slowest_frame_number"] = int(nframe)
        limit = float(getattr(self.TrackInsects, "slow_frame_warn_seconds", 20.0) or 0.0)
        if limit > 0 and total > limit:
            stats["slow_frames"] = stats.get("slow_frames", 0) + 1
            LOGGER.warning(f"Slow frame {nframe}: {total:.1f}s (read {read_s:.1f}s, tracker {track_s:.1f}s, "
                           f"recorder {record_s:.1f}s)")

    def run(self) -> None:
        nframe = self.start_frame - 1 if self.start_frame > 1 else 0
        predicted_position = []
        flower_predictions = []
        start_time = time.time()
        processed_frames = 0
        bar_len = 30
        video_progress = ""
        try:
            while True:
                _tf0 = time.perf_counter()
                _, frame = self.vid.read()
                _tf1 = time.perf_counter()

                if frame is not None:
                    nframe += 1
                    if not self.skip_frames or (self.skip_frames and nframe % 2 != 0):

                        mapped_frame_num = self.TrackInsects.map_frame_number(nframe, self.compressed_video)
                        processed_frames = mapped_frame_num
                        # Refreshing the progress line + flushing every frame is surprisingly
                        # expensive terminal I/O. Throttle it to once every PROGRESS_INTERVAL frames.
                        if processed_frames % self.progress_interval == 0:
                            tracking_count, verified_count, saved_count, saved_verified = self.RecordTracks.get_tracking_stats()
                            flower_count = len(self.RecordTracks.latest_flower_positions) if hasattr(self.RecordTracks, "latest_flower_positions") else 0
                            if self.total_frames > 0:
                                progress_ratio = min(1.0, mapped_frame_num / self.total_frames)
                                filled = int(bar_len * progress_ratio)
                                bar = f"[{'#' * filled}{'-' * (bar_len - filled)}] {progress_ratio * 100:5.1f}%"
                                progress = f"{mapped_frame_num}/{self.total_frames}"
                            else:
                                bar = "[------------------------------]  ---.-%"
                                progress = f"{mapped_frame_num}"
                            line_prefix = "\r" if self.live_progress else ""
                            print(
                                f"{line_prefix}{Path(self.video_source).name} {bar} | {progress} frames processed | "
                                f"{tracking_count} active tracks ({verified_count} verified) | "
                                f"{saved_count} saved tracks ({saved_verified} verified) | "
                                f"{flower_count} flowers recorded",
                                end="" if self.live_progress else "\n",
                                flush=True,
                            )
                        unverified_track_ids = self.RecordTracks.get_unverified_track_ids()
                        self.TrackInsects.track_species = getattr(self.RecordTracks, "track_species", None)
                        _tf2 = time.perf_counter()
                        fgbg_associated_detections, dl_associated_detections, missing_insects, new_insects, new_insects_fgbg, low_conf_associated_detections, scene_activity_scale = self.TrackInsects.run_tracker(frame, nframe, predicted_position, unverified_track_ids)
                        self.RecordTracks.flow_track_ids = getattr(self.TrackInsects, "flow_ids", set())
                        self.RecordTracks.lowconf_track_ids = getattr(self.TrackInsects, "lowconf_ids", set())
                        self.RecordTracks.activity_lookup = (self.TrackInsects.activity_scale_at
                                                             if getattr(self.TrackInsects, "local_activity", False) else None)
                        _tf3 = time.perf_counter()
                        for_predictions, current_insect_positions = self.RecordTracks.record_track(frame, nframe, mapped_frame_num, fgbg_associated_detections, dl_associated_detections, missing_insects, new_insects, new_insects_fgbg, low_conf_associated_detections, scene_activity_scale, dl_ran=getattr(self.TrackInsects, "dl_ran_this_frame", False))
                        # Real frames between this and the previous processed frame:
                        # 1 normally, more on compressed video where frames are
                        # skipped (report item 13).
                        _prev_mapped = getattr(self, "_prev_mapped_frame", None)
                        _dt = float(max(1, mapped_frame_num - _prev_mapped)) if _prev_mapped is not None else 1.0
                        self._prev_mapped_frame = mapped_frame_num
                        predicted_position = self.TrackInsects.predict_next(for_predictions, dt=_dt)
                        self._note_frame_timing(nframe, _tf1 - _tf0, _tf3 - _tf2, time.perf_counter() - _tf3)


                        if self.TrackFlowers is not None and (
                            nframe == self.first_nframe
                            or (self.compressed_video and (nframe in self.full_frame_numbers))
                            or (not self.compressed_video and nframe % self.flower_detection_interval == 0)
                        ):
                            associated_flower_detections, missing_flowers, new_flower_detections = self.TrackFlowers.run_flower_tracker(frame, flower_predictions)
                            flower_detections_for_predictions, latest_flower_positions = self.RecordFlowers.record_flowers(mapped_frame_num, associated_flower_detections, missing_flowers, new_flower_detections)
                            flower_predictions = self.TrackFlowers.predict_next(flower_detections_for_predictions)
                            self.RecordTracks.update_flower_positions(latest_flower_positions, self.RecordFlowers.flower_border)


                        if (len(for_predictions) > 0) and self.RecordFlowers is not None:
                            self.RecordFlowers.update_flower_visits(current_insect_positions, mapped_frame_num, self.RecordTracks.insect_tracks)


                    # cv2.waitKey forces a >=1ms HighGUI wait on every processed frame.
                    # Only needed to service the display window / 'q' quit key; skip it
                    # entirely in headless batch runs (use Ctrl-C / KeyboardInterrupt instead).
                    if self.show_video_output and (cv2.waitKey(1) & 0xFF == ord('q')):
                        self.RecordTracks.save_inprogress_tracks(predicted_position)
                        if self.RecordFlowers is not None:
                            self.RecordFlowers.save_flower_tracks()
                        self.RecordTracks.plot_track_summary()
                        if hasattr(self.RecordTracks, "write_appearance"): self.RecordTracks.write_appearance()
                        break

                else:
                    if self.live_progress:
                        print()  # move off the \r-overwritten progress line
                    duration_seconds = max(0.0, time.time() - start_time)
                    fps = (processed_frames / duration_seconds) if duration_seconds > 0 else 0.0
                    # The reader gives no frame on a read error as well as at the
                    # end of the file. Record where it stopped; run_summary flags
                    # a stop well short of the frame count (audit A5).
                    _run_stats = self.TrackInsects.__dict__.setdefault("run_stats", {})
                    _run_stats["frames_read"] = int(nframe)
                    _run_stats["frames_expected"] = int(self.total_frames)
                    self.RecordTracks.save_inprogress_tracks(predicted_position)
                    if self.RecordFlowers is not None: self.RecordFlowers.save_flower_tracks()
                    self.RecordTracks.plot_track_summary()
                    tracking_count, verified_count, saved_count, saved_verified = self.RecordTracks.get_tracking_stats()
                    flower_count = len(self.RecordTracks.latest_flower_positions) if hasattr(self.RecordTracks, "latest_flower_positions") else 0
                    print(
                        f"Tracking finished for {Path(self.video_source).name} | "
                        f"{processed_frames} frames processed | "
                        f"{saved_count} tracks saved ({saved_verified} verified) | "
                        f"{flower_count} flowers recorded"
                    )
                    if self.video_index is not None and self.total_videos is not None:
                        print(f"Processing time: {duration_seconds:.2f}s | Processing FPS: {fps:.2f} | Completed {self.video_index}/{self.total_videos} videos.")
                    else:
                        print(f"Processing time: {duration_seconds:.2f}s | Processing FPS: {fps:.2f}")
                    LOGGER.info("Finished processing video. Exiting...")
                    if hasattr(self.RecordTracks, "write_appearance"): self.RecordTracks.write_appearance()
                    self._write_run_summary(saved_count, saved_verified, duration_seconds)

                    break
        except KeyboardInterrupt:
            if self.live_progress:
                print()  # move off the \r-overwritten progress line
            LOGGER.info("Stop requested. Saving in-progress tracks and finalizing output video...")
            self.interrupted = True
            self.RecordTracks.save_inprogress_tracks(predicted_position)
            if self.RecordFlowers is not None:
                self.RecordFlowers.save_flower_tracks()
            self.RecordTracks.plot_track_summary()
            # Partial output: no run_summary.json is written on this path, and
            # the marker keeps --skip-existing from treating the folder as done.
            from polytrack.run_summary import mark_interrupted
            mark_interrupted(self.RecordTracks.output_directory,
                             f"stopped at frame {nframe} of {self.total_frames}")
        finally:
            if hasattr(self.TrackInsects, "close_detection_cache"):
                self.TrackInsects.close_detection_cache()
            self.RecordTracks.close_video_output()
            self.vid.release()
            cv2.destroyAllWindows()

        return nframe

TERMINATED_BY_SIGTERM = False


def install_sigterm_handler() -> None:
    """Turn SIGTERM (a SLURM time limit or scancel) into the same orderly stop as
    Ctrl-C: tracks found so far are saved, the folder is marked INTERRUPTED so a
    resume redoes the video, and the batch stops. Only replaces the default
    action, and only in the main thread."""
    import signal
    import threading
    if threading.current_thread() is not threading.main_thread():
        return
    if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
        return

    def _handler(signum, frame):
        global TERMINATED_BY_SIGTERM
        TERMINATED_BY_SIGTERM = True
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, _handler)
    except (ValueError, OSError):  # pragma: no cover - not available here
        pass


def get_video_properties(video_source):
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        LOGGER.error(f"Error opening video source: {video_source}")
        return None, None

    ret, frame = cap.read()
    if not ret or frame is None:
        LOGGER.error(f"Couldn't read video stream from file \"{video_source}\"")
        cap.release()
        return None, None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Rounded, not truncated: int(29.97) == 29 drifts timestamps by ~30 s per
    # 15 min of video (report B6).
    framerate = int(round(cap.get(cv2.CAP_PROP_FPS)))
    cap.release()

    if width <= 0 or height <= 0:
        height, width = frame.shape[:2]

    if width <= 0 or height <= 0 or framerate <= 0:
        LOGGER.error(f"Invalid video properties for {video_source}: {width}x{height} @ {framerate} FPS")
        return None, None

    LOGGER.info(f"Video resolution: {width}x{height}")
    LOGGER.info(f"Video framerate: {framerate}")

    return (width, height), framerate


def map_annotations_to_videos(video_paths: list, annotation_paths: list) -> dict:
    """
    Map each video path to the annotation file that applies to it.

    Both lists are sorted by filename stem (ascending) internally. Each
    annotation applies from its matching video stem up to (but not including)
    the next annotation's stem; videos whose stem precedes the first
    annotation's stem use the first annotation.

    Returns a dict {video_path: annotation_path}. Assumes annotation_paths is
    non-empty.
    """
    sorted_videos = sorted(video_paths, key=lambda v: Path(v).stem)
    sorted_annotations = sorted(annotation_paths, key=lambda a: Path(a).stem)
    annotation_stems = [Path(a).stem for a in sorted_annotations]

    mapping = {}
    for video in sorted_videos:
        video_stem = Path(video).stem
        # Index of the rightmost annotation stem <= video_stem.
        idx = bisect.bisect_right(annotation_stems, video_stem) - 1
        idx = max(idx, 0)
        mapping[video] = sorted_annotations[idx]

    return mapping


def relative_output_dirs(video_paths: list[str], input_root: str | Path | None) -> dict[str, str]:
    """{video path: sub-folder it sits in below the input folder, as a POSIX path}.

    A folder of videos in sub-folders is written to the same sub-folders of the
    output (<output>/Polytrack/<sub-folders>/<video name>/), so videos with the
    same name in different folders no longer share one output folder and the
    input layout survives. A video directly in the input folder maps to "", so
    a flat input gives the flat output it always did. No input folder (a single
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


def _prepare_output_directory(output_directory: Path, output_filename: str,
                              override_output: bool, skip_existing: bool) -> bool:
    """Create (or reuse) a video's output folder. False means skip this video.

    --override-output deletes an existing folder. --skip-existing skips a folder
    only if it holds a finished run (run_summary.json, no INTERRUPTED marker, or a
    pre-run_summary folder with its track plot); an unfinished one is deleted and
    redone, so resubmitting a batch after a SLURM time limit finishes it (audit A1).
    With neither, the user is asked."""
    if not output_directory.exists():
        output_directory.mkdir(parents=True)
        return True
    if override_output:
        shutil.rmtree(output_directory)
        output_directory.mkdir()
        return True
    if skip_existing:
        from polytrack.run_summary import output_is_finished
        if output_is_finished(output_directory):
            LOGGER.info(f"Skipping {output_filename} (output directory exists).")
            return False
        LOGGER.warning(f"{output_filename}: the output folder holds an unfinished run "
                       "(no run_summary.json, or marked INTERRUPTED); deleting it and starting again.")
        shutil.rmtree(output_directory)
        output_directory.mkdir()
        return True
    response = input(
        f"Output directory exists for {output_filename}. Override? [y/N]: "
    ).strip().lower()
    if response in ("y", "yes"):
        shutil.rmtree(output_directory)
        output_directory.mkdir()
        return True
    LOGGER.info(f"Skipping {output_filename} (output directory exists).")
    return False


def main(
    directory_config: Config,
    insect_config: Config,
    flower_config: Config,
    output_config: Config,
    source_config: Config,
    video_index: int | None = None,
    total_videos: int | None = None,
    override_output: bool = False,
    skip_existing: bool = False,
    frame_pipe: str | None = None,
    device_override: str | None = None,
    live_progress: bool = True,
    relative_output_dir: str = "",
):

    start = time.time()

    if type(directory_config.source) is str:
        output_filename = os.path.splitext(os.path.basename(directory_config.source))[0]
    else:
        output_filename = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Determine the output directory based on user input

    configured_output = str(directory_config.output).strip() if directory_config.output is not None else ""
    if configured_output:
        # relative_output_dir: the video's sub-folder below the input folder, so a
        # nested input gives a nested output (see relative_output_dirs). Without a
        # configured output the results already go next to each video.
        output_parent_directory = Path(configured_output, "Polytrack", *Path(relative_output_dir or ".").parts)
        EventLogger.temp_log('info',f"Outputting to {output_parent_directory}")
    else:
        output_parent_directory = Path(os.path.dirname(directory_config.source), "Polytrack")
        EventLogger.temp_log('info',f"Output directory not specified or unavailable. Outputting to video source directory  {output_parent_directory}")


    # output_parent_directory = Path(config.output_directory , "EcoMotionZip")

    if not output_parent_directory.exists():
        os.makedirs(output_parent_directory, exist_ok=True)


    output_directory = Path(f"{output_parent_directory}/{output_filename}")
    # output_directory = Path(f"out/{output_filename}")
    if not _prepare_output_directory(output_directory, output_filename, override_output, skip_existing):
        return 0

    EventLogger(output_directory, getattr(output_config, "log_level", "INFO"))
    LOGGER.info(f"Outputting to {output_filename}")
    device = "cpu"
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is not None:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
            LOGGER.info(f"Available CUDA GPUs: {gpu_count} | {gpu_names}")
            device = "cuda:0"
            LOGGER.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
            LOGGER.info("Available GPU: Apple MPS")
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
        else:
            LOGGER.info("Using CPU (no GPU available)")
    else:
        LOGGER.info("Using CPU (torch not available)")

    if device_override:
        # Explicit per-worker assignment (parallel processing / --gpu-ids)
        # takes precedence over both auto-detection and the config file.
        device = device_override
        LOGGER.info(f"Using device override (worker-assigned): {device}")
    else:
        config_device_override = getattr(source_config, "device", None)
        if config_device_override and str(config_device_override).lower() != "auto":
            device = str(config_device_override)
            LOGGER.info(f"Using device override: {device}")

    # Keep a copy of the config this video ran with inside its own output
    # folder. It used to be one file in the parent folder, overwritten by every
    # video, so it described only the last video to start and its hash in
    # run_summary.json was meaningless.
    config_copy_yaml = {
        'directories': directory_config.to_dict(),
        'source': source_config.to_dict(),
        'output': output_config.to_dict(),
        'insect_tracking': insect_config.to_dict(),
        'flower_tracking': flower_config.to_dict()
    }
    with open(output_directory / "config_copy.yaml", 'w') as f:
        yaml.dump(config_copy_yaml, f)
    from polytrack.run_summary import config_settings_sha256
    settings_hash = config_settings_sha256(config_copy_yaml)

    # Update the output directory in the config file
    directory_config.output = output_directory

    video_resolution, framerate = get_video_properties(directory_config.source)
    if video_resolution is None or framerate is None:
        LOGGER.error(f"Skipping video due to unreadable/corrupt source: {directory_config.source}")
        return 0
    
    # Rescale pixel/area/frame settings to this video if reference_width /
    # reference_fps are set (report item 10; no-op otherwise).
    from polytrack.scaling import rescale_config
    scaled_insect, scaled_flower, scaling_report = rescale_config(
        insect_config.to_dict(), flower_config.to_dict(), video_resolution[0], framerate)
    if scaling_report:
        insect_config = Config(scaled_insect)
        flower_config = Config(scaled_flower)
        LOGGER.info(
            f"Rescaled {len(scaling_report['changes'])} settings "
            f"(pixels x{scaling_report['pixel_factor']:.3f}, frames x{scaling_report['frame_factor']:.3f})")
        with open(output_directory / "config_scaled.yaml", 'w') as f:
            yaml.dump({'insect_tracking': scaled_insect, 'flower_tracking': scaled_flower,
                       'scaling': scaling_report}, f)

    # Create all of our threads
    track_insects = InsectTracker(
        config = insect_config,
        source_config=source_config,
        directory_config=directory_config,
        device=device)


    record_tracks = Recorder(
        output_config=output_config,
        insect_config=insect_config,
        source_config=source_config,
        flower_config=flower_config,
        video_resolution = video_resolution,
        framerate = framerate,
        directory_config=directory_config,
        frame_pipe=frame_pipe)

    if flower_config.track:
        track_flowers = FlowerTracker(
            config = flower_config,
            device=device,
            annotation_file = getattr(directory_config, "flower_annotation_file", None))

        record_flowers = FlowerRecorder(
            config = flower_config,
            directory_config = directory_config,
            video_resolution = video_resolution,
            framerate = framerate)

    # Ultralytics (imported by the detectors above) switches OpenCV to one
    # thread; give it its threads back for background subtraction and friends.
    from polytrack.runtime import restore_opencv_threads
    restore_opencv_threads()

    track_and_record = TracknRecord(
        video_source = directory_config.source,
        RecordTracks = record_tracks,
        TrackInsects = track_insects,
        TrackFlowers = track_flowers if flower_config.track else None,
        RecordFlowers = record_flowers if flower_config.track else None,
        flower_detection_interval = flower_config.detection_interval if flower_config.track else None,
        compressed_video = source_config.compressed_video,
        info_filename = source_config.compression_info,
        skip_frames = source_config.skip_frames,
        start_frame = getattr(source_config, "start_frame", 0) or 0,
        video_index = video_index,
        total_videos = total_videos,
        live_progress = live_progress,
        config_settings_hash = settings_hash)
    
    
    # Run the TracknRecord instance
    try:
        frames_processed = track_and_record.run()
    except KeyboardInterrupt:
        # track_and_record.run() already catches KeyboardInterrupt itself to save
        # in-progress tracks and release the output video/capture before this
        # point - this is only a safety net for an interrupt landing just outside
        # that window. os._exit would skip that same cleanup if it ever fired
        # mid-run, so use a normal interpreter exit here instead.
        print()
        LOGGER.info("Keyboard interrupt received. Terminating process.")
        sys.exit(1)
    if TERMINATED_BY_SIGTERM:
        # run() saved what it had and marked the folder INTERRUPTED. Stop here:
        # without this the batch loop would start the next video while the
        # scheduler is killing the job.
        LOGGER.info("SIGTERM received (job time limit or cancel). Stopping the batch.")
        sys.exit(143)


    # Add any extra stats/metadata to output too
    end = time.time()
    duration_seconds = end - start
    # formatted_end_time = end.strftime("%Y-%m-%d %H:%M:%S")
    LOGGER.info(f"Finished processing at :  {datetime.fromtimestamp(end)}")
    LOGGER.info(f"Finished main() in {duration_seconds:.2f} seconds.")
    LOGGER.info(f"Processed {frames_processed} frames at {frames_processed / duration_seconds:.2f} FPS.")
    


def _validate_architecture(architecture: str | None, model_path: str, config_key: str, errors: list[str]) -> None:
    """
    Resolve a detector's `architecture` setting against its model path,
    appending to `errors` on an unknown architecture name or an "auto"
    guess that can't be inferred from the file extension (e.g. a `.pt`
    RF-DETR checkpoint someone renamed) - see detection_backends.py.
    """
    try:
        resolve_backend(architecture, model_path)
    except UnsupportedArchitectureError as exc:
        errors.append(f"{config_key}.architecture: {exc}")


def validate_config(directory_config: Config, insect_config: Config, flower_config: Config,
                     config_path: str, yaml_config: dict | None = None) -> None:
    """
    Fail fast with actionable, human-readable errors before any video is
    opened or any detection model is loaded.

    Without this check, a missing model path or bad directory surfaces as a
    stack trace from deep inside ultralytics/rfdetr/cv2 after the user has
    already waited for imports/device detection - and for a directory of
    videos, only after the first video's setup fails. Collects every
    problem it finds rather than stopping at the first one, so a user
    fixing a fresh config doesn't have to run it once per mistake.

    yaml_config (the raw dict as loaded from YAML, before any --input-dir/
    --output-dir/--start-frame CLI override is applied) is checked against
    polytrack.config.schema.SCHEMA for unknown keys and type/range/choice
    violations - see polytrack/config/loader.py's module docstring for why
    that's additive to, not a replacement for, the checks below. Optional
    only so existing callers/tests built against this function's older
    4-argument signature keep working; main() itself always passes it.
    """
    errors: list[str] = []

    if yaml_config is not None:
        errors.extend(validate_schema(yaml_config))

    source = getattr(directory_config, "source", None)
    if isinstance(source, str) and source and not Path(source).exists():
        errors.append(f"directories.source does not exist: {source}")

    detectors = list(getattr(insect_config, "detectors", []) or [])
    detector_props = getattr(insect_config, "detector_properties", None)

    if "dl_detection" in detectors or "secondary_verification" in detectors:
        if detector_props is None:
            errors.append(
                "insect_tracking.detector_properties is required when "
                "dl_detection or secondary_verification is enabled."
            )
        else:
            if "dl_detection" in detectors:
                dl_props = getattr(detector_props, "dl_detection", None)
                model = getattr(dl_props, "model", None) if dl_props is not None else None
                if not model or not Path(model).is_file():
                    errors.append(
                        f"insect_tracking.detector_properties.dl_detection.model not found: {model}"
                    )
                else:
                    _validate_architecture(
                        getattr(dl_props, "architecture", "auto"), model,
                        "insect_tracking.detector_properties.dl_detection", errors,
                    )
            if "secondary_verification" in detectors:
                sec_props = getattr(detector_props, "secondary_verification", None)
                model = getattr(sec_props, "model", None) if sec_props is not None else None
                if not model or not Path(model).is_file():
                    errors.append(
                        f"insect_tracking.detector_properties.secondary_verification.model not found: {model}"
                    )
                else:
                    _validate_architecture(
                        getattr(sec_props, "architecture", "auto"), model,
                        "insect_tracking.detector_properties.secondary_verification", errors,
                    )

    # image_size is one number (long side) or [width, height]; anything else
    # used to be silently ignored.
    from polytrack.detection_backends import parse_image_size
    for label, section in (("dl_detection", getattr(detector_props, "dl_detection", None)),
                           ("secondary_verification", getattr(detector_props, "secondary_verification", None))):
        if section is not None and hasattr(section, "image_size"):
            try:
                parse_image_size(section.image_size)
            except ValueError as exc:
                errors.append(f"insect_tracking.detector_properties.{label}.image_size: {exc}")
    flower_props = getattr(flower_config, "detector_properties", None)
    if flower_props is not None and hasattr(flower_props, "image_size"):
        try:
            parse_image_size(flower_props.image_size)
        except ValueError as exc:
            errors.append(f"flower_tracking.detector_properties.image_size: {exc}")

    if "fgbg_detection" in detectors:
        fgbg_props = getattr(detector_props, "fgbg_detection", None) if detector_props is not None else None
        fgbg_model = getattr(fgbg_props, "model", None) if fgbg_props is not None else None
        fgbg_kind = fgbg_model[0] if isinstance(fgbg_model, list) and fgbg_model else fgbg_model
        if fgbg_kind not in ("MOG2", "FrameDifference"):
            errors.append(
                "insect_tracking.detector_properties.fgbg_detection.model must be "
                f"'MOG2' or 'FrameDifference', got: {fgbg_model!r}"
            )

    if not detectors:
        errors.append("insect_tracking.detectors is empty; at least one detector must be enabled.")

    if getattr(flower_config, "track", False):
        position_source = getattr(flower_config, "position_source", "detection")
        if position_source == "detection":
            flower_detector_props = getattr(flower_config, "detector_properties", None)
            flower_model = getattr(flower_detector_props, "model", None) if flower_detector_props is not None else None
            if not flower_model or not Path(flower_model).is_file():
                errors.append(
                    f"flower_tracking.detector_properties.model not found: {flower_model}"
                )
            else:
                _validate_architecture(
                    getattr(flower_detector_props, "architecture", "auto"), flower_model,
                    "flower_tracking.detector_properties", errors,
                )
        elif position_source == "annotation":
            annotation_directory = getattr(flower_config, "annotation_directory", "") or ""
            if not Path(annotation_directory).is_dir():
                errors.append(
                    f"flower_tracking.annotation_directory not found: {annotation_directory}"
                )
        else:
            errors.append(
                "flower_tracking.position_source must be 'detection' or 'annotation', "
                f"got: {position_source!r}"
            )

    if errors:
        formatted = "\n".join(f"  - {e}" for e in errors)
        raise SystemExit(f"Configuration validation failed for {config_path}:\n{formatted}")


def _process_one_video(work_item: dict) -> str:
    """
    Runs one video's full main() in a spawned worker process.

    Must live at module scope (not inside `if __name__ == "__main__":`) so a
    spawned child process can import and locate it by qualified name -
    module-level globals set up under the __main__ guard in the parent
    process (DIRECTORY_CONFIG, INSECT_CONFIG, ...) do NOT exist in the
    child, so every value main() needs is passed explicitly via work_item
    instead of being read off module globals.
    """
    install_sigterm_handler()
    directory_config = Config(work_item["directory_config"])
    insect_config = Config(work_item["insect_config"])
    flower_config = Config(work_item["flower_config"])
    output_config = Config(work_item["output_config"])
    source_config = Config(work_item["source_config"])

    main(
        directory_config,
        insect_config,
        flower_config,
        output_config,
        source_config,
        video_index=work_item["video_index"],
        total_videos=work_item["total_videos"],
        override_output=work_item["override_output"],
        skip_existing=work_item["skip_existing"],
        frame_pipe=work_item["frame_pipe"],
        device_override=work_item["device_override"],
        live_progress=False,
        relative_output_dir=work_item.get("relative_output_dir", ""),
    )
    return Path(work_item["directory_config"]["source"]).name


def cli_main() -> None:
    """Entry point for the ``polytrack`` console script (see pyproject.toml).

    Parses CLI arguments, loads the YAML config, and dispatches each video to
    ``main()`` above - sequentially, or fanned out across a worker pool when
    ``--num-workers`` > 1 (see module docstring).
    """
    # Become our own process group leader. The desktop UI runs this module
    # as a QProcess and pauses/stops a run by signalling this pid - on
    # POSIX, spawned ProcessPoolExecutor workers inherit whatever pgid this
    # process has at the moment they're created, so doing this before any
    # worker spawns puts this process and every worker it launches in one
    # group, letting the UI reach all of them with os.killpg(pid, sig)
    # instead of only this top-level process.
    if hasattr(os, "setpgid"):
        try:
            os.setpgid(0, 0)
        except OSError:
            pass
    install_sigterm_handler()

    EventLogger.temp_log('info',f"Starting processing at :  {datetime.fromtimestamp(time.time())}")

    default_config_directory = Path(__file__).resolve().parents[2] / "config" / "default.yaml"

    # Parse command line arguments
    ap = argparse.ArgumentParser(prog='Polytrack',
                                 description='Polytrack is design to track unmarked freely foraging insects in outdoor environments and monitor their pollination behaviour.')
    ap.add_argument("--config", nargs='?', dest='custom_config', default=default_config_directory,
                help="Please Enter the directory of custom config.yaml file", type=str)
    ap.add_argument(
        "--input-dir",
        dest="input_dir",
        type=str,
        default=None,
        help="Override directories.source from config with an input video file or directory.",
    )
    ap.add_argument(
        "--output-dir",
        dest="output_dir",
        type=str,
        default=None,
        help="Override directories.output from config with an output parent directory.",
    )
    ap.add_argument("--override-output", action="store_true", default=False,
                help="Override existing output directories without prompting.")
    ap.add_argument("--skip-existing", action="store_true", default=False,
                help="Skip videos with existing output directories without prompting.")
    ap.add_argument(
        "--start-frame",
        dest="start_frame",
        type=int,
        default=None,
        help=(
            "Start processing from this frame number (1-indexed) instead of the "
            "beginning of the video. Overrides source.start_frame from the config "
            "and applies to every video processed in this run."
        ),
    )
    ap.add_argument(
        "--frame-pipe",
        dest="frame_pipe",
        type=str,
        default=None,
        help="Write each annotated output frame as a JPEG to this path for UI display.",
    )
    ap.add_argument(
        "--num-workers",
        dest="num_workers",
        type=int,
        default=1,
        help=(
            "Number of videos to process concurrently in separate worker processes "
            "(each with its own CUDA context). The GPU sits mostly idle during any "
            "single video, so >1 lets several videos share it for near-linear batch "
            "throughput. Requires --override-output or --skip-existing (worker "
            "processes cannot show the interactive overwrite prompt)."
        ),
    )
    ap.add_argument(
        "--gpu-ids",
        dest="gpu_ids",
        type=str,
        default=None,
        help=(
            "Comma-separated GPU indices to round-robin workers across, e.g. '0,1,2,3'. "
            "Only meaningful with --num-workers > 1 on a multi-GPU host; omit to let "
            "each worker auto-detect the device as normal."
        ),
    )

    ap.add_argument(
        "--record-detections",
        dest="record_detections",
        type=str,
        default=None,
        help=(
            "Save every frame's detector output to this directory while tracking "
            "(runs the DL detector on every frame; see detection_cache.py)."
        ),
    )
    ap.add_argument(
        "--replay-detections",
        dest="replay_detections",
        type=str,
        default=None,
        help="Track from detector output recorded earlier with --record-detections, skipping detection.",
    )

    ap.add_argument(
        "--preset",
        dest="presets",
        action="append",
        default=[],
        help=(
            "Overlay a named preset from config/presets/ (e.g. windy_site, shaky_camera, "
            "small_distant_insects) or a path to an overlay YAML on top of the config. "
            "May be given more than once; later overlays win."
        ),
    )

    args = ap.parse_args()
    if args.record_detections and args.replay_detections:
        raise SystemExit("Use either --record-detections or --replay-detections, not both.")
    # Environment variables reach spawned worker processes without threading
    # another argument through every call.
    if args.record_detections:
        os.environ["POLYTRACK_RECORD_DETECTIONS"] = args.record_detections
    if args.replay_detections:
        os.environ["POLYTRACK_REPLAY_DETECTIONS"] = args.replay_detections
    config_directory = args.custom_config
    input_dir = args.input_dir
    output_dir = args.output_dir
    override_output = args.override_output
    skip_existing = args.skip_existing
    frame_pipe = args.frame_pipe
    start_frame = args.start_frame
    if start_frame is not None and start_frame < 1:
        raise SystemExit("--start-frame must be a positive frame number.")
    num_workers = max(1, args.num_workers)
    # Lets each process size its OpenCV thread pool (polytrack.runtime); a
    # value already set by a batch script running several processes wins.
    os.environ.setdefault("POLYTRACK_WORKERS", str(num_workers))
    gpu_ids = [g.strip() for g in args.gpu_ids.split(",") if g.strip()] if args.gpu_ids else None

    if num_workers > 1:
        if not override_output and not skip_existing:
            raise SystemExit(
                "--num-workers > 1 requires --override-output or --skip-existing: "
                "a worker process cannot show the interactive "
                "'Override? [y/N]' prompt for an existing output directory."
            )
        if frame_pipe:
            EventLogger.temp_log(
                "info",
                "--frame-pipe is ignored with --num-workers > 1 (it's a single-video "
                "UI live-preview feature; multiple workers writing to it would race).",
            )
            frame_pipe = None

    EventLogger.temp_log('info',f"Using config file: {config_directory}")

    # Load system configuration from YAML file
    with open(config_directory, 'r') as f:
        yaml_config = yaml.safe_load(f)

    from polytrack.config.presets import apply_presets
    yaml_config = apply_presets(yaml_config, args.presets)
    from polytrack.config.lint import lint
    for level, path, message in lint(yaml_config):
        if level == "warn":
            EventLogger.temp_log("warning", f"Config check - {path}: {message}")

    # Create Config instances
    DIRECTORY_CONFIG = Config(yaml_config["directories"])
    INSECT_CONFIG = Config(yaml_config["insect_tracking"])
    FLOWER_CONFIG = Config(yaml_config["flower_tracking"])
    OUTPUT_CONFIG = Config(yaml_config["output"])
    SOURCE_CONFIG = Config(yaml_config["source"])

    if input_dir is not None:
        DIRECTORY_CONFIG.source = input_dir
        EventLogger.temp_log("info", f"Using input override: {input_dir}")
    if output_dir is not None:
        DIRECTORY_CONFIG.output = output_dir
        EventLogger.temp_log("info", f"Using output override: {output_dir}")
    if start_frame is not None:
        SOURCE_CONFIG.start_frame = start_frame
        EventLogger.temp_log("info", f"Using start-frame override: {start_frame}")

    validate_config(DIRECTORY_CONFIG, INSECT_CONFIG, FLOWER_CONFIG, config_directory, yaml_config)

    video_source = DIRECTORY_CONFIG.source
    
    source_path = Path(video_source)
    if source_path.is_dir():
        video_source = [str(v) for v in source_path.iterdir() if v.suffix in ['.avi', '.mp4', '.h264', '.MTS'] and not v.name.startswith('._')]
        if not video_source:
            video_source = [str(v) for v in source_path.rglob("*") if v.suffix in ['.avi', '.mp4', '.h264', '.MTS'] and not v.name.startswith('._')]
        if not video_source:
            EventLogger.temp_log('info', f"No compatible videos found in {source_path} or its subdirectories.")
            raise SystemExit(0)
        video_source.sort(key=lambda v: os.path.basename(v))
    elif type(video_source) is not list:
        video_source = [str(source_path)]


    position_source = getattr(FLOWER_CONFIG, "position_source", "detection")
    video_to_annotation = {}
    if getattr(FLOWER_CONFIG, "track", False) and position_source == "annotation":
        annotation_directory = getattr(FLOWER_CONFIG, "annotation_directory", "") or ""
        annotation_dir_path = Path(annotation_directory)
        if not annotation_dir_path.is_dir():
            raise SystemExit(f"flower_tracking.annotation_directory not found: {annotation_dir_path}")

        annotation_files = sorted(
            (str(p) for p in annotation_dir_path.iterdir() if p.suffix == ".txt"),
            key=lambda p: Path(p).stem,
        )
        if not annotation_files:
            raise SystemExit(f"No .txt annotation files found in {annotation_dir_path}")

        video_to_annotation = map_annotations_to_videos(video_source, annotation_files)
        EventLogger.temp_log(
            'info',
            f"Using {len(annotation_files)} flower annotation file(s) from {annotation_dir_path} "
            f"for {len(video_source)} video(s).",
        )

    # Videos found in sub-folders of an input folder keep those sub-folders in the output.
    relative_dirs = relative_output_dirs(video_source, source_path if source_path.is_dir() else None)
    nested = sorted({d for d in relative_dirs.values() if d})
    if nested:
        EventLogger.temp_log('info', f"Input has {len(nested)} sub-folder(s) with videos; the output keeps the same structure.")

    parameter_combos = list(product(video_source))
    parameter_keys = [
        "video_source"
    ]

    total_videos = len(parameter_combos)

    if num_workers <= 1:
        for video_index, combo in enumerate(parameter_combos, start=1):
            # Create a copy of the original CONFIG
            this_config_dict = DIRECTORY_CONFIG.to_dict()

            # Update the video_source field in the copied configuration
            this_config_dict["source"] = combo[0]  # combo is a tuple
            this_config_dict["flower_annotation_file"] = video_to_annotation.get(combo[0])

            # Create a new Config object with the updated configuration
            this_config = Config(this_config_dict)

            # Pass this_config to the main function. A crash partway through one
            # video (bad frame, model error, ...) must not take the rest of the
            # queue down with it - log it and move on to the next video, same
            # as the >1-worker path already does per-future below.
            video_name = Path(combo[0]).name
            try:
                main(
                    this_config,
                    INSECT_CONFIG,
                    FLOWER_CONFIG,
                    OUTPUT_CONFIG,
                    SOURCE_CONFIG,
                    video_index=video_index,
                    total_videos=total_videos,
                    override_output=override_output,
                    skip_existing=skip_existing,
                    frame_pipe=frame_pipe,
                    relative_output_dir=relative_dirs.get(combo[0], ""),
                )
            except KeyboardInterrupt:
                raise
            except SystemExit:
                raise
            except Exception as exc:
                LOGGER.error(f"Video failed: {video_name}: {exc}", exc_info=True)
                print(f"[{video_index}/{total_videos}] FAILED: {video_name}: {exc}")
    else:
        work_items = []
        for video_index, combo in enumerate(parameter_combos, start=1):
            this_config_dict = DIRECTORY_CONFIG.to_dict()
            this_config_dict["source"] = combo[0]
            this_config_dict["flower_annotation_file"] = video_to_annotation.get(combo[0])

            device_override = None
            if gpu_ids:
                device_override = f"cuda:{gpu_ids[(video_index - 1) % len(gpu_ids)]}"

            work_items.append({
                "directory_config": this_config_dict,
                "insect_config": yaml_config["insect_tracking"],
                "flower_config": yaml_config["flower_tracking"],
                "output_config": yaml_config["output"],
                "source_config": SOURCE_CONFIG.to_dict(),
                "video_index": video_index,
                "total_videos": total_videos,
                "override_output": override_output,
                "skip_existing": skip_existing,
                "frame_pipe": frame_pipe,
                "device_override": device_override,
                "relative_output_dir": relative_dirs.get(combo[0], ""),
            })

        EventLogger.temp_log(
            "info",
            f"Processing {total_videos} video(s) with {num_workers} parallel worker(s)"
            + (f", round-robin across GPUs {gpu_ids}" if gpu_ids else ""),
        )

        # spawn (not fork): each worker needs its own clean CUDA context.
        ctx = mp.get_context("spawn")
        completed = 0
        executor = ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx)
        try:
            futures = {executor.submit(_process_one_video, item): item for item in work_items}
            for future in as_completed(futures):
                item = futures[future]
                video_name = Path(item["directory_config"]["source"]).name
                completed += 1
                try:
                    future.result()
                    print(f"[{completed}/{total_videos}] Finished: {video_name}")
                except Exception as exc:
                    LOGGER.error(f"Video failed: {video_name}: {exc}", exc_info=True)
                    print(f"[{completed}/{total_videos}] FAILED: {video_name}: {exc}")
        except KeyboardInterrupt:
            print()
            LOGGER.info("Keyboard interrupt received. Terminating parallel workers.")
            executor.shutdown(wait=False, cancel_futures=True)
            os._exit(1)
        else:
            executor.shutdown(wait=True)


if __name__ == "__main__":
    cli_main()
