"""The engine: runs a batch of videos from command-line options (see cli.py).

Usage
-----
    polytrack --config PATH [--input-dir PATH] [--output-dir PATH]
              [--override-output] [--skip-existing] [--start-frame N]
              [--num-workers N] [--gpu-ids 0,1,2]

Exit code: 0 every video was processed or skipped, 1 at least one failed,
2 nothing was run (a mistake in the settings, or no videos), 130 stopped by the
user, 143 stopped by SIGTERM (a cluster time limit).

    python -m polytrack.main ...   # equivalent, without installing

Run ``polytrack --help`` for every option.

Flow
----
1. Parse arguments, load and validate the YAML config.
2. Find the videos in the source directory (or use a single video file).
   Videos in sub-folders keep the same sub-folders under the output root.
3. For each video:
   a. resolve its output directory;
   b. pick the compute device (CUDA, then MPS, then CPU, unless set);
   c. build InsectTracker, Recorder, FlowerTracker and FlowerRecorder;
   d. track frame by frame until the video ends (or 'q' in the preview);
   e. save open tracks, flower data, the trajectory plot and
      ``run_summary.json``.

With ``--num-workers`` above 1, videos are spread over that many worker
processes, each with its own CUDA context. The GPU is idle for much of a
single video (FGBG only calls the DL detector on some frames), so several
videos in parallel scale batch throughput almost linearly. ``--gpu-ids``
spreads workers round-robin over several GPUs.

``--skip-existing`` skips videos whose output is complete and redoes any
that were interrupted, so a stopped batch can be resumed. Earlier results are
only deleted once their replacement is complete (see results_folder.py).
"""

import os
import sys
import json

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
import bisect
import tempfile
from datetime import datetime
from pathlib import Path
import importlib
import importlib.util
import cv2
import numpy as np
from polytrack.insect_tracker import InsectTracker
from polytrack.insect_recorder import Recorder
from polytrack.event_logger import EventLogger
from polytrack.flower_tracker import FlowerTracker
from polytrack.flower_recorder import FlowerRecorder
from polytrack.detection_backends import resolve_backend, UnsupportedArchitectureError
from polytrack.config.loader import validate_schema
from polytrack import results_folder, run_control
from polytrack.results_folder import FolderLock, ResultsFolderError
from polytrack.run_control import (
    DONE, FAILED, INCOMPLETE, NOT_STARTED, SKIPPED, STOPPED, RunControl, VideoOutcome, emit, notice,
)
from polytrack.videos import find_videos, output_names, relative_output_dirs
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
                 max_frames: int = 0,
                 video_index: int | None = None,
                 total_videos: int | None = None,
                 live_progress: bool = True,
                 config_settings_hash: str | None = None,
                 lock: FolderLock | None = None) -> None:

        self.lock = lock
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
        self.progress_interval = 30 if live_progress or run_control.events_enabled() else 300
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

        # With max_frames the video is treated as if it ended after that many frames.
        self.last_nframe = self.first_nframe + max_frames - 1 if max_frames else 0
        if self.last_nframe and self.total_frames > 0:
            self.total_frames = min(self.total_frames, self.last_nframe)

        if self.compressed_video:
            _, _, self.full_frame_numbers = self.TrackInsects.get_compression_details(self.video_source, self.info_filename)

    def _write_run_summary(self, saved_count: int, saved_verified: int, duration_seconds: float) -> None:
        """Provenance stamp and health counters. Never lets a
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
            path = write_run_summary(video_source=self.video_source,
                              output_directory=self.RecordTracks.output_directory,
                              stats=stats,
                              model_paths=getattr(self.TrackInsects, "model_paths", []),
                              config_settings_hash=self.config_settings_hash)
            self.warnings = json.loads(path.read_text(encoding="utf-8"))["flags"]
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

    # How the last run() ended, for VideoOutcome.
    interrupted = False          # the batch was told to stop
    quit_by_key = False          # 'q' in the preview window: end this video only
    warnings: list = []
    saved_count = saved_verified = 0
    duration_seconds = fps = 0.0

    def run(self) -> int:
        """Track the video to its end, or until told to stop. Returns the number
        of the last frame read."""
        with run_control.signals_set_a_flag():
            return self._run()

    def _run(self) -> int:
        control = RunControl()
        lock = getattr(self, "lock", None)
        keep_alive = lock.beat if lock is not None else (lambda: None)
        nframe = self.start_frame - 1 if self.start_frame > 1 else 0
        last_nframe = getattr(self, "last_nframe", 0)
        predicted_position = []
        flower_predictions = []
        start_time = time.time()
        processed_frames = 0
        bar_len = 30
        video_progress = ""
        try:
            while True:
                control.wait_while_paused(on_wait=keep_alive)
                if control.stop_requested():
                    raise KeyboardInterrupt
                keep_alive()
                _tf0 = time.perf_counter()
                _, frame = (None, None) if nframe >= last_nframe > 0 else self.vid.read()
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
                            if run_control.events_enabled():
                                emit("progress", index=self.video_index, frame=mapped_frame_num,
                                     total=self.total_frames, tracks=saved_count, verified=saved_verified,
                                     flowers=flower_count)
                            else:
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
                        # skipped.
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
                        self.quit_by_key = True
                        self._note_partial(nframe)
                        break

                else:
                    if self.live_progress:
                        print()  # move off the \r-overwritten progress line
                    duration_seconds = max(0.0, time.time() - start_time - control.paused_seconds)
                    fps = (processed_frames / duration_seconds) if duration_seconds > 0 else 0.0
                    # The reader gives no frame on a read error as well as at the
                    # end of the file. Record where it stopped; run_summary flags
                    # a stop well short of the frame count.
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
                    self.saved_count, self.saved_verified = saved_count, saved_verified
                    self.duration_seconds, self.fps = duration_seconds, fps
                    if self.video_index is not None and self.total_videos is not None:
                        print(f"Processing time: {duration_seconds:.2f}s | Processing FPS: {fps:.2f} | Video {self.video_index} of {self.total_videos}.")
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
            self._note_partial(nframe)
        finally:
            if hasattr(self.TrackInsects, "close_detection_cache"):
                self.TrackInsects.close_detection_cache()
            self.RecordTracks.close_video_output()
            self.vid.release()
            if self.show_video_output:
                # Only when a window was opened: headless OpenCV builds raise here.
                cv2.destroyAllWindows()

        return nframe

    def _note_partial(self, nframe: int) -> None:
        """The output is partial: no run_summary.json is written, and the marker
        keeps --skip-existing from treating the folder as finished."""
        _, _, self.saved_count, self.saved_verified = self.RecordTracks.get_tracking_stats()
        from polytrack.run_summary import mark_interrupted
        mark_interrupted(self.RecordTracks.output_directory,
                         f"stopped at frame {nframe} of {self.total_frames}")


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
    # 15 min of video.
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


def _should_process(output_directory: Path, output_filename: str,
                    override_output: bool, skip_existing: bool) -> bool:
    """Whether to process this video, given what its output folder holds.

    --override-output always does. --skip-existing skips only a finished run
    (run_summary.json and no INTERRUPTED marker, or a pre-run_summary folder with
    its track plot), so resubmitting a batch after a SLURM time limit finishes
    it. With neither, the user is asked."""
    if not output_directory.exists() or override_output:
        return True
    if skip_existing:
        from polytrack.run_summary import output_is_finished
        return not output_is_finished(output_directory)
    try:
        response = input(f"There are already results for {output_filename}. Replace them? [y/N]: ")
    except EOFError:
        raise ResultsFolderError(
            f"there are already results in {output_directory}. Add --skip-existing to keep finished "
            "results, or --override-output to replace them") from None
    return response.strip().lower() in ("y", "yes")


def _prepare_output_directory(output_directory: Path, output_filename: str,
                              override_output: bool, skip_existing: bool) -> bool:
    """Decide, and leave an empty folder ready if the video is to be processed.
    What the folder held is kept until the new results are complete."""
    if not _should_process(output_directory, output_filename, override_output, skip_existing):
        return False
    results_folder.start_afresh(output_directory)
    return True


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
    output_name: str | None = None,
) -> VideoOutcome:
    """Process one video and say how it ended. Raises only for unexpected errors
    and for an interrupt outside the tracking loop (see process_video)."""
    start = time.time()

    if output_name:
        output_filename = output_name
    elif type(directory_config.source) is str:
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


    output_directory = output_parent_directory / output_filename

    # The config this video runs with is kept in its own output folder, so its
    # hash in run_summary.json describes exactly this video's run.
    config_copy_yaml = {
        'directories': directory_config.to_dict(),
        'source': source_config.to_dict(),
        'output': output_config.to_dict(),
        'insect_tracking': insect_config.to_dict(),
        'flower_tracking': flower_config.to_dict()
    }
    from polytrack.run_summary import config_settings_sha256, output_is_finished, read_summary, stopped_early
    settings_hash = config_settings_sha256(config_copy_yaml)

    # Not even --override-output replaces the results of another recording.
    other = results_folder.results_of_another_video(output_directory, directory_config.source)
    if other:
        raise ResultsFolderError(
            f"{other} holds the results of a different video (or an earlier version of this one) "
            "with the same name. Choose another output folder, or delete that folder if you no longer need it")
    earlier = results_folder.previous_results_dir(output_directory)

    def skipped() -> VideoOutcome:
        summary = read_summary(output_directory)
        outcome = VideoOutcome(SKIPPED, detail="already finished", output=str(output_directory))
        early = stopped_early(summary.get("stats") or {})
        if early:
            outcome.warnings.append(f"these results cover only the first {early[0]} of {early[1]} frames. "
                                    "Use --override-output to try the video again")
        if earlier.exists():
            outcome.warnings.append(f"earlier results are kept in {earlier}")
        recorded = summary.get("config_settings_sha256")
        if recorded and recorded != settings_hash:
            outcome.warnings.append("these results were made with different settings. "
                                    "Use --override-output to track the video again")
        return outcome

    if not _should_process(output_directory, output_filename, override_output, skip_existing):
        return skipped()

    # Look at the video before touching any earlier results.
    video_resolution, framerate = get_video_properties(directory_config.source)
    if video_resolution is None or framerate is None:
        return VideoOutcome(FAILED, detail="the video cannot be read: it is damaged, empty, "
                                           "or in a format this computer cannot open")
    start_frame = getattr(source_config, "start_frame", 0) or 0
    frame_count = _frame_count(directory_config.source)
    if frame_count > 0 and start_frame > frame_count:
        return VideoOutcome(FAILED, detail=f"start frame {start_frame} is past the end of the video "
                                           f"({frame_count} frames)")

    lock = FolderLock(output_directory)
    lock.acquire()
    try:
        if skip_existing and not override_output and output_is_finished(output_directory):
            return skipped()             # another run finished it since we looked
        results_folder.start_afresh(output_directory, directory_config.source)
        outcome = _track_video(
            directory_config, insect_config, flower_config, output_config, source_config,
            output_directory=output_directory, config_copy_yaml=config_copy_yaml,
            settings_hash=settings_hash, video_resolution=video_resolution, framerate=framerate,
            start_frame=start_frame, start=start, lock=lock, video_index=video_index,
            total_videos=total_videos, frame_pipe=frame_pipe, device_override=device_override,
            live_progress=live_progress, stopped_early=stopped_early)
    except ResultsFolderError:
        raise
    except Exception as exc:
        LOGGER.error(f"Video failed: {output_filename}: {exc}", exc_info=True)
        outcome = VideoOutcome(FAILED, detail=f"{type(exc).__name__}: {exc}", output=str(output_directory))
    finally:
        lock.release()
    if outcome.status != DONE and earlier.exists():
        outcome.warnings.append(f"earlier results are kept in {earlier}")
    return outcome


def _frame_count(video_source: str) -> int:
    cap = cv2.VideoCapture(video_source)
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def _track_video(directory_config, insect_config, flower_config, output_config, source_config, *,
                 output_directory: Path, config_copy_yaml: dict, settings_hash: str, video_resolution,
                 framerate, start_frame: int, start: float, lock: FolderLock, video_index, total_videos,
                 frame_pipe, device_override, live_progress: bool, stopped_early) -> VideoOutcome:
    """The part of main() that writes into the (new, empty) output folder."""
    output_filename = output_directory.name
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

    with open(output_directory / "config_copy.yaml", 'w', encoding="utf-8") as f:
        yaml.dump(config_copy_yaml, f)

    # Update the output directory in the config file
    directory_config.output = output_directory

    # Rescale pixel/area/frame settings to this video if reference_width /
    # reference_fps are set (no-op otherwise).
    from polytrack.scaling import rescale_config
    scaled_insect, scaled_flower, scaling_report = rescale_config(
        insect_config.to_dict(), flower_config.to_dict(), video_resolution[0], framerate)
    if scaling_report:
        insect_config = Config(scaled_insect)
        flower_config = Config(scaled_flower)
        LOGGER.info(
            f"Rescaled {len(scaling_report['changes'])} settings "
            f"(pixels x{scaling_report['pixel_factor']:.3f}, frames x{scaling_report['frame_factor']:.3f})")
        with open(output_directory / "config_scaled.yaml", 'w', encoding="utf-8") as f:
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
        start_frame = start_frame,
        max_frames = getattr(source_config, "max_frames", 0) or 0,
        video_index = video_index,
        total_videos = total_videos,
        live_progress = live_progress,
        config_settings_hash = settings_hash,
        lock = lock)

    frames_processed = track_and_record.run()

    end = time.time()
    duration_seconds = max(end - start, 1e-6)
    LOGGER.info(f"Finished processing at :  {datetime.fromtimestamp(end)}")
    LOGGER.info(f"Finished main() in {duration_seconds:.2f} seconds.")
    LOGGER.info(f"Processed {frames_processed} frames at {frames_processed / duration_seconds:.2f} FPS.")

    outcome = VideoOutcome(
        DONE, warnings=list(track_and_record.warnings), tracks=track_and_record.saved_count,
        verified=track_and_record.saved_verified, seconds=round(track_and_record.duration_seconds, 2),
        fps=round(track_and_record.fps, 2), output=str(output_directory))
    if track_and_record.interrupted or track_and_record.quit_by_key:
        outcome.status = STOPPED
        outcome.detail = f"stopped at frame {frames_processed} of {track_and_record.total_frames}"
        outcome.ends_batch = track_and_record.interrupted
        return outcome

    from polytrack.run_summary import mark_interrupted, output_is_finished
    if frames_processed < max(1, start_frame):
        mark_interrupted(output_directory, "no frames could be read")
        outcome.status, outcome.detail = FAILED, "no frames could be read from the video"
    elif not output_is_finished(output_directory):
        outcome.status, outcome.detail = FAILED, "the results could not be saved completely (is the disk full?)"
    else:
        early = stopped_early({
            "video_check": track_and_record.video_check, "frames_read": frames_processed,
            "frames_expected": track_and_record.total_frames})
        if early:
            outcome.status = INCOMPLETE
            outcome.detail = (f"only the first {early[0]} of {early[1]} frames could be read; "
                              "the rest of the video was not tracked")
            outcome.warnings = [w for w in outcome.warnings if "reading stopped at frame" not in w]
        else:
            results_folder.discard_previous(output_directory)
    return outcome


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
    # is rejected here.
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


def process_video(work_item: dict, live_progress: bool = False) -> VideoOutcome:
    """Run main() for one video and turn whatever happens into a VideoOutcome,
    so that one bad video never takes the rest of the batch down with it.

    Lives at module scope, and is given everything it needs, because worker
    processes import this module afresh."""
    source = work_item["directory_config"]["source"]
    try:
        return main(
            Config(work_item["directory_config"]),
            Config(work_item["insect_config"]),
            Config(work_item["flower_config"]),
            Config(work_item["output_config"]),
            Config(work_item["source_config"]),
            video_index=work_item["video_index"],
            total_videos=work_item["total_videos"],
            override_output=work_item["override_output"],
            skip_existing=work_item["skip_existing"],
            frame_pipe=work_item["frame_pipe"],
            device_override=work_item["device_override"],
            live_progress=live_progress,
            relative_output_dir=work_item["relative_output_dir"],
            output_name=work_item["output_name"],
        )
    except KeyboardInterrupt:
        return VideoOutcome(STOPPED, detail="stopped before tracking began or while saving", ends_batch=True)
    except ResultsFolderError as exc:
        return VideoOutcome(FAILED, detail=str(exc))
    except (Exception, SystemExit) as exc:
        LOGGER.error(f"Video failed: {Path(source).name}: {exc}", exc_info=True)
        return VideoOutcome(FAILED, detail=f"{type(exc).__name__}: {exc}")


def cli_main(argv: list[str] | None = None) -> None:
    """Run a batch from command-line arguments. ``polytrack run`` and the older
    ``polytrack --config`` both end up here (see cli.py)."""
    run_control.print_any_name()
    try:
        code = _run_batch(argv)
    except SystemExit as exc:
        if not isinstance(exc.code, str):
            raise
        # A message for the user: nothing was run.
        if run_control.events_enabled():
            emit("notice", level="error", text=exc.code)
        print(exc.code, file=sys.stderr)
        code = run_control.EXIT_SETUP
    except KeyboardInterrupt:
        code = run_control.EXIT_TERMINATED if run_control.terminated else run_control.EXIT_INTERRUPTED
    if code:
        sys.exit(code)


def _run_batch(argv: list[str] | None = None) -> int:
    """Parse the command line, process every video and return the exit code."""
    run_control.install_signal_handlers()

    EventLogger.temp_log('info',f"Starting processing at :  {datetime.fromtimestamp(time.time())}")

    from polytrack.config.project import load_config
    from polytrack.resources import default_config

    # Parse command line arguments
    ap = argparse.ArgumentParser(prog='Polytrack',
                                 description='Track unmarked, freely foraging insects in outdoor video and record their flower visits.')
    ap.add_argument("--config", dest='custom_config', default=str(default_config()),
                help="Path to the YAML run config (default: config/default.yaml)", type=str)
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
    ap.add_argument("--max-frames", dest="max_frames", type=int, default=None,
                    help="Track only this many frames of each video, counted from the start frame. For trying settings "
                         "out, with a separate --output-dir. The video is reported as incomplete.")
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

    ap.add_argument("--events", action="store_true", default=False,
                    help="Print progress as one JSON event per line, for programs that start Polytrack "
                         "(see run_control.py).")
    ap.add_argument("--control-file", dest="control_file", type=str, default=None,
                    help="Watch this file while running: 'pause' in it pauses the run, 'stop' ends it after "
                         "saving the tracks found so far.")

    args = ap.parse_args(argv)
    if args.events:
        os.environ[run_control.ENV_EVENTS] = "1"
    if args.control_file:
        os.environ[run_control.ENV_CONTROL] = os.path.abspath(args.control_file)
        # Our own process group, so the program that started us can end us and
        # every worker together. Not otherwise: a process outside the
        # terminal's foreground group cannot be stopped with Ctrl-C.
        if hasattr(os, "setpgid"):
            try:
                os.setpgid(0, 0)
            except OSError:
                pass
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
    if args.max_frames is not None and args.max_frames < 1:
        raise SystemExit("--max-frames must be a positive number of frames.")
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

    yaml_config = load_config(config_directory, args.presets)
    from polytrack.config.lint import lint
    for level, path, message in lint(yaml_config):
        if level == "warn":
            EventLogger.temp_log("warning", f"Config check - {path}: {message}")
            notice(f"{path}: {message}", "warning")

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

    if args.max_frames is not None:
        SOURCE_CONFIG.max_frames = args.max_frames

    validate_config(DIRECTORY_CONFIG, INSECT_CONFIG, FLOWER_CONFIG, config_directory, yaml_config)

    if not isinstance(DIRECTORY_CONFIG.source, str) or not DIRECTORY_CONFIG.source.strip():
        raise SystemExit("No video or folder to process: set directories.source in the config, or use --input-dir.")
    source_path = Path(DIRECTORY_CONFIG.source)
    search = find_videos(source_path)
    video_source = search.videos
    if not video_source:
        raise SystemExit(f"No videos found in {source_path} or its sub-folders.")
    if search.ignored_in_subfolders:
        notice(f"Only the {len(video_source)} video(s) directly in {source_path} are processed; "
               f"{search.ignored_in_subfolders} more in its sub-folders are not. "
               "Run those folders separately, or move the videos into sub-folders of their own.", "warning")
    check_output_folder(DIRECTORY_CONFIG.output)

    video_to_annotation = flower_annotations(FLOWER_CONFIG, video_source)

    # Videos found in sub-folders of an input folder keep those sub-folders in the output.
    relative_dirs = relative_output_dirs(video_source, source_path if source_path.is_dir() else None)
    nested = sorted({d for d in relative_dirs.values() if d})
    if nested:
        EventLogger.temp_log('info', f"Input has {len(nested)} sub-folder(s) with videos; the output keeps the same structure.")

    names = output_names(video_source)
    total_videos = len(video_source)
    work_items = []
    for video_index, video in enumerate(video_source, start=1):
        this_config_dict = DIRECTORY_CONFIG.to_dict()
        this_config_dict["source"] = video
        this_config_dict["flower_annotation_file"] = video_to_annotation.get(video)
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
            "device_override": (f"cuda:{gpu_ids[(video_index - 1) % len(gpu_ids)]}"
                                if gpu_ids and num_workers > 1 else None),
            "relative_output_dir": relative_dirs.get(video, ""),
            "output_name": names[video],
        })

    emit("run_started", total=total_videos,
         videos=[{"index": i["video_index"], "name": Path(i["directory_config"]["source"]).name,
                  "path": i["directory_config"]["source"]} for i in work_items])
    outcomes: dict[int, VideoOutcome] = {}

    def on_start(item: dict) -> None:
        emit("video_started", index=item["video_index"])

    def on_result(item: dict, outcome: VideoOutcome) -> None:
        outcomes[item["video_index"]] = outcome
        emit("video_finished", index=item["video_index"], **outcome.as_dict())
        if num_workers > 1 and outcome.status != NOT_STARTED and not run_control.events_enabled():
            finished = sum(o.status != NOT_STARTED for o in outcomes.values())
            print(f"[{finished}/{total_videos}] {_outcome_line(item, outcome)}", flush=True)

    if num_workers <= 1:
        stopped = _run_in_turn(work_items, on_start, on_result)
    else:
        EventLogger.temp_log(
            "info",
            f"Processing {total_videos} video(s) with {num_workers} parallel worker(s)"
            + (f", round-robin across GPUs {gpu_ids}" if gpu_ids else ""),
        )
        stopped = _run_in_parallel(work_items, num_workers, on_start, on_result)

    if not run_control.terminated:           # a cluster gives only seconds before it kills the job
        for stitch in ((False,) if stopped else (True, False)):
            try:
                _finish_results(work_items, outcomes, yaml_config, DIRECTORY_CONFIG.output, stitch)
                break
            except KeyboardInterrupt:        # stopped while stitching: still write the tables
                stopped = True
                if run_control.terminated:
                    break

    if stopped:
        code = run_control.EXIT_TERMINATED if run_control.terminated else run_control.EXIT_INTERRUPTED
    elif any(o.status == FAILED for o in outcomes.values()):
        code = run_control.EXIT_SOME_FAILED
    else:
        code = run_control.EXIT_OK
    counts = {s: sum(o.status == s for o in outcomes.values()) for s in run_control.STATUSES}
    emit("run_finished", counts=counts, exit_code=code, statuses={i: o.status for i, o in outcomes.items()})
    if not run_control.events_enabled():
        _print_batch_summary(work_items, outcomes, counts)
    return code


def _finish_results(work_items: list[dict], outcomes: dict[int, VideoOutcome], config: dict, output, stitch: bool) -> None:
    """Rejoin split tracks if asked to, then write visits.csv and summary.csv.
    The tracks are already saved, so a problem here is a warning."""
    from polytrack.tables import write_tables
    from polytrack.track_stitching import is_stitched, stitch_settings, stitch_video
    from polytrack.videos import output_root
    if stitch and (config.get("stitching") or {}).get("enabled"):
        settings = stitch_settings(config)
        for item in work_items:
            outcome = outcomes[item["video_index"]]
            if outcome.status not in (DONE, INCOMPLETE, SKIPPED) or is_stitched(Path(outcome.output), *settings):
                continue
            try:
                stitch_video(Path(outcome.output), *settings)
            except Exception as exc:
                LOGGER.warning(f"Stitching failed for {outcome.output}", exc_info=True)
                notice(f"The tracks of {Path(outcome.output).name} could not be stitched ({exc}). "
                       "The original tracks are not affected", "warning")
    for root in sorted({output_root(i["directory_config"]["source"], output) for i in work_items}):
        if not root.is_dir():
            continue
        try:
            done = write_tables(root)
            for again, first in done["duplicates"]:
                notice(f"{again} is the same recording as {first} and is counted once", "warning")
            notice(f"{done['visits']} flower visits in {done['videos']} video(s): see visits.csv and summary.csv "
                   f"in {done['folder']}")
        except FileExistsError as exc:
            notice(f"The tables were not written: {exc}", "warning")
        except PermissionError as exc:
            notice(f"{exc.filename or root} could not be written. If it is open in Excel, close it, then run: "
                   f'polytrack export "{root}"', "warning")
        except Exception as exc:
            LOGGER.warning("Writing the tables failed", exc_info=True)
            notice(f"visits.csv and summary.csv could not be written ({exc}). The tracks are not affected", "warning")


def _run_in_turn(work_items: list[dict], on_start, on_result) -> bool:
    """One video after another in this process. True if the batch was stopped."""
    # Overwriting one line only works on a terminal; in a log file it would
    # become a single line of many megabytes.
    live = sys.stdout.isatty()
    control = RunControl()
    stopped = False
    for item in work_items:
        if stopped or control.stop_requested():
            stopped = True
            on_result(item, VideoOutcome(NOT_STARTED))
            continue
        on_start(item)
        outcome = process_video(item, live_progress=live)
        on_result(item, outcome)
        stopped = outcome.ends_batch
    return stopped


def _run_in_parallel(work_items: list[dict], num_workers: int, on_start, on_result) -> bool:
    """Several videos at once. True if the batch was stopped."""
    from polytrack.worker_pool import run_videos
    with tempfile.TemporaryDirectory(prefix="polytrack-") as folder:
        # The workers watch a private file; orders in the user's are passed on.
        orders = RunControl()
        control_file = os.path.join(folder, "control")
        os.environ[run_control.ENV_CONTROL] = control_file
        return run_videos(process_video, work_items, num_workers, control_file, orders, on_start, on_result)


def flower_annotations(flower_config: Config, videos: list[str]) -> dict[str, str]:
    """{video: its flower annotation file}; empty unless flowers come from annotations."""
    if not getattr(flower_config, "track", False) or getattr(flower_config, "position_source", "detection") != "annotation":
        return {}
    folder = Path(getattr(flower_config, "annotation_directory", "") or "")
    if not folder.is_dir():
        raise SystemExit(f"flower_tracking.annotation_directory not found: {folder}")
    files = sorted((str(p) for p in folder.iterdir() if p.suffix == ".txt"), key=lambda p: Path(p).stem)
    if not files:
        raise SystemExit(f"No .txt annotation files found in {folder}")
    EventLogger.temp_log('info', f"Using {len(files)} flower annotation file(s) from {folder} for {len(videos)} video(s).")
    return map_annotations_to_videos(videos, files)


def check_output_folder(output, create: bool = True) -> None:
    """Fail before the first video, not at every one, if nothing can be written."""
    output = str(output).strip() if output is not None else ""
    if not output:
        return
    if output.startswith("REPLACE_WITH_"):
        raise SystemExit("Choose where to save the results: set directories.output in the config, or use --output-dir.")
    if not create:
        there = next((p for p in (Path(output).absolute(), *Path(output).absolute().parents) if p.exists()), None)
        if there is None or not there.is_dir() or not os.access(there, os.W_OK):
            raise SystemExit(f"Results cannot be saved in {output}: {there or output} is not a folder that can be written to")
        return
    try:
        Path(output).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SystemExit(f"Cannot use the output folder {output}: {exc.strerror}") from None
    if not os.access(output, os.W_OK):
        raise SystemExit(f"Cannot write to the output folder {output}.")


_STATUS_WORDS = {DONE: "Done", INCOMPLETE: "INCOMPLETE", SKIPPED: "Skipped", FAILED: "FAILED",
                 STOPPED: "Stopped", NOT_STARTED: "Not started"}


def _outcome_line(item: dict, outcome: VideoOutcome) -> str:
    detail = outcome.detail or (f"{outcome.tracks} tracks saved" if outcome.status == DONE else "")
    return (f"{_STATUS_WORDS[outcome.status]}: {Path(item['directory_config']['source']).name}"
            + (f" ({detail})" if detail else ""))


def _print_batch_summary(work_items: list[dict], outcomes: dict[int, VideoOutcome], counts: dict) -> None:
    """What happened to every video that needs the user's attention."""
    parts = [f"{n} {status.replace('_', ' ')}" for status, n in counts.items() if n]
    print(f"\nVideos: {len(work_items)} ({', '.join(parts)})")
    for item in work_items:
        outcome = outcomes[item["video_index"]]
        if outcome.status in (FAILED, INCOMPLETE, STOPPED):
            print(f"  {_outcome_line(item, outcome)}")
        for warning in outcome.warnings:
            print(f"  Check {Path(item['directory_config']['source']).name}: {warning}")
    if counts[STOPPED] or counts[NOT_STARTED]:
        print("Run the same command with --skip-existing to continue where it stopped.")


if __name__ == "__main__":
    cli_main()
