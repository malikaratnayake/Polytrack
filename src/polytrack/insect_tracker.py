"""
insect_tracker.py
=================
Insect detection and multi-frame tracking for Polytrack.

Classes
-------
DL_Detector
    Runs deep-learning inference through a configurable detection backend
    (Ultralytics YOLO or RF-DETR - see detection_backends.py), applies
    per-class confidence thresholds, and optionally verifies new detections
    with a secondary model.

FGBG_Detector
    Foreground/background segmentation (MOG2 or frame difference) that
    produces fast blob candidates without a deep-learning model.

InsectTracker
    Inherits from both DL_Detector and FGBG_Detector.  On each frame it
    combines both detection sources, associates detections with existing
    tracks via a configurable assignment algorithm, and returns structured
    arrays ready for the Recorder.
"""

import cv2
import numpy as np
import logging
import time
from polytrack.detection_cache import DetectionCache
from polytrack import roi_detection
from polytrack.motion_input import MotionInputBuilder
from polytrack.patch_flow import flow_step
from polytrack.scene_log import SceneLog
from polytrack.scene_compensation import IlluminationNormaliser, StabiliseGlobalMotion
from polytrack.detection_backends import load_detector
from polytrack.tracking_methods import TrackingMethods
from polytrack import fgbg_resolution

LOGGER = logging.getLogger()


class DL_Detector():

    def __init__(self,
                insect_detector: str,
                model_insects_large: str | None,
                insect_iou_threshold: float,
                dl_detection_confidence: float,
                dl_detection_confidence_floor: float | None,
                use_fp16: bool,
                dl_image_size: list,
                tracking_insect_classes: list,
                black_pixel_threshold: float | None,
                device: str,
                architecture: str | None = "auto",
                secondary_architecture: str | None = "auto",
                optimize_for_inference: bool = False,
                rfdetr_variant: str | None = None,
                secondary_rfdetr_variant: str | None = None,
                class_id_offset: int = 0,
                secondary_class_id_offset: int = 0) -> None:

        self.device = device
        # Architecture (Ultralytics YOLO / RF-DETR) is resolved once here;
        # everything below this line only ever sees decoded
        # [xmin, ymin, xmax, ymax, class, conf] rows.
        self.insect_detector = load_detector(
            insect_detector,
            device=self.device,
            architecture=architecture,
            use_fp16=use_fp16,
            optimize_for_inference=optimize_for_inference,
            variant=rfdetr_variant,
            class_id_offset=class_id_offset,
            role="insect detector",
        )
        self.detector_backend = self.insect_detector.name
        self.tracking_insect_classes = tracking_insect_classes
        self.insect_iou_threshold = insect_iou_threshold
        num_insect_classes = max(tracking_insect_classes) + 1 if tracking_insect_classes else 1
        self.dl_detection_confidence = self._normalize_conf_list(
            dl_detection_confidence, num_insect_classes, dl_detection_confidence
        )
        self.dl_detection_confidence_floor = self._normalize_conf_list(
            dl_detection_confidence_floor, num_insect_classes, self.dl_detection_confidence
        )
        self.min_detector_confidence = min(self.dl_detection_confidence)
        if any(
            floor < conf for floor, conf in zip(self.dl_detection_confidence_floor, self.dl_detection_confidence)
        ):
            self.min_detector_confidence = min(self.dl_detection_confidence_floor)
        # Kept for reporting/back-compat; each backend applies half precision
        # itself (CUDA-only on both, see detection_backends.py).
        self.use_fp16 = bool(use_fp16) and str(self.device).startswith("cuda")
        self.model_insects_large = None
        if model_insects_large:
            self.model_insects_large = load_detector(
                model_insects_large,
                device=self.device,
                architecture=secondary_architecture,
                use_fp16=use_fp16,
                variant=secondary_rfdetr_variant,
                class_id_offset=secondary_class_id_offset,
                role="secondary verification detector",
            )
        self.black_pixel_threshold = black_pixel_threshold
        self.dl_image_size = self._image_size_list(dl_image_size)

        return None

    @staticmethod
    def _image_size_list(value):
        """Config image_size as the list the backends and the native-crop
        check expect: [n] for one number, [w, h] for two, None if unset."""
        from polytrack.detection_backends import parse_image_size
        size = parse_image_size(value)
        if size is None:
            return None
        return [size[0]] if size[1] is None else [size[0], size[1]]

    def _normalize_conf_list(self, values, target_len: int, fallback: list) -> list[float]:
        if values is None:
            return list(map(float, fallback))
        if isinstance(values, (list, tuple, np.ndarray)):
            vals = [float(v) for v in values]
        else:
            vals = [float(values)]
        if len(vals) < target_len:
            vals.extend([vals[-1]] * (target_len - len(vals)))
        return vals[:target_len]
    
    def __process_dl_detections(self, 
                        _results: np.ndarray,
                        fg_detections: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        
        # Accumulate into Python lists and build arrays once at the end; repeated
        # np.vstack inside the loop reallocates on every detection (O(n^2)).
        _insect_rows = []
        _low_conf_rows = []
        fg_detections = np.asarray(fg_detections) if fg_detections is not None else np.zeros((0, 3))

        for result in _results:
            insect_class = int(result[4])
            confidence = result[5]
            mid_x = int((result[0] + result[2])/2)
            mid_y = int((result[1] + result[3])/2)
            box_w = float(abs(result[2] - result[0]))
            box_h = float(abs(result[3] - result[1]))
            area = int(abs((result[0] - result[2])*(result[1] - result[3])))
            if confidence >= self.dl_detection_confidence[insect_class]:
                _insect_rows.append((mid_x, mid_y, area, insect_class, confidence, box_w, box_h))
            elif confidence >= self.dl_detection_confidence_floor[insect_class]:
                _low_conf_rows.append((mid_x, mid_y, area, insect_class, confidence, box_w, box_h))

        _insect_detection = np.array(_insect_rows, dtype=float) if _insect_rows else np.zeros(shape=(0, 7))
        _low_conf_detection = np.array(_low_conf_rows, dtype=float) if _low_conf_rows else np.zeros(shape=(0, 7))
        return _insect_detection, _low_conf_detection
        

    def _dl_needed(self, nframe: int, fgbg_wants_it: bool, has_unverified: bool, wind_mode: bool) -> bool:
        """Should the detector run on this frame? Always when motion found
        something unexplained or lost a track, in wind mode, with no motion
        detector, while recording, or on the periodic sweep. Unverified tracks
        alone ask for it every frame in v6.0; with dl_unverified_interval > 1
        they only get a detector look every Nth frame (when nothing else
        needs one), which is most of the detector cost on busy footage."""
        cache = getattr(self, "det_cache", None)
        sweep = getattr(self, "dl_sweep_interval", None)
        other = (fgbg_wants_it or self.fgbg_detector is False or wind_mode
                 or (cache is not None and cache.recording)
                 or (sweep is not None and nframe % sweep == 0))
        if other:
            return True
        if not has_unverified:
            return False
        interval = int(getattr(self, "dl_unverified_interval", 1) or 1)
        if interval <= 1 or nframe % interval == 0:
            return True
        self._bump_stat("dl_skipped_unverified_only")
        return False

    def _bump_stat(self, key: str, amount: int = 1) -> None:
        stats = self.__dict__.setdefault("run_stats", {"frames_processed": 0, "dl_calls": 0, "wind_mode_frames": 0})
        stats[key] = stats.get(key, 0) + amount

    def _log_wind_transition(self, nframe: int, windy: bool, blobs: int, tracks: int) -> None:
        """One INFO line when wind mode switches on or off (with how long it
        lasted) instead of one per windy frame; per-frame detail is DEBUG.
        Episode count and length go to run_summary.json."""
        since = getattr(self, "_wind_since", None)
        if windy and since is None:
            self._wind_since = nframe
            self._bump_stat("wind_episodes")
            LOGGER.info(f"Wind mode ON at frame {nframe}: {blobs} FGBG blobs vs {tracks} tracked insects "
                        f"-> YOLO-first, confident-FGBG-fallback")
        elif not windy and since is not None:
            length = nframe - since
            self._wind_since = None
            stats = self.__dict__.setdefault("run_stats", {})
            stats["wind_longest_episode_frames"] = max(stats.get("wind_longest_episode_frames", 0), length)
            LOGGER.info(f"Wind mode OFF at frame {nframe} after {length} frames")
        if windy and LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(f"Wind mode (frame {nframe}): {blobs} FGBG blobs vs {tracks} tracked insects")

    def _add_native_crop_detections(self, frame: np.ndarray, detections, fg_detections) -> np.ndarray:
        """Report item 11: re-run the detector at native resolution on
        windows around motion candidates and tracked insects' predicted
        positions, then merge with the full-frame result. Skipped when the
        frame is no larger than the model input - there is nothing to gain."""
        crop_size = int(getattr(self, "native_crop_size", 640))
        if max(frame.shape[:2]) <= max(self.dl_image_size or [crop_size]) or crop_size >= min(frame.shape[:2]):
            return detections
        points = []
        predictions = getattr(self, "predictions", None)
        for row in (predictions if predictions is not None else []):
            points.append((float(row[1]), float(row[2])))
        for row in (fg_detections if fg_detections is not None else []):
            points.append((float(row[0]), float(row[1])))
        crops = roi_detection.plan_crops(points, frame.shape, crop_size, int(getattr(self, "native_crop_max", 6)))
        pieces = [np.asarray(detections, dtype=float).reshape(-1, 6)]
        windows = [frame[y0:y1, x0:x1] for x0, y0, x1, y1 in crops]
        options = dict(confidence=self.min_detector_confidence,
                       classes=self.tracking_insect_classes,
                       image_size=[crop_size, crop_size],
                       iou_threshold=self.insect_iou_threshold)
        # All windows go through the detector in one forward pass (about 1.5x
        # faster for six crops than six calls); a detector with only predict()
        # is called once per window as before.
        batch = getattr(self.insect_detector, "predict_batch", None)
        found_per_crop = (batch(windows, **options) if batch is not None
                          else [self.insect_detector.predict(w, **options) for w in windows])
        for (x0, y0, _x1, _y1), found in zip(crops, found_per_crop):
            if len(found):
                pieces.append(roi_detection.offset_boxes(found, x0, y0))
        self._bump_stat("native_crop_calls") if crops else None
        return roi_detection.merge_detections(np.vstack(pieces), self.insect_iou_threshold or 0.3)

    def _fgbg_cached(self, frame: np.ndarray, nframe: int) -> np.ndarray:
        """run_fgbg_detector, or its recorded output when a detection cache
        is active (see detection_cache.py)."""
        cache = getattr(self, "det_cache", None)
        if cache is not None and cache.replaying:
            scale = cache.get(nframe, "scale", empty_columns=1)
            if len(scale):
                self.activity_scale = float(scale.ravel()[0])
            return cache.get(nframe, "fgbg")
        detections = self.run_fgbg_detector(frame, nframe)
        if cache is not None and cache.recording:
            cache.put(nframe, "fgbg", detections)
            cache.put(nframe, "scale", [self.activity_scale])
        return detections

    def _dl_cached(self, frame: np.ndarray, fg_detections, nframe: int) -> np.ndarray:
        cache = getattr(self, "det_cache", None)
        if cache is not None and cache.replaying:
            self._bump_stat("dl_calls")
            self.dl_ran_this_frame = True
            self.last_low_confidence_detections = cache.get(nframe, "low")
            return cache.get(nframe, "dl")
        detections = self.run_dl_detector(frame, fg_detections)
        if cache is not None and cache.recording:
            cache.put(nframe, "dl", detections)
            cache.put(nframe, "low", getattr(self, "last_low_confidence_detections", np.zeros((0, 7))))
        return detections

    def close_detection_cache(self) -> None:
        if getattr(self, "stabiliser", None) is not None:
            self.run_stats["frames_stabilised"] = self.stabiliser.frames_corrected
        if getattr(self, "illumination", None) is not None:
            self.run_stats["lighting_events"] = self.illumination.lighting_events
        cache = getattr(self, "det_cache", None)
        if cache is not None:
            cache.save()
            self.run_stats["cache_misses"] = cache.misses
            self.run_stats["cache_mode"] = cache.mode

    def run_dl_detector(self, 
                        frame: np.ndarray,
                        fg_detections: np.ndarray | None = None) -> np.ndarray:

        self._bump_stat("dl_calls")
        self.dl_ran_this_frame = True

        
        mb = getattr(self, "motion_builder", None)
        if mb is not None:
            frame = mb.build(frame)         # feature N1: carry motion in the channels
        detections = self.insect_detector.predict(
            frame,
            confidence=self.min_detector_confidence,
            classes=self.tracking_insect_classes,
            image_size=self.dl_image_size,
            iou_threshold=self.insect_iou_threshold,
        )
        if getattr(self, "native_crops", False):
            detections = self._add_native_crop_detections(frame, detections, fg_detections)

        processed_detections, low_conf_detections = self.__process_dl_detections(detections, fg_detections)
        self.last_low_confidence_detections = low_conf_detections

        return processed_detections
    
    def DL_verify_new_insects(self,
                            frame: np.ndarray,
                            potential_new_insects: np.ndarray,
                            secondary_verification_confidence: list,
                            image_size: list) -> list:
        
        low_confidence = []

        for dl_detection in np.arange(len(potential_new_insects)):

                
            mid_x = int(potential_new_insects[dl_detection][0])
            mid_y = int(potential_new_insects[dl_detection][1])
            insect_type = int(potential_new_insects[dl_detection][3])

            # Get frame width and height
            frame_width = frame.shape[1]
            frame_height = frame.shape[0]

            insect_image = frame[max(mid_y-50,1):min(mid_y+50,frame_height-1), max(mid_x-50,1):min(mid_x+50,frame_width-1)]

            # Calculate black pixels in the image
            # A pixel is black only if every channel is 0. The old count
            # summed individual channel values, so the "percentage" divided
            # by pixels could reach 3 on a colour crop (report B13).
            is_black = insect_image == 0
            if is_black.ndim == 3:
                is_black = is_black.all(axis=-1)
            black_pixels = np.count_nonzero(is_black)

            # Calculate the percentage of black pixels in the image
            n_pixels = insect_image.shape[0] * insect_image.shape[1]
            black_pixel_percentage = black_pixels / n_pixels if n_pixels else 1.0

            if black_pixel_percentage > self.black_pixel_threshold:
                low_confidence.append(dl_detection)

            else:

                x0 = max(0, int(mid_x - 160))
                y0 = max(0, int(mid_y - 160))
                x1 = min(int(mid_x + 160), frame_width)
                y1 = min(int(mid_y + 160), frame_height)

                croped_frame = frame[y0:y1, x0:x1] 

                # black_frame = np.zeros((480,864,3), np.uint8)
                black_frame = np.zeros((640,640,3), np.uint8)
                black_frame[100:100+croped_frame.shape[0], 100:100+croped_frame.shape[1]] = croped_frame

                crop = cv2.flip(black_frame, -1)

                # cv2.imshow("Crop", crop)

                confidence = secondary_verification_confidence[insect_type]


                new_insect_detections = self.model_insects_large.predict(
                    crop,
                    confidence=confidence,
                    classes=[insect_type],
                    image_size=image_size,
                    augment=True,
                )

                if len(new_insect_detections) == 0:
                    low_confidence.append(dl_detection)
                else:
                    LOGGER.debug(f"New insect verification: {new_insect_detections}")
    
        new_insects = np.delete(potential_new_insects, low_confidence, axis=0)

        return new_insects
    



class FGBG_Detector(TrackingMethods):

    # v6.1 item 3 (off by default = v6.0 behaviour); set from the config in
    # InsectTracker.__init__.
    local_activity = False          # per-grid-cell activity scale for motion candidates
    wind_local = False              # in wind mode, motion blobs in calm cells may still start tracks
    wind_local_cell_blobs = 3       # blobs in a cell (or beside it) that make it "windy"
    activity_cell_ema = None
    activity_cell_scale = None

    
    last_full_frame = None

    def __init__(self,
                 model: list,
                 min_blob_area: int,
                 max_blob_area: int,
                 downscale_factor: int | str,
                 dilate_kernel_size: int,
                 movement_threshold: int,
                 warmup_frames: int,
                 compressed_video: bool,
                 video_filepath: str,
                 info_filename:str,
                 prediction_method:str,
                 show_fgbg_frame: bool,
                 max_fgbg_candidates: int | None = None,
                 detect_shadows: bool = True,
                 downscale_max: int = 3,
                 downscale_min_height: int = 360,
                 downscale_area_tolerance: float = 1.0,
                 refine_candidates_full_res: bool = True,
                 refine_roi_padding: int = 16,
                 mog2_history: int = 100,
                 mog2_var_threshold: float = 100.0,
                 base_majority_ksize: int = fgbg_resolution.BASE_MAJORITY_KSIZE,
                 stabilise: bool = False,
                 normalise_illumination: bool = False) -> None:

        super().__init__(prediction_method = prediction_method)
        self.min_blob_area = min_blob_area
        self.max_blob_area = max_blob_area
        self.max_fgbg_candidates = max_fgbg_candidates
        self.dilate_kernel_size = dilate_kernel_size
        self.movement_threshold = movement_threshold
        self.base_majority_ksize = int(base_majority_ksize)
        self.stabiliser = StabiliseGlobalMotion() if stabilise else None
        self.illumination = IlluminationNormaliser() if normalise_illumination else None
        self.warmup_frames = warmup_frames
        self.warmup_count = 0
        self.compressed_video = compressed_video
        self.video_filepath = video_filepath
        self.info_filename = info_filename
        self.show_fgbg_frame = show_fgbg_frame
        self.fgbf_model = model[0]
        if self.fgbf_model  == "MOG2":
            self.mog2_model = cv2.createBackgroundSubtractorMOG2(history=int(mog2_history), varThreshold=float(mog2_var_threshold), detectShadows=detect_shadows)
        else:
            self.prev_frame = None

        if self.compressed_video:
            self.video_frame_num, self.actual_frame_num, self.full_frame_num = self.get_compression_details(self.video_filepath, self.info_filename)

        # downscale_factor is either a manual int (>= 1) or the literal
        # string "auto" - resolving "auto" needs the frame's own shape,
        # which isn't known until the first real frame arrives, so
        # resolution is deferred to _ensure_downscale_resolved() (called
        # from preprocess_frame) rather than done here. See
        # docs/low-res-fgbg-plan.md §3 for why this can't be a closed-form
        # calculation and has to be a calibration instead.
        self._downscale_resolved = False
        self.downscale_max = downscale_max
        self.downscale_min_height = downscale_min_height
        self.downscale_area_tolerance = downscale_area_tolerance
        self.refine_candidates_full_res = refine_candidates_full_res
        self.refine_roi_padding = refine_roi_padding
        # Previous frame's full-resolution grey image, kept only for Tier-1
        # ROI refinement (_refine_candidates_full_res) - independent of
        # last_full_frame above, which is the *downscaled* compressed-video
        # reference frame the low-res stage itself diffs against.
        self._prev_full_res_gray: np.ndarray | None = None

        if isinstance(downscale_factor, int):
            # A manual factor needs no frame shape, so resolve eagerly -
            # this also keeps FGBG_Detector's pre-"auto" behaviour (and
            # every existing test/config using a plain int) unchanged in
            # shape: downscale_factor is set once, in __init__, not lazily.
            self._resolve_downscale_factor(downscale_factor)

        # Scene-activity estimate: reuses the foreground mask already built
        # for blob detection (no extra frame differencing), so it's
        # essentially free. activity_ema is a slow-moving baseline of "how
        # much of the frame is normally moving" for THIS video/scene, so
        # ambient sway that's simply typical here doesn't perpetually read
        # as anomalous; only activity above that adapted baseline (a gust)
        # drives escalation. activity_scale (>=1.0) is the single derived
        # signal consumed both same-frame (blob-area escalation below) and
        # by Recorder's new-track persistence gate (threaded out via
        # InsectTracker.run_tracker's return value).
        self.activity_ema: float | None = None
        self.activity_ema_alpha: float = 0.05
        self.activity_gain: float = 40.0
        self.activity_scale_cap: float = 4.0
        self.activity_scale: float = 1.0
        self.last_activity_ratio: float = 0.0

        # Graceful degradation for max_fgbg_candidates: escalate the area
        # threshold on the already-computed candidate set (cheap, no
        # recompute) instead of the old behaviour of discarding every FGBG
        # detection for the frame - including any real insect - the moment
        # the count exceeded the cap.
        self._candidate_thin_growth: float = 1.5
        self._candidate_thin_max_steps: int = 5

        return None
    
    def _resolve_downscale_factor(self, factor: int) -> None:
        """Finish setting up everything that depends on the downscale
        factor once it's known: the dilation kernel and majority-filter
        window (both derived together - see fgbg_resolution.derive_
        stage_params for why scaling the kernel alone, the old behaviour,
        silently let the minimum detectable insect balloon) and the resize
        ratio preprocess_frame uses."""
        self.downscale_factor = int(factor)
        dilate_s, ksize_s = fgbg_resolution.derive_stage_params(
            self.downscale_factor, self.dilate_kernel_size, self.base_majority_ksize
        )
        self.dilation_kernel = np.ones((dilate_s, dilate_s), dtype=np.uint8)
        self._majority_ksize = ksize_s
        self.fx = self.fy = 1.0 / self.downscale_factor
        self._downscale_resolved = True

    def _ensure_downscale_resolved(self, frame_shape: tuple) -> None:
        """Runs the "auto" calibration exactly once, on the first frame -
        deferred this late (rather than at __init__) because it needs the
        frame's own resolution, which InsectTracker's constructor is never
        given (see docs/low-res-fgbg-plan.md §6 phase 2 for why threading
        video_resolution through __init__ instead was rejected). A manual
        int factor is already resolved in __init__ and never re-enters
        here."""
        if self._downscale_resolved:
            return

        frame_h, frame_w = frame_shape[0], frame_shape[1]
        chosen, table = fgbg_resolution.select_downscale(
            resolution=(frame_w, frame_h),
            min_blob_area=self.min_blob_area,
            dilate_kernel_size=self.dilate_kernel_size,
            downscale_max=self.downscale_max,
            downscale_min_height=self.downscale_min_height,
            downscale_area_tolerance=self.downscale_area_tolerance,
            movement_threshold=self.movement_threshold,
            base_majority_ksize=self.base_majority_ksize,
        )
        if chosen == 1:
            floor = next((r.get("detection_floor_area") for r in table
                          if r["downscale_factor"] == 1), None)
            LOGGER.info(
                f"downscale_factor: auto -> 1 (min_blob_area={self.min_blob_area} "
                f"is below or too close to the full-resolution detection floor "
                f"({floor}); raise it to enable downscaling)"
            )
        else:
            LOGGER.info(f"downscale_factor: auto -> {chosen} (calibration: {table})")
        self._resolve_downscale_factor(chosen)

    def preprocess_frame(self,
                         frame: np.ndarray,
                         nframe: int) -> np.ndarray:

        self._ensure_downscale_resolved(frame.shape)

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Remove camera shake and exposure steps first (report items 16, 17).
        if getattr(self, "stabiliser", None) is not None:
            gray_full = self.stabiliser.apply(gray_full)
        if getattr(self, "illumination", None) is not None:
            gray_full = self.illumination.apply(gray_full)

        if self.downscale_factor == 1:
            downscaled_frame = gray_full
        else:
            downscaled_frame = cv2.resize(gray_full, dsize=None, fx=self.fx, fy=self.fy,
                                           interpolation=cv2.INTER_AREA)

        if self.compressed_video:
            if nframe in self.full_frame_num:
                self.last_full_frame = downscaled_frame
                preprocessed_frame = downscaled_frame
            else:
                diff_frame = cv2.absdiff(downscaled_frame, self.last_full_frame)
                preprocessed_frame = cv2.add(downscaled_frame, diff_frame)
        else:
            preprocessed_frame = downscaled_frame

        # Stashed purely for Tier-1 ROI refinement (_refine_candidates_
        # full_res) - independent of last_full_frame above, which is the
        # *downscaled* compressed-video reference frame the low-res stage
        # itself diffs against. Simplification: refinement always diffs
        # against the immediately-preceding processed frame's full-res
        # grey, even across a compressed-video gap; that only costs a
        # little refinement precision right at a gap seam, not recall.
        self._this_frame_full_res_gray = gray_full

        return preprocessed_frame

    def detect_foreground_blobs(self,
                                frame: np.ndarray) -> np.ndarray:

        if self.fgbf_model != "MOG2" and self.prev_frame is None:
            self.prev_frame = frame

        # Compute pixel difference between consecutive frames
        if self.fgbf_model == "MOG2":
            diff_frame = self.mog2_model.apply(frame)
            self.warmup_count += 1
            if self.warmup_count <= self.warmup_frames:
                return np.zeros_like(frame)
        else:
            diff_frame = cv2.absdiff(frame, self.prev_frame)

        # Convert to grayscale
        dilated_frame = cv2.dilate(diff_frame, kernel=self.dilation_kernel)

        # Cut off pixels that did not have "enough" movement. This is now a 2D array of just 1s and 0s
        _, threshed_diff = cv2.threshold(src=dilated_frame, thresh=self.movement_threshold, maxval=255, type=cv2.THRESH_BINARY)

        # Majority filter over a ksize x ksize window, bit-identical to
        # cv2.medianBlur(mask, ksize): threshed_diff is strictly {0, 255},
        # and the median of a binary window is just its majority vote,
        # which an integral-image box sum computes ~3x faster. At
        # downscale_factor 1, ksize is 21 (medianBlur(21) at full
        # resolution was ~78% of the per-frame FGBG cost, ~14 ms/frame
        # @1080p); at a larger factor it is derive_stage_params's own
        # scaled-down window - see that function for why this MUST shrink
        # with the frame instead of staying fixed at 21 processing-
        # resolution pixels (docs/low-res-fgbg-plan.md §1.2).
        ksize = self._majority_ksize
        dilated_mask = cv2.dilate(threshed_diff, kernel=self.dilation_kernel)
        window_sum = cv2.boxFilter(dilated_mask, cv2.CV_32S, (ksize, ksize), normalize=False, borderType=cv2.BORDER_REPLICATE)
        frame_mask = cv2.compare(window_sum, (ksize * ksize // 2 + 1) * 255, cv2.CMP_GE)

        self.activity_scale = self._update_activity_estimate(frame_mask)

        if self.show_fgbg_frame:
            cv2.imshow("Foreground Mask", frame_mask)

        if self.fgbf_model != "MOG2":
            self.prev_frame = frame

        return frame_mask

    def _update_activity_estimate(self, frame_mask: np.ndarray) -> float:
        """
        Fraction of pixels flagged foreground in the mask already computed
        for blob detection - free to compute, no extra frame differencing.
        Returns a >=1.0 scale factor: 1.0 in calm conditions, growing
        (capped at activity_scale_cap) the further this frame's activity is
        above the scene's own adapted baseline.
        """
        activity_ratio = float(np.count_nonzero(frame_mask)) / float(frame_mask.size)
        self.last_activity_ratio = activity_ratio

        if self.activity_ema is None:
            self.activity_ema = activity_ratio
            if self.local_activity:
                self._update_cell_activity(frame_mask)      # seeds the per-cell baseline too
            return 1.0

        excess = max(0.0, activity_ratio - self.activity_ema)
        self.activity_ema = (
            self.activity_ema_alpha * activity_ratio + (1.0 - self.activity_ema_alpha) * self.activity_ema
        )
        if self.local_activity:
            self._update_cell_activity(frame_mask)
        return 1.0 + min(excess * self.activity_gain, self.activity_scale_cap - 1.0)

    def _update_cell_activity(self, frame_mask: np.ndarray) -> None:
        """Same estimate as the frame-wide one, per cell of the wind grid, so
        a gust in one corner raises the bar there and nowhere else."""
        g = int(self.wind_dispersion_grid)
        cells = cv2.resize(frame_mask, (g, g), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if self.activity_cell_ema is None or self.activity_cell_ema.shape != cells.shape:
            self.activity_cell_ema = cells.copy()
            self.activity_cell_scale = np.ones_like(cells)
            return
        excess = np.maximum(0.0, cells - self.activity_cell_ema)
        self.activity_cell_ema = self.activity_ema_alpha * cells + (1.0 - self.activity_ema_alpha) * self.activity_cell_ema
        self.activity_cell_scale = 1.0 + np.minimum(excess * self.activity_gain, self.activity_scale_cap - 1.0)

    def activity_scale_at(self, x: float, y: float) -> float:
        """Activity scale (>= 1) of the grid cell containing (x, y); the
        frame-wide scale until per-cell estimates exist."""
        cells = self.activity_cell_scale
        hw = getattr(self, "_frame_hw", None)
        if cells is None or hw is None:
            return float(self.activity_scale)
        g = cells.shape[0]
        cx = int(np.clip(x / max(hw[1], 1) * g, 0, g - 1))
        cy = int(np.clip(y / max(hw[0], 1) * g, 0, g - 1))
        return float(cells[cy, cx])

    def calm_cell_blobs(self, detections: np.ndarray, frame_h: int, frame_w: int) -> np.ndarray:
        """Blobs whose grid cell and all eight neighbours hold fewer than
        wind_local_cell_blobs blobs: not part of a windy patch, so they may
        still seed a track while wind mode is on."""
        detections = np.asarray(detections)
        if len(detections) == 0:
            return detections
        g = int(self.wind_dispersion_grid)
        xs, ys = self._grid_cell_indices(detections, frame_h, frame_w)
        counts = np.zeros((g, g), dtype=int)
        np.add.at(counts, (ys, xs), 1)
        windy = np.pad(counts >= int(self.wind_local_cell_blobs), 1)
        near = np.zeros((g, g), dtype=bool)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                near |= windy[dy:dy + g, dx:dx + g]
        return detections[~near[ys, xs]]

    def _grid_cell_indices(self, detections: np.ndarray, frame_h: int, frame_w: int):
        """Maps each blob centroid onto an NxN grid over the frame (N =
        wind_dispersion_grid). Shared by _blob_dispersion (scene-wide spread)
        and _max_cell_blob_count (local cluster density)."""
        g = self.wind_dispersion_grid
        xs = np.clip((detections[:, 0] / max(frame_w, 1) * g).astype(int), 0, g - 1)
        ys = np.clip((detections[:, 1] / max(frame_h, 1) * g).astype(int), 0, g - 1)
        return xs, ys

    def _blob_dispersion(self, detections: np.ndarray, frame_h: int, frame_w: int) -> float:
        """
        Fraction of an NxN grid over the frame whose cells contain at least
        one blob centroid. Wind sweeping the whole scene produces many blobs
        spread widely (high fraction); a few real insects stay concentrated
        in a handful of cells (low fraction).
        """
        if len(detections) == 0:
            return 0.0

        xs, ys = self._grid_cell_indices(detections, frame_h, frame_w)
        occupied = len(set(zip(xs.tolist(), ys.tolist())))
        return occupied / float(self.wind_dispersion_grid ** 2)

    def _max_cell_blob_count(self, detections: np.ndarray, frame_h: int, frame_w: int) -> int:
        """
        Most blobs packed into any single grid cell. Catches the case
        _blob_dispersion misses: a single rustling bush/clump concentrated
        in one part of the frame - low scene-wide dispersion, but far denser
        in its own cell than real insects (which rarely pack together this
        tightly) would ever produce.
        """
        if len(detections) == 0:
            return 0

        xs, ys = self._grid_cell_indices(detections, frame_h, frame_w)
        _cells, counts = np.unique(np.stack([xs, ys], axis=1), axis=0, return_counts=True)
        return int(counts.max())

    def process_foreground_blobs(self,
                                 contours: np.ndarray)-> np.ndarray:

        # Accumulate into a Python list and build the array once. Repeated np.vstack
        # inside the loop reallocates the whole array on every blob (O(n^2)).
        _rows = []
        # Same-frame, zero-lag wind response: raise the effective min-area
        # bar when this frame is unusually active (see activity_scale),
        # instead of only reacting a frame late.
        scaled_min_area = self.min_blob_area * self.activity_scale

        for c in contours:
            cog_coord, _box_dims, _ = cv2.minAreaRect(c)
            cog_coord = [int(num * self.downscale_factor) for num in cog_coord]
            _box_dims = [int(num * self.downscale_factor) for num in _box_dims]

            _area = _box_dims[0] * _box_dims[1]

            if (_area > scaled_min_area) and (_area<self.max_blob_area):
                _rows.append(
                    (int(cog_coord[0]), int(cog_coord[1]), int(_area), 0, 0.0, float(_box_dims[0]), float(_box_dims[1]))
                )

        if not _rows:
            return np.zeros(shape=(0, 7))

        return np.array(_rows, dtype=float)
    

    def verify_detections(self,
                            detections: np.ndarray,
                            frame: np.ndarray) -> np.ndarray:
        
        for detection in detections:
            x, y = detection[0], detection[1]
            x, y = int(x), int(y)  # Ensure x and y are integers
            
            # Extract insect image with bounds checking
            insect_image = frame[
                max(y - 1, 0):min(y + 1, frame.shape[0]),
                max(x - 1, 0):min(x + 1, frame.shape[1])
            ]

            # Check if all pixels in the cropped image are black
            if np.all(insect_image == 0):
                detections = np.delete(detections, np.where((detections == detection).all(axis=1)), axis=0)

        return detections
    

    def _thin_excess_candidates(self, detections: np.ndarray) -> np.ndarray:
        """
        Bound worst-case FGBG candidate count without ever blacking out a
        frame's detections outright. The old behaviour discarded EVERY
        FGBG detection - including any real insect - the instant the count
        exceeded max_fgbg_candidates, which is precisely the wrong response
        during a wind gust (the moment real insects most need to still be
        found). Escalates the area threshold on the already-computed set
        first (cheap, no recompute); if that alone can't bring the count
        under the cap, falls back to keeping the largest-area candidates
        (real insects are more likely to survive than the smallest noise).
        """
        if len(detections) <= self.max_fgbg_candidates:
            return detections

        threshold = float(np.min(detections[:, 2]))
        working = detections
        for _ in range(self._candidate_thin_max_steps):
            threshold *= self._candidate_thin_growth
            narrowed = working[working[:, 2] > threshold]
            if len(narrowed) == 0:
                # This step's threshold overshot past every remaining
                # candidate at once. Stop escalating (keep the last
                # non-empty set) and let the keep-largest-N fallback below
                # bring it under the cap, rather than returning nothing.
                break
            working = narrowed
            if len(working) <= self.max_fgbg_candidates:
                return working

        if len(working) > self.max_fgbg_candidates:
            order = np.argsort(working[:, 2])[::-1]
            working = working[order[: self.max_fgbg_candidates]]

        return working

    def _refine_candidates_full_res(self, detections: np.ndarray) -> np.ndarray:
        """
        Tier-1 full-resolution refinement (docs/low-res-fgbg-plan.md §2.2):
        re-measures each coarse, low-resolution candidate against the two
        most recent FULL-resolution grey frames, inside a small ROI padded
        around the coarse detection's own full-res box. This restores the
        size/position precision the low-res stage's coarser majority
        filter loses, and re-applies the real min/max_blob_area gate to
        the refined (accurate) area - a candidate that only cleared the
        coarse gate because that gate was coarse gets dropped here, which
        is what makes the gate scale-invariant regardless of
        downscale_factor.

        No-op (returns detections unchanged) at downscale_factor 1 - there
        is no precision loss to correct for - and on the very first frame,
        when there is no previous full-res frame yet to diff against.
        """
        if (not self.refine_candidates_full_res or self.downscale_factor == 1
                or len(detections) == 0 or self._prev_full_res_gray is None):
            return detections

        gray_full = self._this_frame_full_res_gray
        prev_full = self._prev_full_res_gray
        height, width = gray_full.shape[:2]

        full_kernel = getattr(self, "_full_res_dilation_kernel", None)
        if full_kernel is None or full_kernel.shape[0] != self.dilate_kernel_size:
            full_kernel = np.ones((max(1, self.dilate_kernel_size),) * 2, dtype=np.uint8)
            self._full_res_dilation_kernel = full_kernel
        ksize = self.base_majority_ksize

        scaled_min_area = self.min_blob_area * self.activity_scale
        refined_rows = []
        # The re-measurement below uses frame differencing, which only sees
        # an insect that moved since the previous frame. Under MOG2 the
        # coarse detection can come from the background model instead (an
        # insect that has just paused), so failing the double-check must not
        # discard it - the coarse candidate is kept (report B7).
        keep_coarse_on_fail = self.fgbf_model == "MOG2"

        for cx, cy, _area, species, confidence, box_w, box_h in detections:
            pad = self.refine_roi_padding
            x0 = int(max(0, cx - box_w / 2 - pad))
            x1 = int(min(width, cx + box_w / 2 + pad))
            y0 = int(max(0, cy - box_h / 2 - pad))
            y1 = int(min(height, cy + box_h / 2 + pad))
            if x1 <= x0 or y1 <= y0:
                continue

            diff = cv2.absdiff(gray_full[y0:y1, x0:x1], prev_full[y0:y1, x0:x1])
            dilated = cv2.dilate(diff, kernel=full_kernel)
            _, threshed = cv2.threshold(dilated, self.movement_threshold, 255, cv2.THRESH_BINARY)
            dilated2 = cv2.dilate(threshed, kernel=full_kernel)
            window_sum = cv2.boxFilter(dilated2, cv2.CV_32S, (ksize, ksize),
                                        normalize=False, borderType=cv2.BORDER_REPLICATE)
            roi_mask = cv2.compare(window_sum, (ksize * ksize // 2 + 1) * 255, cv2.CMP_GE)

            contours, _ = cv2.findContours(roi_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                if keep_coarse_on_fail:
                    refined_rows.append((cx, cy, _area, species, confidence, box_w, box_h))
                continue  # frame differencing is the only judge otherwise - drop it

            # Ghosting guard: prev-frame differencing can produce a blob at
            # both the old and new position - keep only the contour
            # nearest the coarse candidate's own (already full-res) centroid.
            best = None
            best_dist = None
            for c in contours:
                (rcx, rcy), (rw, rh), _ = cv2.minAreaRect(c)
                full_cx, full_cy = rcx + x0, rcy + y0
                dist = (full_cx - cx) ** 2 + (full_cy - cy) ** 2
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best = (full_cx, full_cy, rw * rh, rw, rh)
            full_cx, full_cy, refined_area, rw, rh = best

            if not (scaled_min_area < refined_area < self.max_blob_area):
                continue  # an accurate full-res measurement outside the gate always drops

            refined_rows.append((full_cx, full_cy, refined_area, species, confidence, rw, rh))

        if not refined_rows:
            return np.zeros((0, detections.shape[1]))
        return np.array(refined_rows, dtype=float)

    def run_fgbg_detector(self,
                        frame: np.ndarray,
                        nframe) -> np.ndarray:

        # if self.compressed_video:
        preprocessed_frame = self.preprocess_frame(frame, nframe)

        foreground_blobs = self.detect_foreground_blobs(preprocessed_frame)

        contours, _ = cv2.findContours(foreground_blobs, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        detections = self.process_foreground_blobs(contours)
        detections = self._refine_candidates_full_res(detections)
        self._prev_full_res_gray = self._this_frame_full_res_gray

        if self.max_fgbg_candidates is not None and self.max_fgbg_candidates > 0:
            if len(detections) > self.max_fgbg_candidates:
                pre_thin_count = len(detections)
                detections = self._thin_excess_candidates(detections)
                LOGGER.debug(
                    f"Thinned FGBG detections ({pre_thin_count} -> {len(detections)}, "
                    f"cap {self.max_fgbg_candidates}, activity_scale {self.activity_scale:.2f})"
                )

        if self.compressed_video:
            detections = self.verify_detections(detections, frame)

        # print(detections)

        return detections

class InsectTracker(DL_Detector, FGBG_Detector):

    def __init__(self,
                 config: dict,
                 source_config: dict,
                 directory_config: dict,
                 device: str) -> None:

        
        TrackingMethods.__init__(self,
                                 prediction_method=config.prediction_method)
        self.dl_detector, self.secondary_verification, self.fgbg_detector = self.detectors_in_use(config.detectors)
        # insect_tracking.detection_interval: a periodic full DL sweep that
        # runs even when motion detection has nothing to report, so an
        # insect that never moves enough to appear in FGBG is still found.
        # The setting was documented but never read before (report B4).
        _interval = getattr(config, "detection_interval", None)
        self.dl_sweep_interval = int(_interval) if _interval and int(_interval) > 0 else None
        
        if self.dl_detector is True or self.secondary_verification is True:
            secondary_props = config.detector_properties.secondary_verification if self.secondary_verification else None
            DL_Detector.__init__(self,
                                insect_detector = config.detector_properties.dl_detection.model,
                                model_insects_large = secondary_props.model if secondary_props is not None else None,
                                insect_iou_threshold = config.detector_properties.dl_detection.iou_threshold,
                                dl_detection_confidence = config.detector_properties.dl_detection.detection_confidence,
                                dl_detection_confidence_floor = getattr(config.detector_properties.dl_detection, "detection_confidence_floor", None),
                                use_fp16 = getattr(config.detector_properties.dl_detection, "use_fp16", False),
                                dl_image_size = config.detector_properties.dl_detection.image_size,
                                tracking_insect_classes = config.classes,
                                black_pixel_threshold = secondary_props.black_pixel_threshold if secondary_props is not None else None,
                                device=device,
                                architecture = getattr(config.detector_properties.dl_detection, "architecture", "auto"),
                                secondary_architecture = getattr(secondary_props, "architecture", "auto") if secondary_props is not None else "auto",
                                optimize_for_inference = getattr(config.detector_properties.dl_detection, "optimize_for_inference", False),
                                rfdetr_variant = getattr(config.detector_properties.dl_detection, "rfdetr_variant", None),
                                secondary_rfdetr_variant = getattr(secondary_props, "rfdetr_variant", None) if secondary_props is not None else None,
                                class_id_offset = getattr(config.detector_properties.dl_detection, "class_id_offset", 0),
                                secondary_class_id_offset = getattr(secondary_props, "class_id_offset", 0) if secondary_props is not None else 0)
        
        # Always defined so run_tracker() can safely report it regardless of
        # whether FGBG (the only source of the underlying signal) is enabled.
        self.activity_scale: float = 1.0
        _dl = getattr(getattr(config, "detector_properties", None), "dl_detection", None)
        self.native_crops = bool(getattr(_dl, "native_crops", False))
        self.motion_builder = MotionInputBuilder() if bool(getattr(_dl, "motion_input", False)) else None
        self.native_crop_size = int(getattr(_dl, "native_crop_size", 640))
        self.native_crop_max = int(getattr(_dl, "native_crop_max", 6))
        self.scene_log = SceneLog()
        # v6.1 item 4: while a track is missed by both detectors, accept a
        # low-confidence detector box (between detection_confidence_floor
        # and detection_confidence) right beside where it should be as that
        # frame's position, written as "dl_low".
        self.dl_unverified_interval = max(1, int(getattr(config, "dl_unverified_interval", 1) or 1))
        self.slow_frame_warn_seconds = float(getattr(config, "slow_frame_warn_seconds", 20.0) or 0.0)
        self.lowconf_fill = bool(getattr(config, "lowconf_fill", False))
        self.lowconf_fill_gate_scale = float(getattr(config, "lowconf_fill_gate_scale", 0.6))
        self.lowconf_fill_max_frames = int(getattr(config, "lowconf_fill_max_frames", 15))
        self.patch_flow = bool(getattr(config, "patch_flow", False))
        self.patch_flow_max_frames = int(getattr(config, "patch_flow_max_frames", 5))
        self.det_cache = DetectionCache.from_env(getattr(directory_config, "source", None))
        self.run_stats = {"frames_processed": 0, "dl_calls": 0, "wind_mode_frames": 0}
        self.model_paths = [m for m in (
            getattr(getattr(config.detector_properties, "dl_detection", None), "model", None) if self.dl_detector else None,
            getattr(getattr(config.detector_properties, "secondary_verification", None), "model", None) if self.secondary_verification else None,
        ) if m] if getattr(config, "detector_properties", None) is not None else []

        if self.fgbg_detector is True:
            FGBG_Detector.__init__(self,
                                    model = config.detector_properties.fgbg_detection.model,
                                    min_blob_area = config.min_blob_area,
                                    max_blob_area = config.max_blob_area,
                                    downscale_factor = config.detector_properties.fgbg_detection.downscale_factor,
                                    dilate_kernel_size = config.detector_properties.fgbg_detection.dilate_kernel_size,
                                    movement_threshold = config.detector_properties.fgbg_detection.movement_threshold,
                                    warmup_frames = config.detector_properties.fgbg_detection.warmup_frames,
                                    compressed_video = source_config.compressed_video,
                                    video_filepath = directory_config.source,
                                    info_filename = source_config.compression_info,
                                    prediction_method = config.prediction_method,
                                    show_fgbg_frame = config.detector_properties.fgbg_detection.show,
                                    max_fgbg_candidates = getattr(config.detector_properties.fgbg_detection, "max_fgbg_candidates", None),
                                    detect_shadows = getattr(config.detector_properties.fgbg_detection, "detect_shadows", True),
                                    mog2_history = getattr(config.detector_properties.fgbg_detection, "mog2_history", 100),
                                    mog2_var_threshold = getattr(config.detector_properties.fgbg_detection, "mog2_var_threshold", 100.0),
                                    stabilise = getattr(config.detector_properties.fgbg_detection, "stabilise", False),
                                    normalise_illumination = getattr(config.detector_properties.fgbg_detection, "normalise_illumination", False),
                                    base_majority_ksize = getattr(config.detector_properties.fgbg_detection, "base_majority_ksize", fgbg_resolution.BASE_MAJORITY_KSIZE),
                                    downscale_max = getattr(config.detector_properties.fgbg_detection, "downscale_max", 3),
                                    downscale_min_height = getattr(config.detector_properties.fgbg_detection, "downscale_min_height", 360),
                                    downscale_area_tolerance = getattr(config.detector_properties.fgbg_detection, "downscale_area_tolerance", 1.0),
                                    refine_candidates_full_res = getattr(config.detector_properties.fgbg_detection, "refine_candidates_full_res", True),
                                    refine_roi_padding = getattr(config.detector_properties.fgbg_detection, "refine_roi_padding", 16))
            wind_props = config.detector_properties.fgbg_detection
            self.activity_ema_alpha = getattr(wind_props, "activity_ema_alpha", self.activity_ema_alpha)
            self.activity_gain = getattr(wind_props, "activity_gain", self.activity_gain)
            self.activity_scale_cap = getattr(wind_props, "activity_scale_cap", self.activity_scale_cap)
            self._candidate_thin_growth = getattr(wind_props, "candidate_thin_growth", self._candidate_thin_growth)
            self._candidate_thin_max_steps = getattr(wind_props, "candidate_thin_max_steps", self._candidate_thin_max_steps)

            # Wind mode: YOLO gets first look at every track for a frame whose
            # FGBG blobs look like wind-blown foliage - either scene-wide sway
            # or a dense localized clump - rather than insects. FGBG only gets
            # to rescue a track YOLO missed that frame if the match is tight
            # enough to trust (see _detect_wind_mode / _confident_fgbg_rescue).
            self.wind_yolo_only = getattr(wind_props, "wind_yolo_only", False)
            self.wind_excess_blob_margin = getattr(wind_props, "wind_excess_blob_margin", 5)
            self.wind_hold_frames = int(getattr(wind_props, "wind_hold_frames", 10))
            self.wind_baseline_frames = int(getattr(wind_props, "wind_baseline_frames", 300))
            self.wind_size_check = bool(getattr(wind_props, "wind_size_check", True))
            self.wind_dispersion_grid = getattr(wind_props, "wind_dispersion_grid", 8)
            self.wind_min_cell_fraction = getattr(wind_props, "wind_min_cell_fraction", 0.2)
            self.wind_cluster_blob_threshold = getattr(wind_props, "wind_cluster_blob_threshold", 6)
            self.wind_fallback_gate_scale = getattr(wind_props, "wind_fallback_gate_scale", 0.5)
            self.local_activity = bool(getattr(wind_props, "local_activity", False))
            self.wind_local = bool(getattr(wind_props, "wind_local", False))
            self.wind_local_cell_blobs = int(getattr(wind_props, "wind_local_cell_blobs", 3))

        self.predictions = []
        self.max_interframe_travel = config.jump_distance
        self.compressed_video = source_config.compressed_video
        self.iou_threshold = config.iou_threshold
        self.insect_boundary_extension = config.insect_boundary_extension
        self.overlap_use_boxes = bool(getattr(config, "overlap_use_boxes", False))
       
        if self.secondary_verification:
            self.secondary_verification_confidence = config.detector_properties.secondary_verification.detection_confidence
            self.secondary_verification_imgsz = config.detector_properties.secondary_verification.image_size
        else:
            self.secondary_verification_confidence = []
            self.secondary_verification_imgsz = []
        self.clean_fgbg_detections = config.detector_properties.fgbg_detection.clean_detections
        if self.clean_fgbg_detections:
            self.prev_fgbg_detection = None
        fgbg_props = config.detector_properties.fgbg_detection
        self.clean_distance_thresh = getattr(fgbg_props, "clean_distance_thresh", 3.0)
        self.clean_area_ratio_thresh = getattr(fgbg_props, "clean_area_ratio_thresh", 0.25)
        self.missing_jump_scale = getattr(config, "missing_jump_scale", 1.5)
        self.missing_jump_scale_by_class = self._normalize_missing_jump_scale_by_class(
            getattr(config, "missing_jump_scale_by_class", None)
        )
        self.associated_columns = 8

        # Speed-adaptive association gate: jump_distance is a single fixed
        # pixel budget, but a fast insect (or one close to the camera)
        # legitimately moves further per frame than a slow/distant one of
        # the same species. Rather than re-tuning jump_distance per video,
        # the gate widens per-track using that track's own last-known speed
        # (from TrackingMethods.track_velocities, updated every frame
        # regardless of prediction_method) and how long it has been missing,
        # then is capped so it can never grow large enough to steal a
        # detection that plausibly belongs to a different, nearby track.
        self.gate_speed_multiplier = getattr(config, "gate_speed_multiplier", 2.0)
        self.gate_missing_growth_px = getattr(config, "gate_missing_growth_px", 5.0)
        self.gate_missing_growth_cap_frames = getattr(config, "gate_missing_growth_cap_frames", 10)
        self.gate_max_multiplier = getattr(config, "gate_max_multiplier", 3.0)
        self.dl_rescue_require_species_match = getattr(config, "dl_rescue_require_species_match", True)
        # Consecutive frames each track id has failed to associate at all
        # (its own bookkeeping - deliberately independent of Recorder's
        # missing_counts so InsectTracker stays self-contained).
        self.consecutive_missing: dict[int, int] = {}

        # Optional overrides for the persistent Kalman filter's tuning
        # (only used when insect_tracking.prediction_method is Kalman).
        # Left at TrackingMethods' defaults when not present in config.
        kalman_initial_covariance = getattr(config, "kalman_initial_covariance", None)
        if kalman_initial_covariance is not None:
            self.kalman_initial_covariance = float(kalman_initial_covariance)
        kalman_process_noise = getattr(config, "kalman_process_noise", None)
        if kalman_process_noise is not None:
            self._kalman_process_noise = np.eye(4) * float(kalman_process_noise)
        kalman_observation_noise = getattr(config, "kalman_observation_noise", None)
        if kalman_observation_noise is not None:
            self._kalman_observation_noise = np.eye(2) * float(kalman_observation_noise)

        try:
            self.assignment_method = config.assignment_method[0]
        except (TypeError, IndexError, AttributeError):
            # Malformed or missing config entry — fall back to a safe default.
            LOGGER.warning(
                "Could not read assignment_method from config; defaulting to 'HungarianMethod'."
            )
            self.assignment_method = "HungarianMethod"
        LOGGER.info(f"Assignment method: {self.assignment_method}")

        # Ensure compressed-video frame-number lists are always defined.
        # FGBG_Detector.__init__ only populates these when both fgbg_detector=True
        # AND compressed_video=True.  Without this guard, run_tracker() would raise
        # AttributeError when using DL-only mode on a compressed video.
        if not hasattr(self, "video_frame_num"):
            self.video_frame_num: list[int] = []
        if not hasattr(self, "actual_frame_num"):
            self.actual_frame_num: list[int] = []
        if not hasattr(self, "full_frame_num"):
            self.full_frame_num: list[int] = []

        return None
    

    def detectors_in_use(self, 
                          detectors: list) -> tuple:
        
        dl_detection = "dl_detection" in detectors
        secondary_verification = "secondary_verification" in detectors
        fgbg_detection = "fgbg_detection" in detectors

        LOGGER.info(f"Detectors in use: Deep Learning Detector: {dl_detection}, "
                    f"Secondary Deep Learning Detector: {secondary_verification}, "
                    f"FGBG Detector: {fgbg_detection}")

        return dl_detection, secondary_verification, fgbg_detection


    def run_tracker(self, 
                    frame: np.ndarray,
                    nframe: int,
                    predictions: np.ndarray,
                    unverified_track_ids: list[int] | None = None) -> np.ndarray:
                
        
        self.predictions = predictions
        self._frame_low_conf = np.zeros((0, 7))
        self._frame_hw = frame.shape[:2]
        self._bump_stat("frames_processed")
        self.dl_ran_this_frame = False

        LOGGER.debug(f"Frame Number: {nframe}------------------------------")

        if unverified_track_ids is None:
            unverified_track_ids = []

        if self.fgbg_detector is True:
        
            fg_detections = self._fgbg_cached(frame, nframe)

            if self.clean_fgbg_detections:

                if self.prev_fgbg_detection is None:
                    self.prev_fgbg_detection = fg_detections

                fg_detections = self.clean_detections(
                    self.prev_fgbg_detection,
                    fg_detections,
                    distance_thresh=self.clean_distance_thresh,
                    area_ratio_thresh=self.clean_area_ratio_thresh,
                )
                
            dl_detections = None

            if len(fg_detections) > 0:
                fgbg_associated_detections, fgbg_missing_insects, fgbg_unassociated_detections = self.process_detections(fg_detections,
                                                                                                                        dl_detections, 
                                                                                                                        self.predictions)
            else:
                fgbg_associated_detections, fgbg_unassociated_detections = [], []
                fgbg_missing_insects = [i[0] for i in self.predictions]

            LOGGER.debug(
                f"FG detections: {fg_detections}, "
                f"FG associated detections: {fgbg_associated_detections}, "
                f"FG missing insects: {fgbg_missing_insects}, "
                f"FG unassociated detections: {fgbg_unassociated_detections}")

            if self.clean_fgbg_detections and len(fg_detections)>0:
                self.prev_fgbg_detection = fg_detections

        else:
            fgbg_associated_detections, fgbg_unassociated_detections, fg_detections = [], [], []
            fgbg_missing_insects = [i[0] for i in self.predictions]

        wind_mode = self.fgbg_detector and self.dl_detector and self._detect_wind_mode(
            fg_detections, self.predictions, frame.shape
        )
        wind_mode = self._apply_wind_hold(bool(wind_mode))

        self._log_wind_transition(nframe, bool(wind_mode), len(fg_detections), len(self.predictions))
        if wind_mode:
            self._bump_stat("wind_mode_frames")
            fgbg_associated_detections, fgbg_unassociated_detections = [], []
            fgbg_missing_insects = [i[0] for i in self.predictions]
            if self.wind_local and len(fg_detections) > 0:
                # Windy patches stay YOLO-only; blobs elsewhere may still
                # seed tracks (they face the size check and hit requirement).
                fgbg_unassociated_detections = self.calm_cell_blobs(fg_detections, frame.shape[0], frame.shape[1])
                self._bump_stat("wind_local_blobs_released", len(fgbg_unassociated_detections))
                self._bump_stat("wind_local_blobs_held", len(fg_detections) - len(fgbg_unassociated_detections))

        new_insects_fgbg = fgbg_unassociated_detections if self.fgbg_detector else []
        if wind_mode:
            new_insects_fgbg = self._wind_size_filter(new_insects_fgbg)

        if self.dl_detector is True:

            # if ((len(fgbg_missing_insects) >0  or len(fgbg_unassociated_detections)>0 or (len(fg_detections) > len(self.predictions)) or (len(fg_detections) == 0 and self.compressed_video)) and ((self.compressed_video and (nframe not in self.full_frame_num)) or (not self.compressed_video))) or self.fgbg_detector is False:
                # dl_predictions = np.zeros(shape=(0,3))
                # for pred in np.arange(len(fgbg_missing_insects)):
                #     dl_predictions = np.vstack([dl_predictions,([row for row in self.predictions if fgbg_missing_insects[pred] == row[0]])])
            if self._dl_needed(nframe, len(fgbg_missing_insects) > 0 or len(fgbg_unassociated_detections) > 0,
                               len(unverified_track_ids) > 0, wind_mode):

                
                _t_dl = time.perf_counter()
                dl_detections = self._dl_cached(frame, fg_detections, nframe)
                self._bump_stat("seconds_dl", time.perf_counter() - _t_dl)
                self._note_dl_areas(dl_detections)
                low_conf_detections = getattr(self, "last_low_confidence_detections", np.zeros((0, 7)))
                self._frame_low_conf = low_conf_detections

                # if len(fgbg_associated_detections) > 0: 
                #     fgbg_associated_positions = fgbg_associated_detections[:, 1:4]
                #     combined_fgbg_detections = [fgbg_associated_positions, fgbg_unassociated_detections]
                # else:
                #     combined_fgbg_detections = [fgbg_associated_detections, fgbg_unassociated_detections]

                dl_associated_detections, dl_missing_insects, potential_new_insects = self.process_detections(fg_detections, dl_detections, self.predictions)
                low_conf_associated_detections = np.zeros((0, self.associated_columns))
                if len(low_conf_detections) > 0 and len(unverified_track_ids) > 0 and len(self.predictions) > 0:
                    unverified_predictions = np.array(
                        [row for row in self.predictions if int(row[0]) in set(unverified_track_ids)]
                    )
                    if unverified_predictions.size > 0:
                        low_conf_associated_detections, _, _ = self.process_detections(
                            None, low_conf_detections, unverified_predictions
                        )

                if len(potential_new_insects) > 0 and len(dl_missing_insects) > 0:
                    relinked, potential_new_insects, dl_missing_insects = self.relink_missing_tracks(
                        potential_new_insects,
                        dl_missing_insects,
                        self.predictions,
                        relink_scale=None,
                        require_species_match=self.dl_rescue_require_species_match,
                    )
                    if len(relinked) > 0:
                        dl_associated_detections = np.vstack([dl_associated_detections, relinked])

                if potential_new_insects.any() and (not self.compressed_video or (self.compressed_video and (nframe not in self.full_frame_num))):
                    new_insects = self.verify_new_insects(frame, potential_new_insects, fgbg_associated_detections)
                else:
                    new_insects = []

                # Outside wind mode this only runs once FGBG has already shown
                # it found something this frame (len(fgbg_associated_detections) > 0
                # from the pre-DL pass above). In wind mode that pass was
                # skipped on purpose - YOLO gets first look at every track -
                # so this is opted back in unconditionally for wind_mode,
                # gated instead by _confident_fgbg_rescue below.
                if len(dl_missing_insects) > 0 and (len(fgbg_associated_detections) > 0 or wind_mode):
                    missing_set = set(dl_missing_insects)
                    fg_pred_rows = [row for row in self.predictions if row[0] in missing_set]
                    fg_predictions = np.array(fg_pred_rows, dtype=float) if fg_pred_rows else np.zeros(shape=(0, 3))

                    fg_detections = self.remove_associated_detections(fg_detections, dl_associated_detections)

                    fgbg_associated_detections, fgbg_missing_insects, _ = self.process_detections(fg_detections, None, fg_predictions)

                    if wind_mode:
                        fgbg_associated_detections = self._confident_fgbg_rescue(
                            fgbg_associated_detections, fg_predictions
                        )
                        rescued_ids = (
                            set(int(d[0]) for d in fgbg_associated_detections)
                            if len(fgbg_associated_detections) > 0 else set()
                        )
                        fgbg_missing_insects = [mid for mid in dl_missing_insects if mid not in rescued_ids]
                        self._bump_stat("wind_fallback_attempts", len(missing_set))
                        self._bump_stat("wind_fallback_rescues", len(rescued_ids))
                        LOGGER.debug(
                            f"Wind mode fallback (frame {nframe}): confidently rescued "
                            f"{len(rescued_ids)}/{len(missing_set)} YOLO-missed track(s) via FGBG"
                        )

                    dl_missing_insects = fgbg_missing_insects

                else:
                    fgbg_associated_detections = []

                

                LOGGER.debug(f"DL Detection: {dl_detections},"
                             f"DL Associated Detections: {dl_associated_detections},"
                             f"DL Missing Insects: {dl_missing_insects},"
                             f"Possible New Insects: {potential_new_insects},"
                             f"New Insects: {new_insects}")
                

            else:
                dl_associated_detections, new_insects = [], []
                low_conf_associated_detections = np.zeros((0, self.associated_columns))
                if len(fgbg_missing_insects)>0:
                    dl_missing_insects = fgbg_missing_insects
                else:
                    dl_missing_insects = []

        else:
            dl_associated_detections = []
            dl_missing_insects = fgbg_missing_insects
            # FGBG-only: new motion candidates go out as new_insects_fgbg. They
            # used to be returned here too, so the recorder stamped them
            # "dl" with confidence 0 and counted a DL hit that never ran (B16).
            new_insects = []
            low_conf_associated_detections = np.zeros((0, self.associated_columns))

        if self.fgbg_detector:
            base_missing = fgbg_missing_insects
        else:
            base_missing = dl_missing_insects
        dl_ids = set(int(det[0]) for det in dl_associated_detections) if len(dl_associated_detections) > 0 else set()
        missing_insects_out = [mid for mid in base_missing if mid not in dl_ids]

        # Bookkeeping for the speed-adaptive gate's missing-frame term
        # (_build_gate_vector): count consecutive misses per id, reset on
        # any real association, and drop ids the caller isn't tracking
        # anymore (predictions reflects this frame's full active+missing
        # id set - once Recorder saves/evicts a track it stops appearing).
        if len(fgbg_associated_detections) > 0:
            for det in fgbg_associated_detections:
                self.consecutive_missing.pop(int(det[0]), None)
        if len(dl_associated_detections) > 0:
            for det in dl_associated_detections:
                self.consecutive_missing.pop(int(det[0]), None)
        for mid in missing_insects_out:
            mid = int(mid)
            self.consecutive_missing[mid] = self.consecutive_missing.get(mid, 0) + 1
        current_prediction_ids = {int(p[0]) for p in self.predictions} if len(self.predictions) > 0 else set()
        for stale_id in [tid for tid in self.consecutive_missing if tid not in current_prediction_ids]:
            del self.consecutive_missing[stale_id]

        self._observe_scene(frame, nframe, fg_detections, wind_mode)
        missing_insects_out, fgbg_associated_detections = self._apply_lowconf_fill(
            missing_insects_out, fgbg_associated_detections, dl_associated_detections)
        missing_insects_out, fgbg_associated_detections = self._apply_patch_flow(
            frame, missing_insects_out, fgbg_associated_detections, dl_associated_detections)

        return (
            fgbg_associated_detections,
            dl_associated_detections,
            missing_insects_out,
            new_insects,
            new_insects_fgbg,
            low_conf_associated_detections,
            self.activity_scale,
        )

    def _apply_lowconf_fill(self, missing_ids, fgbg_associated, dl_associated):
        """Item 4: for a track both detectors missed, take the nearest
        low-confidence detector box within a tight gate as its position this
        frame. Such boxes never become tracks or count as confirmed hits;
        the recorder writes them as "dl_low" (listed in self.lowconf_ids).
        Skipped for boxes that sit on an insect already associated this
        frame, and at most lowconf_fill_max_frames in a row per track."""
        self.lowconf_ids = set()
        runs = self.__dict__.setdefault("_lowconf_runs", {})
        for rows in (fgbg_associated, dl_associated):
            for det in (rows if rows is not None else []):
                runs[int(det[0])] = 0
        low = self._frame_low_conf
        if not self.lowconf_fill or len(low) == 0 or len(missing_ids) == 0 or len(self.predictions) == 0:
            return missing_ids, fgbg_associated

        taken = [np.asarray(r, dtype=float) for rows in (fgbg_associated, dl_associated)
                 for r in (rows if rows is not None else [])]
        keep = []
        for box in low:
            radius = 0.75 * np.sqrt(max(float(box[2]), 1.0))
            if any(np.hypot(box[0] - t[1], box[1] - t[2]) <= max(radius, 0.75 * np.sqrt(max(t[3], 1.0))) for t in taken):
                continue
            keep.append(box)
        eligible = {int(m) for m in missing_ids if runs.get(int(m), 0) < self.lowconf_fill_max_frames}
        self._bump_stat("lowconf_fill_capped", len(missing_ids) - len(eligible))
        preds = np.array([p for p in self.predictions if int(p[0]) in eligible])
        if not keep or preds.size == 0:
            return missing_ids, fgbg_associated
        keep = np.array(keep, dtype=float)
        gates = self._build_gate_vector(preds, self.max_interframe_travel[0] * self.lowconf_fill_gate_scale)
        self._bump_stat("lowconf_fill_attempts", len(preds))
        pairs = self.hungarian_assignment(detections=keep, predictions=preds, cost_threshold=gates)
        if not pairs:
            return missing_ids, fgbg_associated
        new_rows, filled = [], set()
        for det_idx, pred_idx in pairs:
            x, y, area, species, conf = self.decode_detections(keep, det_idx)
            row = np.zeros(self.associated_columns)
            row[:6] = [int(preds[pred_idx, 0]), x, y, area, species, conf]
            bw, bh = self.decode_bbox_dims(keep, det_idx)
            if bw is not None and bh is not None:
                row[6:8] = [bw, bh]
            new_rows.append(row)
            filled.add(int(preds[pred_idx, 0]))
            runs[int(preds[pred_idx, 0])] = runs.get(int(preds[pred_idx, 0]), 0) + 1
        self.lowconf_ids = filled
        self._bump_stat("lowconf_fills", len(filled))
        fgbg_associated = np.vstack([fgbg_associated, new_rows]) if len(fgbg_associated) else np.array(new_rows)
        return [m for m in missing_ids if int(m) not in filled], fgbg_associated

    def _apply_patch_flow(self, frame, missing_ids, fgbg_associated, dl_associated):
        """Feature N5: for tracks both detectors missed this frame, follow the
        pixels inside the last box (patch_flow.flow_step) and, if they can be
        followed, report the track as seen at the moved position. Those
        tracks are listed in self.flow_ids so the recorder writes them as
        "flow", never as FGBG or DL evidence. At most patch_flow_max_frames
        consecutive flow-only frames per track."""
        self.flow_ids = set()
        if not getattr(self, "patch_flow", False):
            return missing_ids, fgbg_associated
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        last_rows = self.__dict__.setdefault("_flow_last_rows", {})
        runs = self.__dict__.setdefault("_flow_runs", {})
        prev = self.__dict__.get("_flow_prev_gray")

        # remember where every genuinely detected track is, to flow from later
        for rows in (fgbg_associated, dl_associated):
            for det in (rows if rows is not None else []):
                last_rows[int(det[0])] = np.array(det, dtype=float)
                runs[int(det[0])] = 0

        new_rows, still_missing = [], []
        for mid in missing_ids:
            mid = int(mid)
            row = last_rows.get(mid)
            result = None
            if prev is not None and row is not None and runs.get(mid, 0) < self.patch_flow_max_frames:
                half = max(10.0, float(np.sqrt(max(row[3], 1.0))) / 2 + 8)
                result = flow_step(prev, gray, (row[1], row[2]), half, max_shift=float(self.max_interframe_travel[0]))
            if result is None:
                still_missing.append(mid)
                continue
            (nx, ny), _ = result
            moved = row.copy()
            moved[1], moved[2] = nx, ny
            last_rows[mid] = moved
            runs[mid] = runs.get(mid, 0) + 1
            new_rows.append(moved)
            self.flow_ids.add(mid)
        self._flow_prev_gray = gray
        if new_rows:
            fgbg_associated = np.vstack([fgbg_associated, new_rows]) if len(fgbg_associated) else np.array(new_rows)
        return still_missing, fgbg_associated

    def _observe_scene(self, frame, nframe, fg_detections, wind_mode) -> None:
        log = getattr(self, "scene_log", None)
        if log is None:
            return
        stab = getattr(self, "stabiliser", None)
        illum = getattr(self, "illumination", None)
        shift = float(np.hypot(*stab.last_shift)) if stab is not None else 0.0
        log.observe(nframe, frame, len(fg_detections), float(self.activity_scale), bool(wind_mode),
                    illum.last_gain if illum is not None else 1.0, shift,
                    bool(getattr(self, "dl_ran_this_frame", False)))

    def _note_dl_areas(self, dl_detections) -> None:
        """Remember the areas of recent DL detections: what a real insect
        looks like at this site, for the wind-mode size check."""
        if dl_detections is None or len(dl_detections) == 0:
            return
        history = self.__dict__.setdefault("_dl_area_history", [])
        history.extend(float(a) for a in np.asarray(dl_detections)[:, 2])
        if len(history) > 500:
            del history[:-500]

    def _wind_size_filter(self, candidates):
        """In wind mode, motion candidates whose area is far from the
        typical DL-confirmed insect (outside 0.25x-4x the median) are leaves
        and shadows, not insects, and are not allowed to start tracks.
        Needs 30 DL sightings to judge, and does nothing before that."""
        history = getattr(self, "_dl_area_history", [])
        if not getattr(self, "wind_size_check", False) or len(history) < 30 or len(candidates) == 0:
            return candidates
        median = float(np.median(history))
        arr = np.asarray(candidates)
        keep = (arr[:, 2] >= 0.25 * median) & (arr[:, 2] <= 4.0 * median)
        return arr[keep]

    def _apply_wind_hold(self, windy_now: bool) -> bool:
        """Hysteresis: after a windy frame, stay in wind mode for
        wind_hold_frames more frames (report item 12). Gusts flicker; a mode
        that flips every few frames lets foliage through in the gaps."""
        hold = int(getattr(self, "wind_hold_frames", 0) or 0)
        if windy_now:
            self._wind_hold_left = hold
            return True
        left = getattr(self, "_wind_hold_left", 0)
        if left > 0:
            self._wind_hold_left = left - 1
            return True
        return False

    def _detect_wind_mode(self, fg_detections: np.ndarray, predictions, frame_shape) -> bool:
        """
        True when this frame's FGBG blobs look like wind-blown foliage rather
        than insects: more blobs than tracked insects, AND either
          - scene-wide sway: blobs spread across a wide area of the frame, or
          - a localized clump: blobs packed far more densely into one grid
            cell than real insects (which stay comparatively spread out and
            few) would ever produce - e.g. a single rustling bush confined
            to one part of the frame, which stays scene-wide-dispersion-low.
        """
        if not self.wind_yolo_only:
            return False

        excess = len(fg_detections) - len(predictions)
        # Rolling quiet baseline (report item 12): at a site that always has a
        # few blobs of background shimmer, a fixed margin calls wind all day.
        # The 20th percentile of recent excess counts is what "calm" looks
        # like here; the margin applies on top of it.
        window = int(getattr(self, "wind_baseline_frames", 0) or 0)
        baseline = 0.0
        if window > 0:
            history = self.__dict__.setdefault("_wind_excess_history", [])
            if len(history) >= max(30, window // 10):
                baseline = float(np.percentile(history, 20))
            history.append(excess)
            if len(history) > window:
                del history[0]
        if excess <= self.wind_excess_blob_margin + max(0.0, baseline):
            return False

        frame_h, frame_w = frame_shape[0], frame_shape[1]

        dispersion = self._blob_dispersion(fg_detections, frame_h, frame_w)
        if dispersion >= self.wind_min_cell_fraction:
            return True

        max_cell_count = self._max_cell_blob_count(fg_detections, frame_h, frame_w)
        return max_cell_count >= self.wind_cluster_blob_threshold

    def _confident_fgbg_rescue(self, fgbg_associated: np.ndarray, fg_predictions: np.ndarray) -> np.ndarray:
        """
        During wind mode, YOLO gets first look at every track; this filters
        the FGBG-side rescue attempted afterwards for whatever YOLO missed
        (see run_tracker) down to only "confident" matches. A raw FGBG blob
        carries no model confidence score the way a DL detection does, so
        the stand-in used here is positional: keep a match only if it lands
        within wind_fallback_gate_scale x the track's own normal adaptive
        gate (_build_gate_vector) of where it was predicted to be. A real
        insect moves predictably frame to frame, so it stays tight to its
        prediction even when YOLO happens to miss it; a wind blob landing
        that close to an unrelated track's prediction, under a tightened
        gate, is much less likely to be a coincidence.
        """
        if len(fgbg_associated) == 0 or len(fg_predictions) == 0:
            return fgbg_associated

        base_gate = self.max_interframe_travel[1] * self.wind_fallback_gate_scale
        gate_vector = self._build_gate_vector(fg_predictions, base_gate)
        pred_by_id = {
            int(fg_predictions[i, 0]): (fg_predictions[i, 1], fg_predictions[i, 2], gate_vector[i])
            for i in range(len(fg_predictions))
        }

        kept = []
        for det in fgbg_associated:
            entry = pred_by_id.get(int(det[0]))
            if entry is None:
                continue
            px, py, gate = entry
            dist = float(np.hypot(det[1] - px, det[2] - py))
            if dist <= gate:
                kept.append(det)

        return np.array(kept) if kept else np.zeros((0, fgbg_associated.shape[1]))

    def clean_detections(self, prev_detections, current_detections, distance_thresh=3.0, area_ratio_thresh=0.25):
        """
        Removes near-duplicate detections using distance and area similarity.
        """
        prev_detections = np.asarray(prev_detections)
        current_detections = np.asarray(current_detections)

        if prev_detections.size == 0 or current_detections.size == 0:
            return current_detections

        cleaned = []
        for det in current_detections:
            x, y, area = det[:3]
            is_duplicate = False
            for px, py, parea in prev_detections[:, :3]:
                if np.hypot(x - px, y - py) <= distance_thresh:
                    if parea <= 0 or abs(area - parea) / parea <= area_ratio_thresh:
                        is_duplicate = True
                        break
            if not is_duplicate:
                cleaned.append(det)

        if not cleaned:
            return np.zeros((0, current_detections.shape[1]))

        return np.array(cleaned, dtype=float)

    def _build_gate_vector(self, predictions: np.ndarray, base_gate: float) -> np.ndarray:
        """
        Per-prediction association gate, one entry per row of *predictions*
        (same order). Never narrower than base_gate; widens with:

          - the track's own last-known speed (self.track_velocities, kept
            current by TrackingMethods.predict_next for every prediction
            method - not just Kalman), so a fast insect isn't lost the
            instant it outruns a fixed pixel threshold tuned for a typical
            one; and
          - consecutive missing frames (self.consecutive_missing), so
            predicted-position uncertainty that accumulates during an
            occlusion doesn't immediately fragment the track.

        Capped at gate_max_multiplier x base_gate so a track that has been
        missing a long time, or whose velocity estimate is noisy, can't
        grow a gate wide enough to steal a detection that plausibly belongs
        to a different, nearby track.
        """
        if len(predictions) == 0:
            return np.zeros(0)

        gates = np.empty(len(predictions))
        ceiling = base_gate * self.gate_max_multiplier
        for i in range(len(predictions)):
            pred_id = int(predictions[i, 0])
            vx, vy = self.track_velocities.get(pred_id, (0.0, 0.0))
            speed = float(np.hypot(vx, vy))
            missing_frames = min(self.consecutive_missing.get(pred_id, 0), self.gate_missing_growth_cap_frames)
            gate = base_gate + self.gate_speed_multiplier * speed + self.gate_missing_growth_px * missing_frames
            gates[i] = min(gate, ceiling)
        return gates

    def relink_missing_tracks(self,
                              unassociated_detections,
                              missing_ids,
                              predictions,
                              relink_scale=None,
                              require_species_match=False):
        unassociated_detections = np.asarray(unassociated_detections)
        predictions = np.asarray(predictions) if isinstance(predictions, list) else predictions

        if unassociated_detections.size == 0 or predictions.size == 0 or len(missing_ids) == 0:
            return np.zeros((0, self.associated_columns)), unassociated_detections, missing_ids

        missing_mask = np.isin(predictions[:, 0], missing_ids)
        missing_predictions = predictions[missing_mask]

        if missing_predictions.size == 0:
            return np.zeros((0, self.associated_columns)), unassociated_detections, missing_ids

        # relink_scale relaxes the already-adaptive gate further, on top of
        # the per-track speed/missing-frame widening - this stage is a
        # deliberate second chance for tracks the primary association pass
        # missed.
        if relink_scale is None:
            relink_scale = self._build_missing_jump_scale_vector(missing_predictions)
        else:
            relink_scale = self._resolve_thresholds(relink_scale, len(missing_predictions))
        gate_vector = self._build_gate_vector(missing_predictions, self.max_interframe_travel[0]) * relink_scale
        assignments = self.assign_by_proximity(
            detections=unassociated_detections,
            predictions=missing_predictions,
            cost_threshold=gate_vector,
        )
        if require_species_match:
            assignments = [
                (det_idx, pred_idx)
                for det_idx, pred_idx in assignments
                if self._detection_matches_prediction_species(
                    unassociated_detections[det_idx],
                    missing_predictions[pred_idx],
                )
            ]

        if not assignments:
            return np.zeros((0, self.associated_columns)), unassociated_detections, missing_ids

        relinked = np.zeros((len(assignments), self.associated_columns))
        assigned_det_indices = []
        relinked_ids = []
        for i, (det_idx, pred_idx) in enumerate(assignments):
            x, y, area, species, confidence = self.decode_detections(unassociated_detections, det_idx)
            insect_id = int(missing_predictions[pred_idx, 0])
            relinked[i, :6] = [insect_id, x, y, area, species, confidence]
            box_w, box_h = self.decode_bbox_dims(unassociated_detections, det_idx)
            if box_w is not None and box_h is not None:
                relinked[i, 6:8] = [box_w, box_h]
            assigned_det_indices.append(det_idx)
            relinked_ids.append(insect_id)

        remaining_unassociated = np.delete(unassociated_detections, assigned_det_indices, axis=0)
        remaining_missing = [mid for mid in missing_ids if mid not in relinked_ids]

        return relinked, remaining_unassociated, remaining_missing

    def rescue_missing_assignments(self,
                                   detections: np.ndarray,
                                   predictions: np.ndarray,
                                   assigned_det_indices: np.ndarray,
                                   assigned_pred_indices: np.ndarray,
                                   gate_vector: np.ndarray,
                                   rescue_scale: float | list[float] | np.ndarray,
                                   require_species_match: bool = False):
        detections = np.asarray(detections)
        predictions = np.asarray(predictions)

        if detections.size == 0 or predictions.size == 0:
            return []

        unassigned_det_mask = np.ones(len(detections), dtype=bool)
        if len(assigned_det_indices) > 0:
            unassigned_det_mask[assigned_det_indices] = False
        unassigned_det_indices = np.where(unassigned_det_mask)[0]

        missing_pred_indices = np.setdiff1d(np.arange(len(predictions)), assigned_pred_indices)
        if len(unassigned_det_indices) == 0 or len(missing_pred_indices) == 0:
            return []

        rescue_scale = self._resolve_thresholds(rescue_scale, len(predictions))
        candidates = []
        for pred_idx in missing_pred_indices:
            px, py = predictions[pred_idx, 1], predictions[pred_idx, 2]
            rescue_threshold = float(gate_vector[pred_idx]) * float(rescue_scale[pred_idx])
            for det_idx in unassigned_det_indices:
                if require_species_match and not self._detection_matches_prediction_species(
                    detections[det_idx],
                    predictions[pred_idx],
                ):
                    continue
                dx = detections[det_idx][0] - px
                dy = detections[det_idx][1] - py
                dist = float(np.hypot(dx, dy))
                if dist <= rescue_threshold:
                    candidates.append((dist, det_idx, pred_idx))

        candidates.sort(key=lambda x: x[0])
        used_det = set()
        used_pred = set()
        rescues = []
        for dist, det_idx, pred_idx in candidates:
            if det_idx in used_det or pred_idx in used_pred:
                continue
            rescues.append((det_idx, pred_idx, dist))
            used_det.add(det_idx)
            used_pred.add(pred_idx)

        return rescues

    def _normalize_missing_jump_scale_by_class(self, values):
        if values is None:
            return None
        if isinstance(values, dict):
            return {int(key): float(value) for key, value in values.items()}
        return [float(value) for value in values]

    def _missing_jump_scale_for_prediction(self, prediction) -> float:
        scale_by_class = getattr(self, "missing_jump_scale_by_class", None)
        if scale_by_class is None:
            return float(self.missing_jump_scale)

        species = self._species_from_track_id(prediction[0])
        if species is None:
            return float(self.missing_jump_scale)

        if isinstance(scale_by_class, dict):
            return float(scale_by_class.get(species, self.missing_jump_scale))
        if 0 <= species < len(scale_by_class):
            return float(scale_by_class[species])
        return float(self.missing_jump_scale)

    def _build_missing_jump_scale_vector(self, predictions) -> np.ndarray:
        predictions = np.asarray(predictions)
        if predictions.size == 0:
            return np.zeros(0)
        return np.array(
            [self._missing_jump_scale_for_prediction(prediction) for prediction in predictions],
            dtype=float,
        )

    def _detection_matches_prediction_species(self, detection: np.ndarray, prediction: np.ndarray) -> bool:
        if len(detection) <= 3:
            return True
        predicted_species = self._species_from_track_id(prediction[0])
        if predicted_species is None:
            return True
        return int(detection[3]) == predicted_species

    def _species_from_track_id(self, track_id) -> int | None:
        # Authoritative map shared by the recorder (report B2); the id's
        # first digit is only a fallback for callers that never set it.
        known = getattr(self, "track_species", None)
        if known:
            try:
                if int(track_id) in known:
                    return known[int(track_id)]
            except (TypeError, ValueError):
                pass
        try:
            digits = str(abs(int(track_id)))
        except (TypeError, ValueError):
            return None
        if not digits:
            return None
        species = int(digits[0]) - 1
        return species if species >= 0 else None



        

    def verify_new_insects(self,
                            frame: np.ndarray,
                            potential_new_insects: np.ndarray,
                            fgbg_associated_detections: np.ndarray) -> list:
          
        if fgbg_associated_detections is None:
            fgbg_associated_detections = []


        potential_new_insects = self.remove_associated_detections(potential_new_insects, fgbg_associated_detections)

        if self.secondary_verification:

            new_insects = self.DL_verify_new_insects(frame, potential_new_insects, self.secondary_verification_confidence, self.secondary_verification_imgsz)
        else:
            new_insects = potential_new_insects
    
        return new_insects
    
    
    

    def process_detections(self, fg_detections: np.ndarray, dl_detections: np.ndarray, predictions) -> tuple:
        """
        Associates detections (FG-BG or DL) with existing predictions and identifies unassociated detections.

        Args:
            fg_detections (np.ndarray): Foreground-background detections (shape: [N, 3+])
            dl_detections (np.ndarray): Deep learning detections (shape: [M, 3+])
            predictions (np.ndarray or list): Existing tracked insect predictions (shape: [P, 3+])

        Returns:
            tuple: (associated_detections, missing_detections, unassociated_detections)
        """

        # Convert predictions to NumPy array if it's a list
        predictions = np.array(predictions) if isinstance(predictions, list) else predictions

        # Determine which detection source to use
        use_dl = dl_detections is not None
        detections = dl_detections if use_dl else fg_detections
        base_gate = self.max_interframe_travel[0] if use_dl else self.max_interframe_travel[1]

        if len(detections) == 0 or len(predictions) == 0:
            return (
                np.zeros((0, self.associated_columns)),
                predictions[:, 0].tolist() if predictions.size > 0 else [],
                np.array(detections),
            )  # Ensure NumPy array

        # Per-prediction gate: base_gate widened by each track's own recent
        # speed and consecutive-missing count (see _build_gate_vector).
        gate_vector = self._build_gate_vector(predictions, base_gate)

        # Assign detections to predictions using specified assignment method
        assign_func = self.assign_by_proximity if self.assignment_method == "ABP" else self.hungarian_assignment
        assignments = assign_func(detections=detections, predictions=predictions, cost_threshold=gate_vector)
        require_species_match = use_dl and self.dl_rescue_require_species_match
        if require_species_match:
            assignments = [
                (det_idx, pred_idx)
                for det_idx, pred_idx in assignments
                if self._detection_matches_prediction_species(
                    detections[det_idx],
                    predictions[pred_idx],
                )
            ]

        # Extract assigned indices
        assigned_det_indices, assigned_pred_indices = zip(*assignments) if assignments else ([], [])

        # Convert to NumPy arrays
        assigned_det_indices = np.array(assigned_det_indices, dtype=int)
        assigned_pred_indices = np.array(assigned_pred_indices, dtype=int)

        rescue_scale_vector = self._build_missing_jump_scale_vector(predictions)
        rescues = self.rescue_missing_assignments(
            detections,
            predictions,
            assigned_det_indices,
            assigned_pred_indices,
            gate_vector,
            rescue_scale_vector,
            require_species_match=require_species_match,
        )
        if rescues:
            for det_idx, pred_idx, _dist in rescues:
                assignments.append((det_idx, pred_idx))
            assigned_det_indices = np.array([a[0] for a in assignments], dtype=int)
            assigned_pred_indices = np.array([a[1] for a in assignments], dtype=int)

        # Extract associated detections
        associated_detections = np.zeros((len(assignments), self.associated_columns))
        for i, (det_idx, pred_idx) in enumerate(assignments):
            x, y, area, species, confidence = self.decode_detections(detections, det_idx)
            associated_detections[i, :6] = [int(predictions[pred_idx, 0]), x, y, area, species, confidence]
            box_w, box_h = self.decode_bbox_dims(detections, det_idx)
            if box_w is not None and box_h is not None:
                associated_detections[i, 6:8] = [box_w, box_h]

        # Extract unassociated detections (ensure it's a NumPy array)
        unassociated_detections = np.array(np.delete(detections, assigned_det_indices, axis=0)) if len(assigned_det_indices) > 0 else np.array(detections)

        # Extract missing detections
        missing_detections = predictions[:, 0][np.setdiff1d(np.arange(len(predictions)), assigned_pred_indices)].tolist() if predictions.size > 0 else []

        if LOGGER.isEnabledFor(logging.DEBUG):
            min_dists = []
            if len(detections) > 0:
                for i in range(len(predictions)):
                    px, py = predictions[i, 1], predictions[i, 2]
                    dists = np.hypot(detections[:, 0] - px, detections[:, 1] - py)
                    min_dists.append(float(np.min(dists)))
            else:
                min_dists = [None for _ in range(len(predictions))]
            missing_debug = []
            for idx in np.setdiff1d(np.arange(len(predictions)), assigned_pred_indices):
                missing_debug.append({
                    "id": int(predictions[idx, 0]),
                    "min_dist": min_dists[idx],
                    "gate": float(gate_vector[idx]),
                })
            LOGGER.debug({
                "min_pred_to_det_dist": min_dists,
                "base_gate": base_gate,
                "gate_vector": gate_vector.tolist(),
                "rescue_scale_vector": rescue_scale_vector.tolist(),
                "rescue_threshold_vector": (gate_vector * rescue_scale_vector).tolist(),
                "rescued_pairs": [(int(predictions[p[1], 0]), float(p[2])) for p in rescues] if rescues else [],
                "missing_after_rescue": missing_debug,
            })

        # Debug Logging (guarded: .tolist() is otherwise called every frame even at INFO).
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug({
                "Associated Detections": associated_detections.tolist(),
                "Missing Detections": missing_detections,
                "Unassociated Detections": unassociated_detections.tolist() if isinstance(unassociated_detections, np.ndarray) else unassociated_detections
            })

        # Apply filtering for DL-based detections if enabled
        if self.dl_detector and use_dl:
            unassociated_detections = self.remove_associated_detections(unassociated_detections, associated_detections)

            # Filter out detections with zero confidence
            unassociated_detections = unassociated_detections[unassociated_detections[:, 4] > 0]

        return associated_detections, missing_detections, unassociated_detections



    
    
    def decode_detections(self, 
                          detections: np.ndarray, 
                          insect_num: int):
        
        _center_x = int(detections[insect_num][0])
        _center_y = int(detections[insect_num][1])
        _area = int(detections[insect_num][2])

        if len(detections[insect_num]) > 3:
            _species = detections[insect_num][3]
            _confidence = detections[insect_num][4]
        else:
            _species = 0
            _confidence = 0

        return _center_x, _center_y, _area, _species, _confidence

    def decode_bbox_dims(self, detections: np.ndarray, insect_num: int):
        if detections is None or len(detections) == 0:
            return None, None
        if len(detections[insect_num]) >= 7:
            return float(detections[insect_num][5]), float(detections[insect_num][6])
        return None, None
    

    def remove_associated_detections(self, dl_detections: np.ndarray, bs_associated_detections: np.ndarray) -> np.ndarray:
        """
        Removes overlapping DL detections that have high IoU with baseline associated detections.

        Args:
            dl_detections (np.ndarray): DL detections (shape: [N, >=3], containing x, y, area, ...).
            bs_associated_detections (np.ndarray): BS-associated detections (shape: [M, >=4], containing ID, x, y, area, ...).

        Returns:
            np.ndarray: Filtered DL detections.
        """
        if len(dl_detections) == 0 or len(bs_associated_detections) == 0:
            return dl_detections  # No processing needed if either is empty

        if getattr(self, "overlap_use_boxes", False):
            kept = self._remove_by_real_boxes(dl_detections, bs_associated_detections)
            if kept is not None:
                return kept

        # Extract only (x, y, area) from BS-associated detections
        bs_boxes = bs_associated_detections[:, 1:4]  

        # Compute IoU for all DL detections against BS-associated detections using broadcasting
        iou_matrix = np.array([
            [self.calculate_iou(bs_box[:3], dl_box[:3], self.insect_boundary_extension) for dl_box in dl_detections]
            for bs_box in bs_boxes
        ])

        # Find indices of overlapping detections
        duplicate_indices = np.unique(np.where(iou_matrix > self.iou_threshold)[1])

        # Remove duplicate detections
        filtered_detections = np.delete(dl_detections, duplicate_indices, axis=0)

        # Debugging logs
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug({
                "Total DL Detections": len(dl_detections),
                "Total BS Associated Detections": len(bs_associated_detections),
                "Duplicate Indices": duplicate_indices.tolist(),
                "Remaining Detections": len(filtered_detections)
            })

        return filtered_detections

    def _remove_by_real_boxes(self, detections: np.ndarray, associated: np.ndarray):
        """Report item 20: drop a detection only when its real box overlaps an
        already-associated box by more than max(iou_threshold, 0.2). The
        default test inflates both boxes to 2.5x an equal-area circle and
        treats any overlap as a duplicate, which also swallows a second
        insect sitting next to the first on one flower. Returns None when
        the rows carry no box sizes, so the caller falls back."""
        if detections.shape[1] < 7 or associated.shape[1] < 8:
            return None
        det_w, det_h = detections[:, 5], detections[:, 6]
        bs_w, bs_h = associated[:, 6], associated[:, 7]
        if not (np.all(det_w > 0) and np.all(det_h > 0) and np.all(bs_w > 0) and np.all(bs_h > 0)):
            return None
        threshold = max(float(self.iou_threshold), 0.2)
        keep = np.ones(len(detections), dtype=bool)
        for j, det in enumerate(detections):
            for k, bs in enumerate(associated):
                ix = max(0.0, min(det[0] + det_w[j] / 2, bs[1] + bs_w[k] / 2) - max(det[0] - det_w[j] / 2, bs[1] - bs_w[k] / 2))
                iy = max(0.0, min(det[1] + det_h[j] / 2, bs[2] + bs_h[k] / 2) - max(det[1] - det_h[j] / 2, bs[2] - bs_h[k] / 2))
                inter = ix * iy
                union = det_w[j] * det_h[j] + bs_w[k] * bs_h[k] - inter
                if union > 0 and inter / union > threshold:
                    keep[j] = False
                    break
        return detections[keep]

    def calculate_iou(self, bs_bounding_box: np.ndarray, dl_bounding_box: np.ndarray, insect_boundary_extension: float) -> float:
        """
        Computes the Intersection over Union (IoU) between two bounding boxes.

        Args:
            bs_bounding_box (np.ndarray): [x, y, area] of the baseline detection.
            dl_bounding_box (np.ndarray): [x, y, area] of the DL detection.
            insect_boundary_extension (float): Expansion factor for boundary calculations.

        Returns:
            float: IoU score between the two bounding boxes.
        """
        x1, y1, area1 = bs_bounding_box
        x2, y2, area2, *_ = dl_bounding_box  # Ensure only the first three values are used

        # Compute bounding box radius
        radius1 = np.sqrt(area1 / np.pi) * insect_boundary_extension
        radius2 = np.sqrt(area2 / np.pi) * insect_boundary_extension

        # Compute bounding box coordinates
        x1_min, y1_min, x1_max, y1_max = x1 - radius1, y1 - radius1, x1 + radius1, y1 + radius1
        x2_min, y2_min, x2_max, y2_max = x2 - radius2, y2 - radius2, x2 + radius2, y2 + radius2

        # Compute intersection
        inter_w = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
        inter_h = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
        inter_area = inter_w * inter_h

        # Compute union
        union_area = (2 * radius1) ** 2 + (2 * radius2) ** 2 - inter_area

        # Compute IoU
        iou = inter_area / union_area if union_area > 0 else 0

        # Debugging logs (guarded: argument construction is otherwise evaluated
        # on every call even when DEBUG is disabled — this runs in an O(N*M) loop).
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug({
                "BS Box": bs_bounding_box.tolist(),
                "DL Box": dl_bounding_box.tolist(),
                "Intersection Area": inter_area,
                "Union Area": union_area,
                "IoU": iou
            })

        return iou
