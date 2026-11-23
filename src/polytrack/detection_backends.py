"""
detection_backends.py
=====================
One detector interface over the two object-detection architectures
Polytrack can run: Ultralytics YOLO (YOLOv8 through YOLO26) and RF-DETR
(Roboflow's real-time DETR).

Everything downstream of detection - association, tracking, recording -
only ever sees a plain ``(N, 6)`` float array of
``[xmin, ymin, xmax, ymax, class_id, confidence]`` rows in source-frame
pixels, so swapping architectures is a config change rather than a code
change.  ``insect_tracker.DL_Detector`` and
``flower_tracker.DL_Flower_Detector`` both build their detector through
:func:`load_detector` and never import ultralytics or rfdetr themselves.

Architecture selection
----------------------
``architecture: auto`` (the default) infers the backend from the weights
file extension - ``.onnx``/``.engine``/``.torchscript``/``.mlpackage`` are
always Ultralytics, ``.pth`` is always RF-DETR. ``.pt`` is ambiguous in
practice (RF-DETR's own trainer writes ``.pth``, but a renamed/exported
RF-DETR checkpoint saved as ``.pt`` is common) and is disambiguated by
peeking at the checkpoint's contents - see :func:`_sniff_pt_checkpoint` -
rather than assumed to be YOLO, which previously sent a ``.pt`` RF-DETR
checkpoint into ``ultralytics.YOLO()`` and failed with an opaque
``'collections.OrderedDict' object has no attribute 'float'``. Set
``architecture`` explicitly to ``yolo`` or ``rfdetr`` to skip the guess
entirely.

RF-DETR variant selection
-------------------------
RF-DETR loads via ``rfdetr.RFDETR.from_checkpoint``, which infers the
model size (Nano/Small/Medium/Base/Large) from metadata the checkpoint
carries - fine for anything saved through RF-DETR's own training/export
path. A checkpoint assembled some other way (e.g. a bare
``{"model": state_dict, "args": {...}}`` with no ``model_name`` and no
usable ``pretrain_weights``/filename hint) can't be inferred that way and
``from_checkpoint`` raises "Could not infer model class...". Set
``variant`` (``nano``/``small``/``medium``/``base``/``large``, matching
whatever size the checkpoint was actually trained as) to skip inference
entirely and construct that class directly. Ignored by the Ultralytics
backend, and ignored on RF-DETR too when the checkpoint's own metadata is
already sufficient.

Behavioural differences worth knowing
-------------------------------------
* **NMS.** RF-DETR is set-prediction based and does no NMS, so the
  ``iou_threshold`` config value is ignored on that backend (it is still
  used by the flower detector's own same-class box merging, which happens
  after detection and is architecture-independent).
* **Inference resolution.** RF-DETR requires the inference resolution to
  be divisible by ``patch_size * num_windows`` (32 for the Nano/Small/
  Medium/Large variants, 56 for Base).  A configured ``image_size`` that
  isn't is snapped to the nearest valid multiple, once, with a warning -
  rather than failing mid-video.
* **Class filtering.** Ultralytics filters classes inside ``predict``;
  RF-DETR has no such argument, so this module filters its output.  A
  fine-tuned RF-DETR checkpoint emits 0-based contiguous class ids, the
  same convention as a custom YOLO model, so ``classes:`` in the config
  means the same thing on both backends.
* **FP16.** Ultralytics takes ``half=True`` per call.  RF-DETR casts once
  at load time via ``optimize_for_inference(dtype=float16)``; both are
  CUDA-only and are ignored elsewhere.
* **Class id offset.** Some RF-DETR checkpoints - notably ones trained
  from a Roboflow-exported COCO dataset - come out with their real class(es)
  shifted up by one: a single-class checkpoint's detections all carry
  ``class_id=1`` (the slot RF-DETR's own postprocessing treats as
  "no object"/background), rather than the 0-based ``class_id=0`` a
  ``classes:`` filter of ``[0]`` expects. This isn't a bug in this module -
  it's a property of how the checkpoint was trained - so it can't be
  auto-detected reliably. ``class_id_offset`` (RF-DETR only; a signed int,
  default 0) is subtracted from every raw class id before the ``classes``
  filter is applied; set it to ``1`` for a checkpoint exhibiting this
  symptom (every high-confidence detection lands one class id above what
  ``classes:`` lists). Ignored by the Ultralytics backend, which has no
  such shift.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

LOGGER = logging.getLogger()

BACKEND_AUTO = "auto"
BACKEND_YOLO = "yolo"
BACKEND_RFDETR = "rfdetr"

SUPPORTED_ARCHITECTURES: tuple[str, ...] = (BACKEND_AUTO, BACKEND_YOLO, BACKEND_RFDETR)

# Weight-file extensions each backend can load. Used by resolve_backend()
# when architecture is "auto".
YOLO_SUFFIXES = (".pt", ".onnx", ".engine", ".torchscript", ".mlpackage", ".mlmodel")
RFDETR_SUFFIXES = (".pth",)

# Fallback for RF-DETR's resolution divisibility rule when a checkpoint's
# model config doesn't expose patch_size/num_windows. 32 = 16 * 2, which
# holds for every RF-DETR variant except Base (14 * 4 = 56); the real
# values are read off the loaded model whenever they are available.
_RFDETR_DEFAULT_DIVISOR = 32

_mps_fallback_warned = False


def _enable_mps_fallback_if_needed(device: str) -> None:
    """
    RF-DETR's own preprocessing resizes frames with antialiased bilinear
    interpolation (``aten::_upsample_bilinear2d_aa``), which has no MPS
    kernel in current PyTorch - it raises ``NotImplementedError`` on every
    predict() call on Apple Silicon rather than just failing once at load.
    ``PYTORCH_ENABLE_MPS_FALLBACK=1`` is PyTorch's own documented escape
    hatch: it lets *only* ops missing an MPS kernel fall back to CPU,
    leaving everything else on the GPU. Setting it here (once, before the
    first RF-DETR model on an MPS device is constructed) means an
    ``insect_tracking``/``flower_tracking`` device of "mps" (or "auto"
    resolving to it) works out of the box instead of requiring the user to
    export the variable before launching Polytrack. A no-op for cuda/cpu,
    and for a process that already set the variable itself.
    """
    global _mps_fallback_warned
    if not str(device).startswith("mps"):
        return
    already_set = "PYTORCH_ENABLE_MPS_FALLBACK" in os.environ
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if not already_set and not _mps_fallback_warned:
        _mps_fallback_warned = True
        LOGGER.info(
            "RF-DETR on MPS: enabled PYTORCH_ENABLE_MPS_FALLBACK so ops without an "
            "MPS kernel (e.g. antialiased resize) fall back to CPU instead of failing."
        )

_EMPTY_DETECTIONS = np.zeros((0, 6), dtype=float)


class UnsupportedArchitectureError(ValueError):
    """Raised when an architecture name is unknown, or "auto" cannot guess."""


def normalize_architecture(architecture: str | None) -> str:
    """Lower-case/validate an ``architecture`` config value ("auto" if unset)."""
    if architecture is None:
        return BACKEND_AUTO
    name = str(architecture).strip().lower()
    if not name:
        return BACKEND_AUTO
    # Tolerate the spellings people actually type in a YAML file.
    aliases = {
        "ultralytics": BACKEND_YOLO,
        "yolov8": BACKEND_YOLO,
        "yolo26": BACKEND_YOLO,
        "rf-detr": BACKEND_RFDETR,
        "rf_detr": BACKEND_RFDETR,
        "detr": BACKEND_RFDETR,
    }
    name = aliases.get(name, name)
    if name not in SUPPORTED_ARCHITECTURES:
        raise UnsupportedArchitectureError(
            f"unknown detector architecture {architecture!r}; expected one of "
            f"{', '.join(SUPPORTED_ARCHITECTURES)}"
        )
    return name


@lru_cache(maxsize=32)
def _sniff_pt_checkpoint(model_path: str) -> str | None:
    """
    Disambiguate a ``.pt`` file by peeking at its contents.

    ``.pt`` is not a reliable signal on its own: RF-DETR's own trainer
    writes ``.pth``, but users routinely save/rename a fine-tuned RF-DETR
    checkpoint to ``.pt`` (it's the generic PyTorch extension), which would
    otherwise silently be treated as a YOLO checkpoint - handing a raw RF-DETR
    state dict to ``ultralytics.YOLO()`` fails deep inside ultralytics with
    an opaque ``'collections.OrderedDict' object has no attribute 'float'``
    rather than a message pointing at the actual cause.

    Every RF-DETR checkpoint format ``rfdetr.RFDETR.from_checkpoint`` accepts
    (legacy ``engine.py`` and PTL-trained) carries a top-level ``"args"``
    entry alongside its weights (``"model"`` or ``"state_dict"``); an
    Ultralytics checkpoint instead stores the actual ``nn.Module`` under
    ``"model"`` (or ``"ema"``), never a bare weights mapping. Returns None
    (letting the caller fall back to the extension-only guess) when the
    file can't be read or matches neither shape - a real YOLO checkpoint
    should never reach that fallback in practice.

    Cached per path for the process lifetime: this reads and unpickles the
    whole checkpoint once (the same cost `resolve_backend`'s caller is about
    to pay anyway to actually load the model), and both `validate_config`
    and `load_detector` call this for the same path during one run.
    """
    try:
        import torch
        # weights_only=False: RF-DETR checkpoints embed argparse.Namespace/
        # dict metadata that weights_only=True cannot deserialise (see
        # rfdetr.detr.RFDETR.from_checkpoint's own use of this same flag).
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    except Exception:
        return None

    if not isinstance(checkpoint, dict):
        return None
    if "args" in checkpoint and ("model" in checkpoint or "state_dict" in checkpoint):
        return BACKEND_RFDETR
    model_obj = checkpoint.get("model")
    if model_obj is not None and not isinstance(model_obj, dict):
        return BACKEND_YOLO
    return None


def resolve_backend(architecture: str | None, model_path: str | None) -> str:
    """
    Return the concrete backend ("yolo" or "rfdetr") for a model path.

    An explicit architecture always wins. "auto" infers from the weights
    file extension - unambiguous for every extension except ``.pt``, which
    both backends' users write in practice; that case is disambiguated by
    peeking at the checkpoint's contents (see _sniff_pt_checkpoint), falling
    back to "yolo" only when the file can't be read or sniffed. Raises
    UnsupportedArchitectureError when the extension belongs to neither
    backend, so the user is told to set ``architecture`` explicitly rather
    than being handed an ultralytics/rfdetr stack trace.
    """
    name = normalize_architecture(architecture)
    if name != BACKEND_AUTO:
        return name

    suffix = Path(str(model_path or "")).suffix.lower()
    if suffix in RFDETR_SUFFIXES:
        return BACKEND_RFDETR
    if suffix in YOLO_SUFFIXES:
        # Only sniff a .pt that actually exists - besides being pointless
        # against a path that isn't there yet, this also keeps a merely
        # exploratory resolve_backend("auto", "model.pt") call (a config
        # preview, a placeholder path) from paying for a real `import torch`.
        if suffix == ".pt" and model_path and Path(model_path).is_file():
            sniffed = _sniff_pt_checkpoint(str(model_path))
            if sniffed is not None:
                return sniffed
        return BACKEND_YOLO
    raise UnsupportedArchitectureError(
        f"cannot infer the detector architecture from {model_path!r} "
        f"(extension {suffix or 'none'!r}). Set architecture to "
        f"'{BACKEND_YOLO}' or '{BACKEND_RFDETR}' explicitly."
    )


def parse_image_size(image_size) -> tuple[int, int | None] | None:
    """Detector input size from config: (long_side, None) for one number, or
    (width, height) for two; None when unset.

    One number - written `image_size: 1280` or `[1280]` - means "resize so the
    longer side is this and keep the picture's shape". Two numbers - `[1280,
    736]` - fix the width and height. Before v6.0 a single number was
    silently ignored and the model fell back to its own default size, which
    on a model trained at 1280 means every frame was detected at 640.
    """
    if image_size is None or isinstance(image_size, bool):
        return None
    if isinstance(image_size, (int, float, str)):
        values = [image_size]
    else:
        values = [v for v in image_size if v is not None]
    try:
        numbers = [int(float(v)) for v in values]
    except (TypeError, ValueError):
        raise ValueError(f"image_size must be one number or [width, height], got {image_size!r}")
    if not numbers:
        return None
    if any(n < 32 for n in numbers[:2]):
        raise ValueError(f"image_size values must be at least 32 pixels, got {image_size!r}")
    return (numbers[0], None) if len(numbers) == 1 else (numbers[0], numbers[1])


class DetectionBackend:
    """
    Common interface implemented by every backend.

    Subclasses return detections as ``(N, 6)`` float arrays of
    ``[xmin, ymin, xmax, ymax, class_id, confidence]`` in the pixel
    coordinates of the frame that was passed in.
    """

    #: Backend name, one of BACKEND_YOLO / BACKEND_RFDETR.
    name: str = ""

    def predict(self,
                frame: np.ndarray,
                confidence: float,
                classes: list | None = None,
                image_size: list | tuple | None = None,
                iou_threshold: float | None = None,
                augment: bool = False) -> np.ndarray:
        raise NotImplementedError

    def predict_batch(self,
                      frames: list,
                      confidence: float,
                      classes: list | None = None,
                      image_size: list | tuple | None = None,
                      iou_threshold: float | None = None,
                      augment: bool = False) -> list[np.ndarray]:
        """One ``(N, 6)`` array per input image, same as calling ``predict``
        on each. Backends that can run a batch in one forward pass override
        this; the default simply loops."""
        return [self.predict(f, confidence, classes=classes, image_size=image_size,
                             iou_threshold=iou_threshold, augment=augment) for f in frames]


class UltralyticsBackend(DetectionBackend):
    """Ultralytics YOLO (v8 - 26). Thin wrapper preserving the original call."""

    name = BACKEND_YOLO
    _supports_quantize = False
    #: Cleared the first time a batched call fails (for example a TensorRT
    #: engine or ONNX export built for batch size 1); from then on
    #: predict_batch runs the images one at a time.
    _batch_ok = True

    def __init__(self, model_path: str, device: str, use_fp16: bool = False) -> None:
        from ultralytics import YOLO

        self.device = device
        self.model = YOLO(model_path)
        self.model.to(device)
        # Ultralytics only honours half precision on CUDA; asking for it on
        # CPU/MPS raises rather than silently falling back.
        self.use_fp16 = bool(use_fp16) and str(device).startswith("cuda")
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT
            self._supports_quantize = "quantize" in DEFAULT_CFG_DICT
        except Exception:
            self._supports_quantize = False

    def _call_kwargs(self, source, confidence, classes, image_size, iou_threshold, augment) -> dict:
        kwargs = {
            "source": source,
            "conf": confidence,
            "show": False,
            "verbose": False,
            "save": False,
            "device": self.device,
        }
        # Newer Ultralytics replaced the ``half`` flag with ``quantize`` (16 =
        # FP16) and warns on every call if ``half`` is passed; older releases
        # reject ``quantize``.
        if self._supports_quantize:
            if self.use_fp16:
                kwargs["quantize"] = 16
        else:
            kwargs["half"] = self.use_fp16
        if classes is not None:
            kwargs["classes"] = classes
        if iou_threshold is not None:
            kwargs["iou"] = iou_threshold
        size = parse_image_size(image_size)
        if size is not None:
            # Two numbers: config stores [width, height]; Ultralytics expects
            # (height, width). One number: Ultralytics takes it as the long
            # side and keeps the picture's shape.
            kwargs["imgsz"] = size[0] if size[1] is None else (size[1], size[0])
        if augment:
            kwargs["augment"] = True
        return kwargs

    def predict(self,
                frame: np.ndarray,
                confidence: float,
                classes: list | None = None,
                image_size: list | tuple | None = None,
                iou_threshold: float | None = None,
                augment: bool = False) -> np.ndarray:
        results = self.model.predict(**self._call_kwargs(
            frame, confidence, classes, image_size, iou_threshold, augment))
        return _decode_ultralytics_results(results)

    def predict_batch(self,
                      frames: list,
                      confidence: float,
                      classes: list | None = None,
                      image_size: list | tuple | None = None,
                      iou_threshold: float | None = None,
                      augment: bool = False) -> list[np.ndarray]:
        """All images in one forward pass. The boxes match one call per image
        to within float rounding (confidences differ by under 1e-4); on the
        site A test clip every track, position and verified flag was identical.
        Falls back to one call per image, permanently for this backend, if the
        batched call raises."""
        frames = list(frames)
        if len(frames) <= 1 or not self._batch_ok:
            return DetectionBackend.predict_batch(self, frames, confidence, classes, image_size,
                                                  iou_threshold, augment)
        try:
            results = self.model.predict(**self._call_kwargs(
                frames, confidence, classes, image_size, iou_threshold, augment))
            if len(results) != len(frames):
                raise RuntimeError(f"batched call returned {len(results)} results for {len(frames)} images")
            return [_decode_ultralytics_results([r]) for r in results]
        except Exception as exc:
            self._batch_ok = False
            LOGGER.warning(f"Batched detection failed ({type(exc).__name__}: {exc}); "
                           "running images one at a time from now on.")
            return DetectionBackend.predict_batch(self, frames, confidence, classes, image_size,
                                                  iou_threshold, augment)


class RFDETRBackend(DetectionBackend):
    """
    RF-DETR (Roboflow), loaded from a training checkpoint.

    ``rfdetr.RFDETR.from_checkpoint`` infers the variant (Nano / Small /
    Medium / Base / Large) from metadata the checkpoint carries - a
    ``model_name`` key, or a recognisable ``pretrain_weights``/filename
    hint - so a single ``architecture: rfdetr`` covers all of them in the
    common case, no per-variant config needed. Some checkpoints (e.g. one
    manually re-saved as ``{"model": state_dict, "args": {...}}`` outside
    RF-DETR's own training/export path) carry none of that, and inference
    fails with "Could not infer model class...". When ``variant`` is given
    explicitly, that inference is skipped entirely: the named variant class
    is constructed directly and the checkpoint loaded into it via RF-DETR's
    own ``pretrain_weights`` constructor path (the same mechanism
    ``from_checkpoint`` itself delegates to once the class is known).
    """

    name = BACKEND_RFDETR

    #: Config-facing variant name -> the concrete rfdetr.RFDETR<Variant> class name.
    VARIANT_CLASSES: dict[str, str] = {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall",
        "medium": "RFDETRMedium",
        "base": "RFDETRBase",
        "large": "RFDETRLarge",
    }

    def __init__(self,
                 model_path: str,
                 device: str,
                 use_fp16: bool = False,
                 optimize_for_inference: bool = False,
                 variant: str | None = None,
                 class_id_offset: int = 0) -> None:
        self.device = device
        _enable_mps_fallback_if_needed(device)
        self.model = self._load_model(model_path, device, variant)
        self._resolution_divisor = self._infer_resolution_divisor()
        self._warned_shapes: set = set()
        self._warned_iou = False
        self._class_id_offset = int(class_id_offset)

        self.use_fp16 = bool(use_fp16) and str(device).startswith("cuda")
        self._optimize = bool(optimize_for_inference)
        self._optimized_shape: tuple[int, int] | None = None

    # ---- model loading ----
    def _load_model(self, model_path: str, device: str, variant: str | None):
        if variant:
            return self._construct_variant(variant, model_path, device)

        from rfdetr import from_checkpoint

        try:
            return from_checkpoint(model_path, device=device)
        except ValueError as exc:
            if "Could not infer model class" not in str(exc):
                raise
            raise UnsupportedArchitectureError(
                f"RF-DETR could not determine the model size (Nano/Small/Medium/Base/Large) "
                f"from {model_path!r}'s own metadata - it has no model_name or usable "
                f"pretrain_weights/filename hint recorded in it. Set the 'variant' config "
                f"field for this detector to whichever size you trained "
                f"({', '.join(self.VARIANT_CLASSES)}) to load it directly. "
                f"Original error: {exc}"
            ) from exc

    def _construct_variant(self, variant: str, model_path: str, device: str):
        import rfdetr

        key = str(variant).strip().lower()
        class_name = self.VARIANT_CLASSES.get(key)
        if class_name is None:
            raise UnsupportedArchitectureError(
                f"unknown RF-DETR variant {variant!r}; expected one of "
                f"{', '.join(self.VARIANT_CLASSES)}"
            )
        variant_cls = getattr(rfdetr, class_name)
        # pretrain_weights is RF-DETR's own mechanism for loading a checkpoint's
        # weights into a freshly-constructed model of a known class - the same
        # path from_checkpoint() takes internally once it has resolved the
        # class; going straight here just skips that (failed) resolution step.
        return variant_cls(pretrain_weights=model_path, device=device)

    # ---- resolution handling ----
    def _infer_resolution_divisor(self) -> int:
        model_config = getattr(self.model, "model_config", None)
        patch_size = getattr(model_config, "patch_size", None)
        num_windows = getattr(model_config, "num_windows", None)
        if patch_size and num_windows:
            return int(patch_size) * int(num_windows)
        return _RFDETR_DEFAULT_DIVISOR

    def _snap(self, value: int) -> int:
        """Round an inference dimension to the nearest valid multiple."""
        divisor = self._resolution_divisor
        snapped = int(round(float(value) / divisor)) * divisor
        return max(divisor, snapped)

    def _resolve_shape(self, image_size: list | tuple | None) -> tuple[int, int] | None:
        """
        Turn a config ``image_size`` ([width, height]) into the ``(height,
        width)`` tuple RF-DETR's predict() expects, or None to use the
        checkpoint's own native resolution.
        """
        size = parse_image_size(image_size)
        if size is None:
            return None
        # RF-DETR wants a fixed shape. One number gives a square of that
        # side: the long side is what was asked for, and letterboxing is
        # not something this backend does for you.
        width, height = size[0], (size[1] if size[1] is not None else size[0])
        shape = (self._snap(height), self._snap(width))
        if shape != (height, width) and (width, height) not in self._warned_shapes:
            self._warned_shapes.add((width, height))
            LOGGER.warning(
                f"RF-DETR inference size {width}x{height} is not divisible by "
                f"{self._resolution_divisor}; using {shape[1]}x{shape[0]} instead."
            )
        return shape

    def _maybe_optimize(self, shape: tuple[int, int] | None) -> None:
        """
        Apply RF-DETR's one-off inference optimisation, on the first
        predict() call - by then the inference shape is known, which
        optimize_for_inference() needs to trace against.

        Skipped for a non-square shape: the traced model is compiled for a
        single square resolution and predict() would then raise a
        resolution-mismatch error on every frame.
        """
        if self._optimized_shape is not None:
            return
        if not (self._optimize or self.use_fp16):
            self._optimized_shape = shape or (0, 0)
            return
        if shape is not None and shape[0] != shape[1]:
            LOGGER.warning(
                "RF-DETR inference optimisation skipped: it only supports a square "
                f"inference size, but this detector runs at {shape[1]}x{shape[0]}."
            )
            self._optimized_shape = shape
            return

        try:
            if shape is not None:
                # optimize_for_inference() traces at the model's current
                # resolution, so it has to agree with the shape predict()
                # will pass or every call fails the mismatch check.
                self.model.model.resolution = shape[0]
            dtype = "float16" if self.use_fp16 else "float32"
            self.model.optimize_for_inference(compile=bool(self._optimize), dtype=dtype)
            LOGGER.info(
                f"RF-DETR optimised for inference (compile={bool(self._optimize)}, dtype={dtype})."
            )
        except Exception as exc:  # optimisation is a speed-up, never a requirement
            LOGGER.warning(f"RF-DETR inference optimisation failed, running unoptimised: {exc}")
        self._optimized_shape = shape or (0, 0)

    # ---- inference ----
    def predict(self,
                frame: np.ndarray,
                confidence: float,
                classes: list | None = None,
                image_size: list | tuple | None = None,
                iou_threshold: float | None = None,
                augment: bool = False) -> np.ndarray:
        if iou_threshold is not None and not self._warned_iou:
            self._warned_iou = True
            LOGGER.debug(
                "RF-DETR performs set prediction and runs no NMS; the configured "
                "iou_threshold is not used by this backend."
            )

        shape = self._resolve_shape(image_size)
        self._maybe_optimize(shape)

        # OpenCV hands us BGR; RF-DETR expects RGB, and normalises uint8 itself.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.ndim == 3 else frame

        detections = self.model.predict(
            rgb,
            threshold=float(confidence),
            shape=shape,
            include_source_image=False,
        )
        return _decode_rfdetr_detections(detections, classes, self._class_id_offset)


def _decode_ultralytics_results(results) -> np.ndarray:
    """Ultralytics Results -> (N, 6) [xmin, ymin, xmax, ymax, class, conf]."""
    if not len(results):
        return _EMPTY_DETECTIONS.copy()

    boxes_cpu = results[0].boxes.cpu()
    classes = boxes_cpu.cls
    conf = boxes_cpu.conf
    boxes = boxes_cpu.xyxy

    detections = np.zeros((len(classes), 6))
    detections[:, 0] = boxes[:, 0]
    detections[:, 1] = boxes[:, 1]
    detections[:, 2] = boxes[:, 2]
    detections[:, 3] = boxes[:, 3]
    detections[:, 4] = classes
    detections[:, 5] = conf

    return detections


def _decode_rfdetr_detections(detections, classes: list | None, class_id_offset: int = 0) -> np.ndarray:
    """
    supervision Detections -> (N, 6) [xmin, ymin, xmax, ymax, class, conf].

    RF-DETR has no ``classes=`` predict argument, so the class filter that
    Ultralytics applies internally is applied here instead. ``class_id_offset``
    is subtracted from every raw class id first - see RFDETRBackend's
    docstring / the "Class id offset" section of this module's docstring for
    why a checkpoint might need this.
    """
    xyxy = getattr(detections, "xyxy", None)
    if xyxy is None or len(xyxy) == 0:
        return _EMPTY_DETECTIONS.copy()

    xyxy = np.asarray(xyxy, dtype=float)
    class_id = getattr(detections, "class_id", None)
    confidence = getattr(detections, "confidence", None)

    class_id = (np.zeros(len(xyxy)) if class_id is None
                else np.asarray(class_id, dtype=float))
    confidence = (np.ones(len(xyxy)) if confidence is None
                  else np.asarray(confidence, dtype=float))
    if class_id_offset:
        class_id = class_id - class_id_offset

    decoded = np.zeros((len(xyxy), 6))
    decoded[:, 0:4] = xyxy
    decoded[:, 4] = class_id
    decoded[:, 5] = confidence

    if classes is not None:
        wanted = {int(c) for c in classes}
        keep = np.array([int(c) in wanted for c in decoded[:, 4]], dtype=bool)
        decoded = decoded[keep]

    return decoded


def load_detector(model_path: str,
                  device: str,
                  architecture: str | None = BACKEND_AUTO,
                  use_fp16: bool = False,
                  optimize_for_inference: bool = False,
                  variant: str | None = None,
                  class_id_offset: int = 0,
                  role: str = "detector") -> DetectionBackend:
    """
    Build the backend for one configured model.

    Args:
        model_path: Path to the weights file.
        device: Torch device string ("cuda:0", "mps", "cpu").
        architecture: "auto" (infer from extension), "yolo", or "rfdetr".
        use_fp16: Half-precision inference; CUDA-only on both backends.
        optimize_for_inference: RF-DETR only - trace/compile the model once
            at load for faster inference. Ignored by the Ultralytics backend.
        variant: RF-DETR only - nano/small/medium/base/large, needed only
            when this checkpoint's own metadata doesn't already say (see
            RFDETRBackend's docstring). Ignored by the Ultralytics backend.
        class_id_offset: RF-DETR only - see this module's docstring ("Class
            id offset"). Ignored by the Ultralytics backend.
        role: Human-readable name for this detector, used in the log line.
    """
    backend = resolve_backend(architecture, model_path)
    LOGGER.info(f"Loading {role} ({backend}): {model_path}")

    if backend == BACKEND_RFDETR:
        return RFDETRBackend(
            model_path,
            device=device,
            use_fp16=use_fp16,
            optimize_for_inference=optimize_for_inference,
            variant=variant,
            class_id_offset=class_id_offset,
        )
    return UltralyticsBackend(model_path, device=device, use_fp16=use_fp16)
