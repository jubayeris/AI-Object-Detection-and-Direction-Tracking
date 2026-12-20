"""YOLO object detection engine with automatic CUDA acceleration, FP16, and CPU fallback."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

try:
    from ultralytics.cfg import DEFAULT_CFG_DICT as _ULTRA_CFG

    _SUPPORTS_QUANTIZE_ARG = "quantize" in _ULTRA_CFG
except Exception:
    _SUPPORTS_QUANTIZE_ARG = False

from config import COCO_CLASSES, MODELS_DIR, DetectionConfig
from utils.performance import clear_gpu_memory, get_system_capabilities, resolve_device

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single detected object produced by the detection engine."""

    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixel coordinates
    confidence: float
    class_id: int
    class_name: str
    center: Tuple[float, float]  # (cx, cy) in pixel coordinates

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height


def _validate_model_name(model_name: str) -> str:
    """Reject path traversal or non-weights model filenames."""
    name = (model_name or "").strip()
    if not name or Path(name).name != name or "/" in name or "\\" in name or not name.endswith(".pt"):
        raise ValueError(f"Invalid YOLO model filename: {model_name!r}")
    return name


def _download_or_locate_model(model_name: str = "yolo11n.pt") -> Tuple[Path, Optional[YOLO]]:
    """Locate weights under models/ or download once and return ``(path, loaded_model)``."""
    safe_name = _validate_model_name(model_name)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = MODELS_DIR / safe_name
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path, None

    # Ultralytics downloads into cwd when given a bare filename; move cleanly into models/
    cwd_candidate = Path.cwd() / safe_name
    model = YOLO(safe_name)
    ckpt_path = getattr(model, "ckpt_path", None)
    if ckpt_path and Path(ckpt_path).exists():
        src = Path(ckpt_path)
        if src.resolve() != target_path.resolve():
            shutil.copy2(src, target_path)
            if cwd_candidate.exists() and cwd_candidate.resolve() == src.resolve():
                try:
                    cwd_candidate.unlink()
                except OSError:
                    pass
    elif cwd_candidate.exists() and cwd_candidate.resolve() != target_path.resolve():
        shutil.move(str(cwd_candidate), str(target_path))

    return (target_path if target_path.exists() else Path(safe_name)), model


def ensure_model_downloaded(model_name: str = "yolo11n.pt") -> Path:
    """Ensure the requested YOLO weights file exists locally under models/ for offline use."""
    path, _ = _download_or_locate_model(model_name)
    return path


class ObjectDetector:
    """Lightweight YOLO object detector optimized for NVIDIA RTX 4050 (6GB VRAM) with CPU fallback."""

    def __init__(self, config: Optional[DetectionConfig] = None) -> None:
        self.config = config or DetectionConfig()
        self.capabilities = get_system_capabilities()
        self.device: str = resolve_device(self.config.device_preference)
        self.use_fp16: bool = self._can_use_fp16(self.device, self.config.use_fp16)
        self.model: Optional[YOLO] = None
        self.model_path: Path = self.config.model_path
        self._class_names: dict[int, str] = dict(COCO_CLASSES)
        self._fallback_triggered: bool = False

        self._load_model()

    def _can_use_fp16(self, device: str, requested: bool) -> bool:
        return bool(requested and device.startswith("cuda") and self.capabilities.fp16_supported)

    def _load_model(self) -> None:
        """Load YOLO weights from models/ (downloading once if absent) and warm up the runtime."""
        resolved_path, preloaded = _download_or_locate_model(self.config.model_name)
        self.model_path = resolved_path

        try:
            self.model = preloaded if preloaded is not None else YOLO(str(resolved_path))
            self.model.to(self.device)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            logger.warning("Failed to initialize YOLO on %s (%s). Falling back to CPU.", self.device, exc)
            clear_gpu_memory()
            self.device = "cpu"
            self.use_fp16 = False
            self._fallback_triggered = True
            self.model = YOLO(str(resolved_path))
            self.model.to("cpu")

        if hasattr(self.model, "names") and isinstance(self.model.names, dict):
            self._class_names = {int(k): str(v) for k, v in self.model.names.items()}

        self._warmup()

    def _precision_kwargs(self, use_fp16: bool) -> dict:
        """Build version-compatible FP16 keyword arguments for Ultralytics predict()."""
        if _SUPPORTS_QUANTIZE_ARG:
            return {"quantize": "fp16" if use_fp16 else None}
        return {"half": use_fp16}

    def _warmup(self) -> None:
        """Run one lightweight dummy pass to initialize CUDA kernels and avoid first-frame lag."""
        if self.model is None:
            return
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        try:
            with torch.inference_mode():
                self.model.predict(
                    source=dummy,
                    imgsz=min(self.config.image_size, 320),
                    conf=0.9,
                    device=self.device,
                    verbose=False,
                    **self._precision_kwargs(self.use_fp16),
                )
        except torch.cuda.OutOfMemoryError:
            self._switch_to_cpu("CUDA out of memory during model warmup.")
        except Exception as exc:
            logger.debug("Warmup warning: %s", exc)

    def _switch_to_cpu(self, reason: str) -> None:
        """Safely migrate the detector from GPU to CPU if VRAM is exhausted."""
        logger.warning("%s Switching detector to CPU fallback.", reason)
        clear_gpu_memory()
        self.device = "cpu"
        self.use_fp16 = False
        self._fallback_triggered = True
        if self.model is not None:
            self.model.to("cpu")

    def update_config(self, config: DetectionConfig) -> None:
        """Apply updated detection parameters; reload model only when model/device changes."""
        needs_reload = (
            config.model_name != self.config.model_name
            or resolve_device(config.device_preference) != self.device
        )
        self.config = config
        if needs_reload:
            clear_gpu_memory()
            self.device = resolve_device(config.device_preference)
            self.use_fp16 = self._can_use_fp16(self.device, config.use_fp16)
            self._fallback_triggered = False
            self._load_model()
        else:
            new_fp16 = self._can_use_fp16(self.device, config.use_fp16)
            if new_fp16 != self.use_fp16:
                self.use_fp16 = new_fp16
                self._warmup()

    @property
    def device_label(self) -> str:
        """Human-readable label describing the active inference device."""
        if self.device.startswith("cuda"):
            precision = "FP16" if self.use_fp16 else "FP32"
            return f"GPU: {self.capabilities.cuda_device_name} ({precision})"
        return "CPU (Fallback)" if self._fallback_triggered else "CPU"

    def detect(
        self,
        frame: np.ndarray,
        conf_override: Optional[float] = None,
    ) -> List[Detection]:
        """Run YOLO inference on a BGR frame and return structured Detection objects.

        Note: ByteTrack uses both high-confidence and low-confidence detections. Callers
        can pass a lower `conf_override` (e.g. `track_low_thresh`) so the tracker can recover
        occluded objects cleanly without cluttering final high-confidence outputs.
        """
        if self.model is None or frame is None or frame.size == 0:
            return []

        conf = float(conf_override) if conf_override is not None else float(self.config.confidence)
        class_ids = self.config.selected_class_ids

        try:
            with torch.inference_mode():
                results = self.model.predict(
                    source=frame,
                    imgsz=self.config.image_size,
                    conf=conf,
                    iou=self.config.iou_threshold,
                    classes=class_ids,
                    max_det=self.config.max_detections,
                    device=self.device,
                    verbose=False,
                    **self._precision_kwargs(self.use_fp16),
                )
        except torch.cuda.OutOfMemoryError:
            self._switch_to_cpu("CUDA out of memory during inference.")
            with torch.inference_mode():
                results = self.model.predict(
                    source=frame,
                    imgsz=self.config.image_size,
                    conf=conf,
                    iou=self.config.iou_threshold,
                    classes=class_ids,
                    max_det=self.config.max_detections,
                    device="cpu",
                    verbose=False,
                    **self._precision_kwargs(False),
                )

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)

        detections: List[Detection] = []
        for coords, score, cls_id in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            name = self._class_names.get(int(cls_id), f"class_{cls_id}")
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(score),
                    class_id=int(cls_id),
                    class_name=name,
                    center=(cx, cy),
                )
            )
        return detections

    def release(self) -> None:
        """Release model references and free GPU VRAM."""
        self.model = None
        clear_gpu_memory()
