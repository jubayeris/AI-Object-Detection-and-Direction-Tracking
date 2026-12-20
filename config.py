"""Centralized configuration management for the AI Object Detection & Direction Tracking System."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLE_VIDEOS_DIR = PROJECT_ROOT / "sample_videos"
ASSETS_DIR = PROJECT_ROOT / "assets"

# Complete 80-class COCO label dictionary (Ultralytics YOLO standard order)
COCO_CLASSES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}

COCO_NAME_TO_ID: Dict[str, int] = {name: idx for idx, name in COCO_CLASSES.items()}

CATEGORY_PRESETS: Dict[str, List[str]] = {
    "People & Vehicles (Recommended)": [
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
        "traffic light",
        "stop sign",
    ],
    "Vehicles Only": ["bicycle", "car", "motorcycle", "bus", "train", "truck"],
    "People Only": ["person"],
    "Traffic & Urban": [
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
        "traffic light",
        "fire hydrant",
        "stop sign",
        "parking meter",
        "bench",
    ],
    "All COCO Classes (80)": list(COCO_CLASSES.values()),
}

PERSON_CLASSES = frozenset({"person"})
VEHICLE_CLASSES = frozenset(
    {"bicycle", "car", "motorcycle", "bus", "train", "truck", "boat", "airplane"}
)
TRAFFIC_CLASSES = frozenset(
    {"traffic light", "fire hydrant", "stop sign", "parking meter", "bench"}
)

AVAILABLE_MODELS: Dict[str, str] = {
    "yolo11n.pt": "YOLO11 Nano (Fastest, ~5.4 MB — Best for RTX 4050 real-time)",
    "yolov8n.pt": "YOLOv8 Nano (Lightweight classic, ~6.2 MB)",
    "yolo11s.pt": "YOLO11 Small (Higher accuracy, ~18.4 MB)",
    "yolov8s.pt": "YOLOv8 Small (Balanced accuracy/speed, ~21.5 MB)",
}

SUPPORTED_IMAGE_SIZES: Tuple[int, ...] = (320, 480, 640, 800, 960)


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class DetectionConfig:
    """Configuration for YOLO object detection."""

    model_name: str = field(default_factory=lambda: os.getenv("AI_MODEL_NAME", "yolo11n.pt"))
    confidence: float = field(default_factory=lambda: _env_float("AI_CONFIDENCE", 0.35))
    iou_threshold: float = 0.45
    image_size: int = field(default_factory=lambda: _env_int("AI_IMAGE_SIZE", 640))
    device_preference: str = field(default_factory=lambda: os.getenv("AI_DEVICE", "auto"))
    use_fp16: bool = field(default_factory=lambda: _env_bool("AI_USE_FP16", True))
    max_detections: int = 100
    selected_classes: List[str] = field(
        default_factory=lambda: list(CATEGORY_PRESETS["People & Vehicles (Recommended)"])
    )

    @property
    def selected_class_ids(self) -> Optional[List[int]]:
        """Return COCO class IDs for Ultralytics filtering, or None if all 80 are selected."""
        if not self.selected_classes or len(self.selected_classes) >= len(COCO_CLASSES):
            return None
        ids = [COCO_NAME_TO_ID[name] for name in self.selected_classes if name in COCO_NAME_TO_ID]
        return sorted(set(ids)) if ids else None

    @property
    def model_path(self) -> Path:
        return MODELS_DIR / self.model_name


@dataclass
class TrackingConfig:
    """Configuration for ByteTrack multi-object tracking."""

    track_high_thresh: float = 0.40
    track_low_thresh: float = 0.12
    new_track_thresh: float = 0.45
    match_thresh: float = 0.30  # Minimum IoU required for primary association
    second_match_thresh: float = 0.20  # Minimum IoU for ByteTrack low-score recovery
    track_buffer: int = 30  # Frames to retain lost tracks before removal
    min_hits: int = 2  # Consecutive detections before confirming a track
    max_history: int = 45  # Number of historical center points stored per track
    tentative_buffer: int = 2  # Grace frames to keep unconfirmed tracks alive across flicker

    def validate(self) -> None:
        """Validate tracking thresholds and lifecycle parameters."""
        if not (0.0 <= self.track_low_thresh <= 1.0):
            raise ValueError(f"track_low_thresh must be in [0, 1], got {self.track_low_thresh}")
        if not (0.0 <= self.track_high_thresh <= 1.0):
            raise ValueError(f"track_high_thresh must be in [0, 1], got {self.track_high_thresh}")
        if self.track_low_thresh >= self.track_high_thresh:
            raise ValueError(
                f"track_low_thresh ({self.track_low_thresh}) must be less than "
                f"track_high_thresh ({self.track_high_thresh})."
            )
        if not (0.0 <= self.new_track_thresh <= 1.0):
            raise ValueError(f"new_track_thresh must be in [0, 1], got {self.new_track_thresh}")
        if not (0.0 < self.match_thresh <= 1.0):
            raise ValueError(f"match_thresh must be in (0, 1], got {self.match_thresh}")
        if not (0.0 < self.second_match_thresh <= 1.0):
            raise ValueError(
                f"second_match_thresh must be in (0, 1], got {self.second_match_thresh}"
            )
        if self.track_buffer < 0:
            raise ValueError(f"track_buffer must be >= 0, got {self.track_buffer}")
        if self.min_hits < 1:
            raise ValueError(f"min_hits must be >= 1, got {self.min_hits}")
        if self.max_history < 1:
            raise ValueError(f"max_history must be >= 1, got {self.max_history}")
        if self.tentative_buffer < 0:
            raise ValueError(f"tentative_buffer must be >= 0, got {self.tentative_buffer}")


@dataclass
class DirectionConfig:
    """Configuration for movement direction estimation (trajectory displacement, not orientation)."""

    min_displacement_px: float = 6.0  # Minimum smoothed displacement across window to be moving
    stationary_hysteresis_px: float = 3.5  # Lower threshold to avoid Stationary/Moving flicker
    window_size: int = 5  # Number of frames over which displacement is measured
    ema_alpha: float = 0.45  # Exponential moving average factor for center smoothing (0..1)
    smoothing_frames: int = 3  # Consecutive consistent votes required to switch direction label
    diagonal_sector_deg: float = 45.0  # Sector width for each of the 8 directions (360 / 8 = 45)


@dataclass
class CountingLineConfig:
    """Configuration for a normalized virtual counting line."""

    line_id: str
    name: str
    start_norm: Tuple[float, float] = (0.10, 0.55)
    end_norm: Tuple[float, float] = (0.90, 0.55)
    direction_filter: str = "any"  # "any", "A->B", or "B->A"
    enabled: bool = True
    color_bgr: Tuple[int, int, int] = (255, 200, 0)


@dataclass
class VisualizationConfig:
    """Configuration for HUD annotations drawn on video frames."""

    show_boxes: bool = True
    show_labels: bool = True
    show_confidence: bool = True
    show_track_id: bool = True
    show_center_coords: bool = True
    show_trajectories: bool = True
    show_direction_arrows: bool = True
    show_counting_lines: bool = True
    show_hud_overlay: bool = True
    trajectory_thickness: int = 2
    arrow_scale: float = 2.8
    min_arrow_length: int = 22
    max_arrow_length: int = 64


@dataclass
class CameraConfig:
    """Configuration for live webcam capture."""

    camera_index: int = field(default_factory=lambda: _env_int("AI_CAMERA_INDEX", 0))
    width: int = 1280
    height: int = 720
    fps: int = 30


@dataclass
class AppConfig:
    """Top-level application configuration bundle."""

    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    direction: DirectionConfig = field(default_factory=DirectionConfig)
    counting_lines: List[CountingLineConfig] = field(
        default_factory=lambda: [
            CountingLineConfig(
                line_id="line_horizontal",
                name="Mid-Frame Horizontal Line",
                start_norm=(0.08, 0.55),
                end_norm=(0.92, 0.55),
                direction_filter="any",
                enabled=True,
                color_bgr=(255, 212, 0),
            ),
            CountingLineConfig(
                line_id="line_vertical",
                name="Center Vertical Line",
                start_norm=(0.50, 0.12),
                end_norm=(0.50, 0.88),
                direction_filter="any",
                enabled=False,
                color_bgr=(120, 230, 60),
            ),
        ]
    )
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    output_dir: Path = field(
        default_factory=lambda: Path(os.getenv("AI_OUTPUT_DIR", str(OUTPUTS_DIR)))
    )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        return data


def ensure_directories() -> None:
    """Ensure required project runtime directories exist."""
    for folder in (MODELS_DIR, OUTPUTS_DIR, SAMPLE_VIDEOS_DIR, ASSETS_DIR / "screenshots"):
        folder.mkdir(parents=True, exist_ok=True)
