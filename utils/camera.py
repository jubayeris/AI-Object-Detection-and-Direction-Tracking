"""Cross-platform webcam discovery and capture manager optimized for Windows 11."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class CameraInfo:
    """Metadata describing a detected local camera device."""

    index: int
    label: str
    width: int
    height: int


def _preferred_backend() -> int:
    """Use DirectShow on Windows to avoid slow Media Foundation startup hangs."""
    if platform.system() == "Windows":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def list_available_cameras(max_index: int = 4) -> List[CameraInfo]:
    """Probe local camera indices safely and return working devices."""
    cameras: List[CameraInfo] = []
    backend = _preferred_backend()

    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(idx, cv2.CAP_ANY)

        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                cameras.append(
                    CameraInfo(
                        index=idx,
                        label=f"Camera {idx} ({w}x{h})",
                        width=w,
                        height=h,
                    )
                )
        cap.release()

    return cameras


class CameraStream:
    """Managed OpenCV webcam capture wrapper with clean resource lifecycle."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        """Open the webcam stream and apply resolution/FPS preferences."""
        self.release()
        backend = _preferred_backend()
        cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_ANY)

        if not cap.isOpened():
            cap.release()
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        # Minimize internal camera buffer to keep live latency low
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        return True

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the latest frame from the camera."""
        if not self.is_opened or self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def release(self) -> None:
        """Safely close the camera device."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def __enter__(self) -> "CameraStream":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
