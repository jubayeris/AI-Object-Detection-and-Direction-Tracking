"""Offline demo video generator using real photographic COCO assets for reproducible testing.

Creates a multi-object video scene with real photographic objects moving along distinct
trajectories (right, left, down-right, up-left, and stationary) so YOLO, ByteTrack,
direction classification, and virtual counting lines can be tested completely offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import SAMPLE_VIDEOS_DIR


def _find_ultralytics_asset(filename: str) -> Optional[Path]:
    """Locate bundled photographic assets shipped inside the ultralytics package."""
    try:
        import ultralytics

        pkg_dir = Path(ultralytics.__file__).resolve().parent
        candidate = pkg_dir / "assets" / filename
        if candidate.exists():
            return candidate
    except Exception:
        pass
    return None


def _build_road_background(width: int, height: int) -> np.ndarray:
    """Create a clean asphalt street scene background for the offline demo clip."""
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky / urban top band
    bg[: int(height * 0.22), :] = (56, 46, 38)
    # Sidewalk
    bg[int(height * 0.22) : int(height * 0.34), :] = (88, 92, 98)
    # Asphalt road
    bg[int(height * 0.34) :, :] = (46, 48, 52)

    # Subtle lane markings
    lane_y = int(height * 0.66)
    for x in range(20, width, 90):
        cv2.rectangle(bg, (x, lane_y - 3), (min(width - 1, x + 46), lane_y + 3), (170, 185, 195), -1)

    # Crosswalk bars on left side
    for y in range(int(height * 0.38), int(height * 0.92), 36):
        cv2.rectangle(bg, (int(width * 0.14), y), (int(width * 0.22), y + 18), (155, 160, 165), -1)

    return bg


def _paste_patch(canvas: np.ndarray, patch: np.ndarray, cx: float, cy: float) -> None:
    """Alpha-feathered paste of an image patch centered at (cx, cy) onto canvas."""
    ph, pw = patch.shape[:2]
    ch, cw = canvas.shape[:2]
    x1 = int(round(cx - pw / 2))
    y1 = int(round(cy - ph / 2))
    x2 = x1 + pw
    y2 = y1 + ph

    sx1 = max(0, -x1)
    sy1 = max(0, -y1)
    dx1 = max(0, x1)
    dy1 = max(0, y1)
    dx2 = min(cw, x2)
    dy2 = min(ch, y2)

    w = dx2 - dx1
    h = dy2 - dy1
    if w <= 0 or h <= 0:
        return

    crop = patch[sy1 : sy1 + h, sx1 : sx1 + w]
    canvas[dy1:dy2, dx1:dx2] = crop


def _extract_photo_actors() -> List[Tuple[str, np.ndarray]]:
    """Extract real photographic person/bus patches from Ultralytics bundled assets."""
    actors: List[Tuple[str, np.ndarray]] = []

    bus_img_path = _find_ultralytics_asset("bus.jpg")
    zidane_path = _find_ultralytics_asset("zidane.jpg")

    if bus_img_path is not None:
        img = cv2.imread(str(bus_img_path))
        if img is not None:
            ih, iw = img.shape[:2]
            # Bus crop (upper-center region of ultralytics bus.jpg)
            bus_crop = img[int(ih * 0.20) : int(ih * 0.72), int(iw * 0.02) : int(iw * 0.96)]
            if bus_crop.size > 0:
                actors.append(("bus", cv2.resize(bus_crop, (210, 130))))
            # Standing pedestrian crop (left person in bus.jpg)
            p1 = img[int(ih * 0.36) : int(ih * 0.85), int(iw * 0.04) : int(iw * 0.30)]
            if p1.size > 0:
                actors.append(("person_a", cv2.resize(p1, (82, 175))))
            # Second pedestrian crop (right person in bus.jpg)
            p2 = img[int(ih * 0.36) : int(ih * 0.86), int(iw * 0.78) : int(iw * 0.99)]
            if p2.size > 0:
                actors.append(("person_b", cv2.resize(p2, (76, 175))))

    if zidane_path is not None:
        zimg = cv2.imread(str(zidane_path))
        if zimg is not None:
            zh, zw = zimg.shape[:2]
            p3 = zimg[int(zh * 0.06) : int(zh * 0.98), int(zw * 0.56) : int(zw * 0.90)]
            if p3.size > 0:
                actors.append(("person_c", cv2.resize(p3, (100, 185))))

    return actors


def generate_demo_video(
    output_path: Optional[Path] = None,
    width: int = 960,
    height: int = 540,
    fps: int = 24,
    num_frames: int = 120,
) -> Path:
    """Generate a deterministic MP4 demo clip containing moving & stationary photographic objects."""
    SAMPLE_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    target = Path(output_path) if output_path else (SAMPLE_VIDEOS_DIR / "demo_traffic.mp4")

    bg = _build_road_background(width, height)
    actors = dict(_extract_photo_actors())

    # Fallback synthetic geometric actors only if Ultralytics assets are unavailable
    if not actors:
        dummy_bus = np.full((110, 180, 3), (45, 160, 230), dtype=np.uint8)
        cv2.rectangle(dummy_bus, (12, 18), (168, 56), (220, 235, 245), -1)
        actors["bus"] = dummy_bus
        dummy_person = np.full((140, 64, 3), (180, 120, 90), dtype=np.uint8)
        actors["person_a"] = dummy_person
        actors["person_b"] = dummy_person
        actors["person_c"] = dummy_person

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {target}")

    try:
        for i in range(num_frames):
            t = i / max(1, num_frames - 1)
            frame = bg.copy()

            # 1. Bus moving Right across upper road lane (crosses vertical midline)
            if "bus" in actors:
                bx = 115 + t * (width - 230)
                by = 235 + t * 25
                _paste_patch(frame, actors["bus"], bx, by)

            # 2. Pedestrian moving Left-Down diagonally in right-to-center lower zone
            if "person_a" in actors:
                px = (width - 105) - t * 440
                py = 250 + t * 195
                _paste_patch(frame, actors["person_a"], px, py)

            # 3. Pedestrian moving Up-Right diagonally from lower-left across horizontal line
            if "person_b" in actors:
                p2x = 120 + t * 300
                p2y = (height - 85) - t * 230
                _paste_patch(frame, actors["person_b"], p2x, p2y)

            # 4. Stationary pedestrian standing near top-right sidewalk
            if "person_c" in actors:
                _paste_patch(frame, actors["person_c"], width * 0.86, height * 0.27)

            writer.write(frame)
    finally:
        writer.release()

    return target


if __name__ == "__main__":
    out = generate_demo_video()
    print(f"Generated demo video: {out}")
