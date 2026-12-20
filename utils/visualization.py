"""High-contrast computer vision HUD visualizer for bounding boxes, trajectories, arrows, and lines."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np

from config import CountingLineConfig, PERSON_CLASSES, TRAFFIC_CLASSES, VEHICLE_CLASSES, VisualizationConfig
from counting import LineCounterStats
from direction import SHORT_DIRECTION_LABELS, STATIONARY, DirectionState
from tracker import TrackedObject

# Curated dark-dashboard-friendly BGR palette
COLOR_PERSON = (238, 211, 34)       # Electric Cyan (#22D3EE)
COLOR_CAR = (36, 191, 251)          # Amber Gold (#FBBF24)
COLOR_HEAVY_VEHICLE = (129, 185, 16)  # Emerald (#10B981)
COLOR_TWO_WHEELER = (246, 139, 139)  # Soft Violet/Pink (#8B8BF6)
COLOR_TRAFFIC = (113, 113, 248)     # Coral Red (#F87171)
COLOR_OTHER = (235, 165, 96)        # Sky Blue (#60A5EB)
COLOR_ARROW_MOVING = (94, 244, 52)  # Neon Lime-Green
COLOR_STATIONARY_DOT = (160, 174, 192)


def get_class_color_bgr(class_name: str) -> Tuple[int, int, int]:
    """Return a consistent, high-contrast BGR color for a COCO object category."""
    if class_name in PERSON_CLASSES:
        return COLOR_PERSON
    if class_name in ("car",):
        return COLOR_CAR
    if class_name in ("bus", "truck", "train"):
        return COLOR_HEAVY_VEHICLE
    if class_name in ("bicycle", "motorcycle"):
        return COLOR_TWO_WHEELER
    if class_name in TRAFFIC_CLASSES:
        return COLOR_TRAFFIC
    if class_name in VEHICLE_CLASSES:
        return COLOR_CAR
    return COLOR_OTHER


class FrameVisualizer:
    """Renders bounding boxes, IDs, coordinates, trajectories, direction arrows, and counting lines."""

    def __init__(self, config: VisualizationConfig | None = None) -> None:
        self.config = config or VisualizationConfig()

    def update_config(self, config: VisualizationConfig) -> None:
        self.config = config

    def draw(
        self,
        frame: np.ndarray,
        tracks: List[TrackedObject],
        directions: Dict[int, DirectionState],
        counting_lines: List[CountingLineConfig],
        line_stats: Dict[str, LineCounterStats],
        fps: float = 0.0,
        device_label: str = "CPU",
        in_place: bool = True,
    ) -> np.ndarray:
        """Render all enabled overlays onto the BGR frame."""
        if frame is None or frame.size == 0:
            return frame
        canvas = frame if in_place else frame.copy()
        h, w = canvas.shape[:2]

        if self.config.show_counting_lines and counting_lines:
            self._draw_counting_lines(canvas, counting_lines, line_stats, w, h)

        for trk in tracks:
            d_state = directions.get(trk.track_id, DirectionState())
            color = get_class_color_bgr(trk.class_name)

            if self.config.show_trajectories and len(trk.history) >= 2:
                self._draw_trajectory(canvas, trk.history, color)

            if self.config.show_boxes:
                self._draw_box_and_badge(canvas, trk, d_state, color, w, h)

            if self.config.show_direction_arrows:
                self._draw_direction_arrow(canvas, trk.center, d_state)

            if self.config.show_center_coords:
                self._draw_center_marker(canvas, trk.center, color)

        if self.config.show_hud_overlay:
            self._draw_hud(canvas, len(tracks), fps, device_label)

        return canvas

    def _draw_box_and_badge(
        self,
        canvas: np.ndarray,
        trk: TrackedObject,
        d_state: DirectionState,
        color: Tuple[int, int, int],
        frame_w: int,
        frame_h: int,
    ) -> None:
        x1 = int(max(0, min(frame_w - 1, round(trk.bbox[0]))))
        y1 = int(max(0, min(frame_h - 1, round(trk.bbox[1]))))
        x2 = int(max(0, min(frame_w - 1, round(trk.bbox[2]))))
        y2 = int(max(0, min(frame_h - 1, round(trk.bbox[3]))))

        # Main bounding box + crisp corner accents
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        corner_len = max(8, min(18, (x2 - x1) // 4, (y2 - y1) // 4))
        for cx, cy, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(canvas, (cx, cy), (cx + dx * corner_len, cy), color, 3, cv2.LINE_AA)
            cv2.line(canvas, (cx, cy), (cx, cy + dy * corner_len), color, 3, cv2.LINE_AA)

        if not self.config.show_labels:
            return

        parts: List[str] = []
        if self.config.show_track_id:
            parts.append(f"ID {trk.track_id}")
        parts.append(trk.class_name.title())
        if self.config.show_confidence:
            parts.append(f"{int(round(trk.confidence * 100))}%")
        short_dir = SHORT_DIRECTION_LABELS.get(d_state.label, d_state.label)
        parts.append(f"| {short_dir}")

        label_text = " ".join(parts)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

        pad_x, pad_y = 6, 4
        pill_w = tw + 2 * pad_x + 4
        box_left = max(0, min(frame_w - 1 - pill_w, x1))
        box_top = max(0, y1 - th - baseline - 2 * pad_y)
        box_bottom = box_top + th + baseline + 2 * pad_y
        box_right = min(frame_w - 1, box_left + pill_w)

        # Dark pill background with colored left accent bar
        cv2.rectangle(canvas, (box_left, box_top), (box_right, box_bottom), (20, 24, 34), -1)
        cv2.rectangle(canvas, (box_left, box_top), (min(frame_w - 1, box_left + 4), box_bottom), color, -1)
        cv2.putText(
            canvas,
            label_text,
            (box_left + pad_x + 2, box_bottom - baseline - pad_y),
            font,
            font_scale,
            (245, 248, 255),
            thickness,
            cv2.LINE_AA,
        )

    def _draw_trajectory(
        self,
        canvas: np.ndarray,
        history: List[Tuple[float, float]],
        color: Tuple[int, int, int],
    ) -> None:
        total = len(history)
        base_thick = max(1, int(self.config.trajectory_thickness))
        for i in range(1, total):
            alpha = i / total
            pt1 = (int(round(history[i - 1][0])), int(round(history[i - 1][1])))
            pt2 = (int(round(history[i][0])), int(round(history[i][1])))
            seg_color = tuple(int(c * (0.35 + 0.65 * alpha)) for c in color)
            thick = max(1, int(round(base_thick * (0.6 + 0.6 * alpha))))
            cv2.line(canvas, pt1, pt2, seg_color, thick, cv2.LINE_AA)

    def _draw_direction_arrow(
        self,
        canvas: np.ndarray,
        center: Tuple[float, float],
        d_state: DirectionState,
    ) -> None:
        cx, cy = int(round(center[0])), int(round(center[1]))
        if not d_state.is_moving or d_state.label == STATIONARY:
            cv2.circle(canvas, (cx, cy), 5, COLOR_STATIONARY_DOT, 1, cv2.LINE_AA)
            return

        mag = math.hypot(d_state.dx, d_state.dy)
        if mag < 1e-3:
            rad = math.radians(d_state.angle_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            mag = float(self.config.min_arrow_length)
        else:
            ux, uy = d_state.dx / mag, d_state.dy / mag

        length = max(
            self.config.min_arrow_length,
            min(self.config.max_arrow_length, int(round(mag * self.config.arrow_scale))),
        )
        tip = (int(round(cx + ux * length)), int(round(cy + uy * length)))

        # Subtle dark outline behind arrow for readability on bright video backgrounds
        cv2.arrowedLine(canvas, (cx, cy), tip, (15, 23, 42), 4, cv2.LINE_AA, tipLength=0.32)
        cv2.arrowedLine(canvas, (cx, cy), tip, COLOR_ARROW_MOVING, 2, cv2.LINE_AA, tipLength=0.32)

    def _draw_center_marker(
        self,
        canvas: np.ndarray,
        center: Tuple[float, float],
        color: Tuple[int, int, int],
    ) -> None:
        cx, cy = int(round(center[0])), int(round(center[1]))
        cv2.circle(canvas, (cx, cy), 3, color, -1, cv2.LINE_AA)
        coord_text = f"({cx},{cy})"
        cv2.putText(
            canvas,
            coord_text,
            (cx + 6, cy + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            coord_text,
            (cx + 6, cy + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

    def _draw_counting_lines(
        self,
        canvas: np.ndarray,
        lines: List[CountingLineConfig],
        stats: Dict[str, LineCounterStats],
        frame_w: int,
        frame_h: int,
    ) -> None:
        for line in lines:
            if not line.enabled:
                continue
            p1 = (int(round(line.start_norm[0] * frame_w)), int(round(line.start_norm[1] * frame_h)))
            p2 = (int(round(line.end_norm[0] * frame_w)), int(round(line.end_norm[1] * frame_h)))
            color = tuple(int(c) for c in line.color_bgr)

            cv2.line(canvas, p1, p2, (15, 23, 42), 5, cv2.LINE_AA)
            cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, p1, 5, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, p2, 5, color, -1, cv2.LINE_AA)

            stat = stats.get(line.line_id)
            total = stat.total if stat else 0
            a2b = stat.a_to_b if stat else 0
            b2a = stat.b_to_a if stat else 0
            tag = f"{line.name}: {total} (A->B:{a2b} | B->A:{b2a})"

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            is_more_horizontal = abs(p2[0] - p1[0]) >= abs(p2[1] - p1[1])
            if is_more_horizontal:
                anchor_x = min(p1[0], p2[0]) + 10
                anchor_y = p1[1] - th - 14
            else:
                anchor_x = p1[0] + 10
                anchor_y = min(p1[1], p2[1]) + 4
            bx1 = max(2, min(max(2, frame_w - tw - 16), anchor_x))
            by1 = max(48 if frame_h >= 120 else 2, min(max(2, frame_h - th - 14), anchor_y))
            bx2 = min(frame_w - 1, bx1 + tw + 12)
            by2 = min(frame_h - 1, by1 + th + 10)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (15, 23, 42), -1)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                tag,
                (bx1 + 6, by1 + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (248, 250, 252),
                1,
                cv2.LINE_AA,
            )

    def _draw_hud(
        self,
        canvas: np.ndarray,
        active_count: int,
        fps: float,
        device_label: str,
    ) -> None:
        hud_text = f"FPS: {fps:5.1f}  |  Active Tracks: {active_count}  |  {device_label}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(hud_text, font, 0.50, 1)
        h, w = canvas.shape[:2]
        x1, y1 = min(12, max(0, w - 1)), min(12, max(0, h - 1))
        x2, y2 = min(w, x1 + tw + 20), min(h, y1 + th + 16)
        if x2 > x1 and y2 > y1:
            # Blend only the HUD ROI instead of copying the entire video frame every tick
            roi = canvas[y1:y2, x1:x2]
            hud_bg = np.full_like(roi, (15, 23, 42))
            cv2.addWeighted(hud_bg, 0.78, roi, 0.22, 0.0, dst=roi)
            cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (60, 180, 220), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                hud_text,
                (x1 + 10, max(y1 + th, y2 - 8)),
                font,
                0.50,
                (241, 245, 249),
                1,
                cv2.LINE_AA,
            )
