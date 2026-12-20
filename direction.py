"""Trajectory-based movement direction engine.

IMPORTANT DESIGN PRINCIPLE:
This module classifies *movement direction* derived from an object's center-coordinate
displacement across consecutive frames (with EMA filtering, windowed displacement,
hysteresis thresholds, and temporal consistency voting). It explicitly does NOT infer
the direction an object is facing (head/body orientation), because objects can move
backward, sideways, or remain stationary while facing any direction.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Tuple

from config import DirectionConfig

# Canonical 9 movement classifications
MOVING_RIGHT = "Moving Right"
MOVING_LOWER_RIGHT = "Moving Lower-Right"
MOVING_DOWN = "Moving Down"
MOVING_LOWER_LEFT = "Moving Lower-Left"
MOVING_LEFT = "Moving Left"
MOVING_UPPER_LEFT = "Moving Upper-Left"
MOVING_UP = "Moving Up"
MOVING_UPPER_RIGHT = "Moving Upper-Right"
STATIONARY = "Stationary"

ALL_DIRECTIONS: Tuple[str, ...] = (
    MOVING_RIGHT,
    MOVING_LOWER_RIGHT,
    MOVING_DOWN,
    MOVING_LOWER_LEFT,
    MOVING_LEFT,
    MOVING_UPPER_LEFT,
    MOVING_UP,
    MOVING_UPPER_RIGHT,
    STATIONARY,
)

SHORT_DIRECTION_LABELS: Dict[str, str] = {
    MOVING_RIGHT: "Right",
    MOVING_LOWER_RIGHT: "Lower-Right",
    MOVING_DOWN: "Down",
    MOVING_LOWER_LEFT: "Lower-Left",
    MOVING_LEFT: "Left",
    MOVING_UPPER_LEFT: "Upper-Left",
    MOVING_UP: "Up",
    MOVING_UPPER_RIGHT: "Upper-Right",
    STATIONARY: "Stationary",
}


@dataclass
class DirectionState:
    """Movement direction telemetry for a single tracked object."""

    label: str = STATIONARY
    angle_deg: float = 0.0  # Image-space angle in degrees: 0=Right, 90=Down, -90=Up, +-180=Left
    displacement_px: float = 0.0  # Net smoothed displacement over the active window
    speed_px_per_frame: float = 0.0  # Average speed (pixels/frame) over the active window
    dx: float = 0.0  # Windowed horizontal displacement (+right, -left)
    dy: float = 0.0  # Windowed vertical displacement (+down, -up)
    is_moving: bool = False
    smoothed_center: Tuple[float, float] = (0.0, 0.0)


@dataclass
class _TrackMotionMemory:
    smoothed_points: Deque[Tuple[float, float]] = field(default_factory=deque)
    candidate_history: Deque[str] = field(default_factory=deque)
    committed_label: str = STATIONARY
    is_moving: bool = False
    last_state: DirectionState = field(default_factory=DirectionState)
    last_seen_step: int = 0


def classify_angle_to_direction(angle_deg: float) -> str:
    """Map an image-space movement angle in degrees (-180..180] to one of 8 directions.

    Image coordinate convention:
        +x -> Right (0 deg)
        +y -> Down (+90 deg)
        -x -> Left (+180 / -180 deg)
        -y -> Up (-90 deg)
    """
    # Normalize angle to [-180, 180)
    angle = ((angle_deg + 180.0) % 360.0) - 180.0

    if -22.5 <= angle < 22.5:
        return MOVING_RIGHT
    if 22.5 <= angle < 67.5:
        return MOVING_LOWER_RIGHT
    if 67.5 <= angle < 112.5:
        return MOVING_DOWN
    if 112.5 <= angle < 157.5:
        return MOVING_LOWER_LEFT
    if angle >= 157.5 or angle < -157.5:
        return MOVING_LEFT
    if -157.5 <= angle < -112.5:
        return MOVING_UPPER_LEFT
    if -112.5 <= angle < -67.5:
        return MOVING_UP
    return MOVING_UPPER_RIGHT


def bucket_cardinal_direction(label: str) -> str:
    """Map an 8-way direction label to its primary cardinal bucket for summary metrics."""
    if label == STATIONARY:
        return STATIONARY
    if label in (MOVING_LEFT, MOVING_UPPER_LEFT, MOVING_LOWER_LEFT):
        return MOVING_LEFT
    if label in (MOVING_RIGHT, MOVING_UPPER_RIGHT, MOVING_LOWER_RIGHT):
        return MOVING_RIGHT
    if label == MOVING_UP:
        return MOVING_UP
    if label == MOVING_DOWN:
        return MOVING_DOWN
    return STATIONARY


class DirectionEstimator:
    """Estimates noise-resistant movement direction for multiple tracked objects."""

    def __init__(self, config: Optional[DirectionConfig] = None) -> None:
        self.config = config or DirectionConfig()
        self._memory: Dict[int, _TrackMotionMemory] = {}
        self._step: int = 0

    def reset(self) -> None:
        self._memory.clear()
        self._step = 0

    def update_config(self, config: DirectionConfig) -> None:
        self.config = config

    def update(self, track_id: int, center: Tuple[float, float]) -> DirectionState:
        """Feed the latest center coordinate (cx, cy) for a track and return its DirectionState."""
        self._step += 1
        cx, cy = float(center[0]), float(center[1])

        mem = self._memory.get(track_id)
        if mem is None:
            buf_len = max(2, self.config.window_size + 1)
            mem = _TrackMotionMemory(
                smoothed_points=deque(maxlen=buf_len),
                candidate_history=deque(maxlen=max(1, self.config.smoothing_frames)),
            )
            mem.smoothed_points.append((cx, cy))
            mem.last_state = DirectionState(label=STATIONARY, smoothed_center=(cx, cy))
            mem.last_seen_step = self._step
            self._memory[track_id] = mem
            return mem.last_state

        # Ensure deque lengths stay synchronized if config changed at runtime
        desired_pts = max(2, self.config.window_size + 1)
        if mem.smoothed_points.maxlen != desired_pts:
            mem.smoothed_points = deque(mem.smoothed_points, maxlen=desired_pts)
        desired_votes = max(1, self.config.smoothing_frames)
        if mem.candidate_history.maxlen != desired_votes:
            mem.candidate_history = deque(mem.candidate_history, maxlen=desired_votes)

        # 1. Exponential Moving Average (EMA) smoothing to attenuate bounding-box jitter
        alpha = min(1.0, max(0.05, float(self.config.ema_alpha)))
        prev_sx, prev_sy = mem.smoothed_points[-1]
        sx = alpha * cx + (1.0 - alpha) * prev_sx
        sy = alpha * cy + (1.0 - alpha) * prev_sy
        mem.smoothed_points.append((sx, sy))
        mem.last_seen_step = self._step

        # 2. Compute windowed displacement across the smoothed trajectory
        ref_x, ref_y = mem.smoothed_points[0]
        dx = sx - ref_x
        dy = sy - ref_y
        displacement = math.hypot(dx, dy)
        steps = max(1, len(mem.smoothed_points) - 1)
        speed = displacement / steps

        # 3. Hysteresis threshold: higher threshold to enter motion, lower to remain moving
        enter_thresh = float(self.config.min_displacement_px)
        exit_thresh = min(enter_thresh, float(self.config.stationary_hysteresis_px))
        # Scale threshold slightly when the trajectory window is still warming up
        warmup_ratio = min(1.0, steps / max(1, self.config.window_size))
        eff_enter = max(1.0, enter_thresh * warmup_ratio)
        eff_exit = max(0.5, exit_thresh * warmup_ratio)

        if mem.is_moving:
            currently_moving = displacement >= eff_exit
        else:
            currently_moving = displacement >= eff_enter

        if currently_moving:
            angle_deg = math.degrees(math.atan2(dy, dx))
            candidate = classify_angle_to_direction(angle_deg)
        else:
            angle_deg = 0.0
            candidate = STATIONARY

        # 4. Temporal smoothing / consistency voting to reject single-frame direction glitches
        mem.candidate_history.append(candidate)
        required_votes = max(1, int(self.config.smoothing_frames))

        if len(mem.candidate_history) >= required_votes and all(
            c == candidate for c in mem.candidate_history
        ):
            mem.committed_label = candidate
            mem.is_moving = candidate != STATIONARY
        elif mem.committed_label == STATIONARY and candidate != STATIONARY and required_votes == 1:
            mem.committed_label = candidate
            mem.is_moving = True

        # Keep vector aligned with committed state (zero out vector if committed Stationary)
        is_moving = mem.committed_label != STATIONARY
        state = DirectionState(
            label=mem.committed_label,
            angle_deg=angle_deg if is_moving else 0.0,
            displacement_px=round(displacement, 2),
            speed_px_per_frame=round(speed, 2),
            dx=round(dx, 2) if is_moving else 0.0,
            dy=round(dy, 2) if is_moving else 0.0,
            is_moving=is_moving,
            smoothed_center=(sx, sy),
        )
        mem.last_state = state
        return state

    def evaluate_sequence(
        self,
        coordinates: Iterable[Tuple[float, float]],
        track_id: int = 1,
    ) -> List[DirectionState]:
        """Helper for deterministic evaluation of synthetic coordinate trajectories."""
        results: List[DirectionState] = []
        for pt in coordinates:
            results.append(self.update(track_id=track_id, center=pt))
        return results

    def prune_stale(self, active_track_ids: Iterable[int], max_idle_steps: int = 600) -> None:
        """Remove memory for long-expired tracks to keep memory bounded."""
        active_set = set(active_track_ids)
        stale_ids = [
            tid
            for tid, mem in self._memory.items()
            if tid not in active_set and (self._step - mem.last_seen_step) > max_idle_steps
        ]
        for tid in stale_ids:
            del self._memory[tid]
