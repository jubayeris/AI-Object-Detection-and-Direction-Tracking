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
    committed_angle_deg: float = 0.0
    committed_dx: float = 0.0
    committed_dy: float = 0.0
    is_moving: bool = False
    last_state: DirectionState = field(default_factory=DirectionState)
    last_seen_frame: int = 0


def classify_angle_to_direction(angle_deg: float, diagonal_sector_deg: float = 45.0) -> str:
    """Map an image-space movement angle in degrees (-180..180] to one of 8 directions.

    Image coordinate convention:
        +x -> Right (0 deg)
        +y -> Down (+90 deg)
        -x -> Left (+180 / -180 deg)
        -y -> Up (-90 deg)

    ``diagonal_sector_deg`` controls the angular width of each diagonal sector (clamped to
    ``[10, 80]`` degrees); default ``45.0`` produces eight uniform 45-degree sectors.
    """
    diag_w = min(80.0, max(10.0, float(diagonal_sector_deg)))
    cardinal_half = 0.5 * (90.0 - diag_w)
    right_hi = cardinal_half
    lower_right_hi = cardinal_half + diag_w
    down_hi = 180.0 - lower_right_hi
    lower_left_hi = 180.0 - cardinal_half

    # Normalize angle to [-180, 180)
    angle = ((float(angle_deg) + 180.0) % 360.0) - 180.0

    if -right_hi <= angle < right_hi:
        return MOVING_RIGHT
    if right_hi <= angle < lower_right_hi:
        return MOVING_LOWER_RIGHT
    if lower_right_hi <= angle < down_hi:
        return MOVING_DOWN
    if down_hi <= angle < lower_left_hi:
        return MOVING_LOWER_LEFT
    if angle >= lower_left_hi or angle < -lower_left_hi:
        return MOVING_LEFT
    if -lower_left_hi <= angle < -down_hi:
        return MOVING_UPPER_LEFT
    if -down_hi <= angle < -lower_right_hi:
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
        self._frame_index: int = 0

    def reset(self) -> None:
        self._memory.clear()
        self._step = 0
        self._frame_index = 0

    def update_config(self, config: DirectionConfig) -> None:
        self.config = config

    def _max_gap_before_reset(self) -> int:
        """Frame gap above which a reappearing track resets motion history instead of jumping."""
        return max(10, int(self.config.window_size) * 2)

    def _new_memory(self, cx: float, cy: float, current_frame: int) -> _TrackMotionMemory:
        buf_len = max(2, int(self.config.window_size) + 1)
        mem = _TrackMotionMemory(
            smoothed_points=deque(maxlen=buf_len),
            candidate_history=deque(maxlen=max(1, int(self.config.smoothing_frames))),
            last_seen_frame=current_frame,
        )
        mem.smoothed_points.append((cx, cy))
        mem.last_state = DirectionState(label=STATIONARY, smoothed_center=(cx, cy))
        return mem

    def update(
        self,
        track_id: int,
        center: Tuple[float, float],
        frame_index: Optional[int] = None,
    ) -> DirectionState:
        """Feed the latest center coordinate (cx, cy) for a track and return its DirectionState.

        Passing ``frame_index`` enables accurate frame-based gap resets and stale pruning in
        multi-object scenes. When omitted, an internal per-call counter is used for backward
        compatibility with single-track synthetic evaluation.
        """
        if frame_index is not None:
            current_frame = int(frame_index)
            if current_frame > self._frame_index:
                self._frame_index = current_frame
        else:
            self._step += 1
            current_frame = self._step

        cx, cy = float(center[0]), float(center[1])
        mem = self._memory.get(track_id)
        if mem is None:
            mem = self._new_memory(cx, cy, current_frame)
            self._memory[track_id] = mem
            return mem.last_state

        # Reset motion history cleanly after a long tracking gap so a reappearing object
        # does not produce a spurious displacement jump across the hidden interval.
        gap = current_frame - mem.last_seen_frame
        if frame_index is not None and gap > self._max_gap_before_reset():
            mem = self._new_memory(cx, cy, current_frame)
            self._memory[track_id] = mem
            return mem.last_state

        # Ensure deque lengths stay synchronized if config changed at runtime
        desired_pts = max(2, int(self.config.window_size) + 1)
        if mem.smoothed_points.maxlen != desired_pts:
            mem.smoothed_points = deque(mem.smoothed_points, maxlen=desired_pts)
        desired_votes = max(1, int(self.config.smoothing_frames))
        if mem.candidate_history.maxlen != desired_votes:
            mem.candidate_history = deque(mem.candidate_history, maxlen=desired_votes)

        # 1. Exponential Moving Average (EMA) smoothing to attenuate bounding-box jitter
        alpha = min(1.0, max(0.05, float(self.config.ema_alpha)))
        prev_sx, prev_sy = mem.smoothed_points[-1]
        sx = alpha * cx + (1.0 - alpha) * prev_sx
        sy = alpha * cy + (1.0 - alpha) * prev_sy
        mem.smoothed_points.append((sx, sy))
        mem.last_seen_frame = current_frame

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
        warmup_ratio = min(1.0, steps / max(1, int(self.config.window_size)))
        eff_enter = max(1.0, enter_thresh * warmup_ratio)
        eff_exit = max(0.5, exit_thresh * warmup_ratio)

        if mem.is_moving:
            currently_moving = displacement >= eff_exit
        else:
            currently_moving = displacement >= eff_enter

        sector_deg = float(self.config.diagonal_sector_deg)
        if currently_moving:
            angle_deg = math.degrees(math.atan2(dy, dx))
            candidate = classify_angle_to_direction(angle_deg, diagonal_sector_deg=sector_deg)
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
            if mem.is_moving:
                mem.committed_angle_deg = angle_deg
                mem.committed_dx = dx
                mem.committed_dy = dy
            else:
                mem.committed_angle_deg = 0.0
                mem.committed_dx = 0.0
                mem.committed_dy = 0.0
        elif mem.committed_label == STATIONARY and candidate != STATIONARY and required_votes == 1:
            mem.committed_label = candidate
            mem.is_moving = True
            mem.committed_angle_deg = angle_deg
            mem.committed_dx = dx
            mem.committed_dy = dy
        elif mem.is_moving and currently_moving and candidate == mem.committed_label:
            # Live vector stays aligned with the active committed sector
            mem.committed_angle_deg = angle_deg
            mem.committed_dx = dx
            mem.committed_dy = dy
        # Otherwise, hold the last committed (angle_deg, dx, dy) vector during transient voting
        # so the rendered arrow never contradicts the displayed direction label.

        is_moving = mem.committed_label != STATIONARY
        state = DirectionState(
            label=mem.committed_label,
            angle_deg=round(mem.committed_angle_deg, 2) if is_moving else 0.0,
            displacement_px=round(displacement, 2),
            speed_px_per_frame=round(speed, 2),
            dx=round(mem.committed_dx, 2) if is_moving else 0.0,
            dy=round(mem.committed_dy, 2) if is_moving else 0.0,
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

    def prune_stale(
        self,
        active_track_ids: Iterable[int],
        max_idle_frames: Optional[int] = None,
        current_frame: Optional[int] = None,
        max_idle_steps: Optional[int] = None,
    ) -> int:
        """Remove memory for long-expired tracks using frame age (never per-track update count).

        Returns the number of pruned track entries.
        """
        if max_idle_frames is not None:
            idle_limit = int(max_idle_frames)
        elif max_idle_steps is not None:
            idle_limit = int(max_idle_steps)
        else:
            idle_limit = 180

        if current_frame is not None:
            ref_frame = int(current_frame)
        elif self._frame_index > 0:
            ref_frame = self._frame_index
        else:
            ref_frame = self._step

        active_set = set(active_track_ids)
        stale_ids = [
            tid
            for tid, mem in self._memory.items()
            if tid not in active_set and (ref_frame - mem.last_seen_frame) > idle_limit
        ]
        for tid in stale_ids:
            del self._memory[tid]
        return len(stale_ids)

    @property
    def tracked_memory_count(self) -> int:
        """Number of track motion histories currently retained in memory."""
        return len(self._memory)
