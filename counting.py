"""Virtual counting line engine with exact 2D segment intersection and duplicate-count prevention."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Set, Tuple

from config import CountingLineConfig


@dataclass
class CrossingEvent:
    """Recorded virtual counting line crossing event."""

    frame_index: int
    timestamp_sec: float
    line_id: str
    line_name: str
    track_id: int
    class_name: str
    crossing_direction: str  # "A->B" or "B->A"
    movement_direction: str  # e.g. "Moving Down", "Moving Right"
    crossing_point: Tuple[float, float]


@dataclass
class LineCounterStats:
    """Live tally for a single virtual counting line."""

    line_id: str
    name: str
    total: int = 0
    a_to_b: int = 0
    b_to_a: int = 0
    by_class: Dict[str, int] = field(default_factory=dict)


_SIDE_EPS = 1e-6


def _cross_2d(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _side_of_line(
    l1: Tuple[float, float],
    l2: Tuple[float, float],
    p: Tuple[float, float],
    eps: float = _SIDE_EPS,
) -> int:
    """Return +1 (side A), -1 (side B), or 0 (on the infinite line) for point p relative to l1->l2."""
    value = _cross_2d(l1, l2, p)
    if value > eps:
        return 1
    if value < -eps:
        return -1
    return 0


def _on_segment(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float], eps: float = 1e-6) -> bool:
    return (
        min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
        and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps
    )


def segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    """Return True if closed 2D segments p1-p2 and q1-q2 intersect."""
    d1 = _cross_2d(q1, q2, p1)
    d2 = _cross_2d(q1, q2, p2)
    d3 = _cross_2d(p1, p2, q1)
    d4 = _cross_2d(p1, p2, q2)

    eps = 1e-6
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    ):
        return True

    if abs(d1) <= eps and _on_segment(q1, p1, q2, eps):
        return True
    if abs(d2) <= eps and _on_segment(q1, p2, q2, eps):
        return True
    if abs(d3) <= eps and _on_segment(p1, q1, p2, eps):
        return True
    if abs(d4) <= eps and _on_segment(p1, q2, p2, eps):
        return True
    return False


class CountingEngine:
    """Monitors tracked object trajectories against configurable virtual counting lines."""

    def __init__(
        self,
        lines: Optional[List[CountingLineConfig]] = None,
        max_events: int = 5000,
    ) -> None:
        self._lines: List[CountingLineConfig] = list(lines) if lines is not None else []
        self._max_events: int = max(1, int(max_events))
        self._prev_positions: Dict[int, Tuple[float, float]] = {}
        # Strict deduplication key: (line_id, track_id, crossing_direction)
        self._counted_keys: Set[Tuple[str, int, str]] = set()
        # Last strictly non-zero side per (line_id, track_id); touching the line keeps the previous side
        self._last_sides: Dict[Tuple[str, int], int] = {}
        # Tracks whose prior position must be re-evaluated after an enabled line's geometry moved
        self._recompute_from_prev: Set[Tuple[str, int]] = set()
        self._last_frame_dims: Optional[Tuple[int, int]] = None
        self._stats: Dict[str, LineCounterStats] = {}
        self._events: Deque[CrossingEvent] = deque(maxlen=self._max_events)
        self._total_crossings: int = 0
        self._sync_stats()

    def _sync_stats(self) -> None:
        for line in self._lines:
            if line.line_id not in self._stats:
                self._stats[line.line_id] = LineCounterStats(line_id=line.line_id, name=line.name)
            else:
                self._stats[line.line_id].name = line.name

    def _drop_line_side_state(self, line_id: str) -> None:
        self._last_sides = {k: v for k, v in self._last_sides.items() if k[0] != line_id}
        self._recompute_from_prev = {k for k in self._recompute_from_prev if k[0] != line_id}

    def update_lines(self, lines: List[CountingLineConfig]) -> None:
        """Update counting lines while invalidating stale per-track side state.

        - Removed lines drop cached side state (historical stats remain for reporting).
        - Newly added, disabled, or re-enabled lines clear side state without retroactive counts.
        - Enabled lines whose endpoints moved clear cached sides and schedule recomputation
          against each track's previous position on the next update.
        """
        old_by_id = {ln.line_id: ln for ln in self._lines}
        new_lines = list(lines)
        new_ids = {ln.line_id for ln in new_lines}

        # Remove side state for deleted lines
        self._last_sides = {k: v for k, v in self._last_sides.items() if k[0] in new_ids}
        self._recompute_from_prev = {k for k in self._recompute_from_prev if k[0] in new_ids}

        for new_line in new_lines:
            old_line = old_by_id.get(new_line.line_id)
            if old_line is None:
                # Newly added line: clear any stale state and start fresh on next observation
                self._drop_line_side_state(new_line.line_id)
            elif not new_line.enabled or not old_line.enabled:
                # Line was disabled or re-enabled: do not fire retroactive crossings across gap
                self._drop_line_side_state(new_line.line_id)
            elif (
                old_line.start_norm != new_line.start_norm
                or old_line.end_norm != new_line.end_norm
            ):
                # Enabled line moved: recompute prior position against the new geometry
                self._drop_line_side_state(new_line.line_id)
                for tid in self._prev_positions:
                    self._recompute_from_prev.add((new_line.line_id, tid))

        self._lines = new_lines
        self._sync_stats()

    def prune_tracks(self, active_track_ids: Iterable[int]) -> int:
        """Drop per-track position, side, and dedup state for retired track IDs.

        Safe because ByteTrack assigns monotonically increasing IDs that are never reused.
        Historical stats and crossing events (capped by ``max_events``) are preserved.
        """
        active_set = set(active_track_ids)
        stale_tids = [tid for tid in self._prev_positions if tid not in active_set]
        if stale_tids:
            for tid in stale_tids:
                del self._prev_positions[tid]
        self._last_sides = {k: v for k, v in self._last_sides.items() if k[1] in active_set}
        self._recompute_from_prev = {k for k in self._recompute_from_prev if k[1] in active_set}
        self._counted_keys = {k for k in self._counted_keys if k[1] in active_set}
        return len(stale_tids)

    def reset(self) -> None:
        self._prev_positions.clear()
        self._counted_keys.clear()
        self._last_sides.clear()
        self._recompute_from_prev.clear()
        self._last_frame_dims = None
        self._events.clear()
        self._total_crossings = 0
        self._stats = {
            line.line_id: LineCounterStats(line_id=line.line_id, name=line.name)
            for line in self._lines
        }

    def get_pixel_endpoints(
        self, line: CountingLineConfig, frame_width: int, frame_height: int
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Convert normalized line coordinates [0..1] to pixel coordinates."""
        p1 = (line.start_norm[0] * frame_width, line.start_norm[1] * frame_height)
        p2 = (line.end_norm[0] * frame_width, line.end_norm[1] * frame_height)
        return p1, p2

    def update(
        self,
        track_id: int,
        center: Tuple[float, float],
        class_name: str,
        movement_direction: str,
        frame_width: int,
        frame_height: int,
        frame_index: int,
        timestamp_sec: float,
    ) -> List[CrossingEvent]:
        """Check whether `track_id` crossed any enabled counting line on this step.

        A crossing is recorded only when a track moves from a known non-zero origin side
        to strictly the opposite side across the finite line segment. Exact line touches
        (side 0) preserve the previous non-zero side and never trigger a crossing event.
        """
        frame_dims = (int(frame_width), int(frame_height))
        if self._last_frame_dims is not None and frame_dims != self._last_frame_dims:
            # Resolution changed: old pixel positions are incomparable to new line pixel endpoints
            self._prev_positions.clear()
            self._last_sides.clear()
            self._recompute_from_prev.clear()
        self._last_frame_dims = frame_dims

        curr = (float(center[0]), float(center[1]))
        prev = self._prev_positions.get(track_id)
        self._prev_positions[track_id] = curr

        new_events: List[CrossingEvent] = []

        for line in self._lines:
            if not line.enabled:
                continue

            l1, l2 = self.get_pixel_endpoints(line, frame_width, frame_height)
            side_key = (line.line_id, track_id)
            if side_key in self._recompute_from_prev:
                self._recompute_from_prev.discard(side_key)
                if prev is not None:
                    recomputed = _side_of_line(l1, l2, prev)
                    last_side: Optional[int] = recomputed if recomputed != 0 else None
                    # Persist non-zero recomputed origin even if curr_side == 0 (line touch)
                    if last_side is not None:
                        self._last_sides[side_key] = last_side
                else:
                    last_side = None
            else:
                last_side = self._last_sides.get(side_key)

            curr_side = _side_of_line(l1, l2, curr)
            if curr_side != 0:
                self._last_sides[side_key] = curr_side

            # Genuine crossing: known origin side, arrival strictly on the opposite side (touching = side 0 never counts)
            if prev is None or last_side is None or curr_side == 0 or curr_side == last_side:
                continue

            # The movement step must intersect the finite counting segment, not just the infinite line
            if not segments_intersect(prev, curr, l1, l2):
                continue

            crossing_dir = "A->B" if last_side > 0 else "B->A"

            if line.direction_filter in ("A->B", "B->A") and crossing_dir != line.direction_filter:
                continue

            dedup_key = (line.line_id, track_id, crossing_dir)
            if dedup_key in self._counted_keys:
                continue

            self._counted_keys.add(dedup_key)
            midpoint = (0.5 * (prev[0] + curr[0]), 0.5 * (prev[1] + curr[1]))

            event = CrossingEvent(
                frame_index=frame_index,
                timestamp_sec=round(timestamp_sec, 3),
                line_id=line.line_id,
                line_name=line.name,
                track_id=track_id,
                class_name=class_name,
                crossing_direction=crossing_dir,
                movement_direction=movement_direction,
                crossing_point=midpoint,
            )
            self._events.append(event)
            self._total_crossings += 1
            new_events.append(event)

            stat = self._stats.setdefault(
                line.line_id, LineCounterStats(line_id=line.line_id, name=line.name)
            )
            stat.total += 1
            if crossing_dir == "A->B":
                stat.a_to_b += 1
            else:
                stat.b_to_a += 1
            stat.by_class[class_name] = stat.by_class.get(class_name, 0) + 1

        return new_events

    @property
    def lines(self) -> List[CountingLineConfig]:
        return list(self._lines)

    @property
    def stats(self) -> Dict[str, LineCounterStats]:
        return self._stats

    @property
    def events(self) -> List[CrossingEvent]:
        return list(self._events)

    @property
    def total_crossings(self) -> int:
        return self._total_crossings
