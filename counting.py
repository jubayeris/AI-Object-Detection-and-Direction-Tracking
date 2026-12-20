"""Virtual counting line engine with exact 2D segment intersection and duplicate-count prevention."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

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


def _cross_2d(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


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

    def __init__(self, lines: Optional[List[CountingLineConfig]] = None) -> None:
        self._lines: List[CountingLineConfig] = list(lines) if lines is not None else []
        self._prev_positions: Dict[int, Tuple[float, float]] = {}
        # Strict deduplication key: (line_id, track_id, crossing_direction)
        self._counted_keys: Set[Tuple[str, int, str]] = set()
        self._stats: Dict[str, LineCounterStats] = {}
        self._events: List[CrossingEvent] = []
        self._sync_stats()

    def _sync_stats(self) -> None:
        for line in self._lines:
            if line.line_id not in self._stats:
                self._stats[line.line_id] = LineCounterStats(line_id=line.line_id, name=line.name)
            else:
                self._stats[line.line_id].name = line.name

    def update_lines(self, lines: List[CountingLineConfig]) -> None:
        self._lines = list(lines)
        self._sync_stats()

    def reset(self) -> None:
        self._prev_positions.clear()
        self._counted_keys.clear()
        self._events.clear()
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
        """Check whether `track_id` crossed any enabled counting line on this step."""
        curr = (float(center[0]), float(center[1]))
        prev = self._prev_positions.get(track_id)
        self._prev_positions[track_id] = curr

        if prev is None or (abs(curr[0] - prev[0]) < 1e-6 and abs(curr[1] - prev[1]) < 1e-6):
            return []

        new_events: List[CrossingEvent] = []

        for line in self._lines:
            if not line.enabled:
                continue

            l1, l2 = self.get_pixel_endpoints(line, frame_width, frame_height)
            if not segments_intersect(prev, curr, l1, l2):
                continue

            # Determine which side of directed line l1->l2 the object moved from and to
            prev_side = _cross_2d(l1, l2, prev)
            curr_side = _cross_2d(l1, l2, curr)

            # Ignore grazing touches that stay on the same side without crossing
            if prev_side == 0.0 and curr_side == 0.0:
                continue
            if (prev_side > 0 and curr_side > 0) or (prev_side < 0 and curr_side < 0):
                continue

            # Convention: positive -> negative is "A->B", negative -> positive is "B->A"
            if prev_side > 0 or curr_side < 0:
                crossing_dir = "A->B"
            else:
                crossing_dir = "B->A"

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
        return len(self._events)
