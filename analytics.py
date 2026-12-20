"""Real-time analytics aggregation, movement history logging, and CSV export engine."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from config import PERSON_CLASSES, VEHICLE_CLASSES
from counting import CrossingEvent, LineCounterStats
from direction import (
    ALL_DIRECTIONS,
    MOVING_DOWN,
    MOVING_LEFT,
    MOVING_RIGHT,
    MOVING_UP,
    STATIONARY,
    DirectionState,
    bucket_cardinal_direction,
)
from tracker import TrackedObject


@dataclass
class TrackSummary:
    """Cumulative movement profile for a unique tracked object ID."""

    track_id: int
    class_name: str
    first_seen_frame: int
    last_seen_frame: int
    first_seen_sec: float
    last_seen_sec: float
    frames_seen: int = 0
    total_distance_px: float = 0.0
    max_speed_px: float = 0.0
    speed_sum_px: float = 0.0
    last_center: Optional[Tuple[float, float]] = None
    last_direction: str = STATIONARY
    direction_counts: Counter = field(default_factory=Counter)

    @property
    def avg_speed_px(self) -> float:
        return round(self.speed_sum_px / max(1, self.frames_seen), 2)

    @property
    def dominant_direction(self) -> str:
        if not self.direction_counts:
            return self.last_direction
        total_obs = sum(self.direction_counts.values())
        moving_counts = {k: v for k, v in self.direction_counts.items() if k != STATIONARY}
        moving_total = sum(moving_counts.values())
        if moving_counts and (moving_total / max(1, total_obs)) >= 0.35:
            return max(moving_counts.items(), key=lambda kv: kv[1])[0]
        return STATIONARY


@dataclass
class FrameAnalyticsSnapshot:
    """Single-frame telemetry record stored for live UI cards and time-series charts."""

    frame_index: int
    timestamp_sec: float
    active_objects: int
    unique_objects: int
    active_people: int
    active_vehicles: int
    unique_people: int
    unique_vehicles: int
    moving_left: int
    moving_right: int
    moving_up: int
    moving_down: int
    stationary: int
    moving_total: int
    avg_speed_px: float
    fps: float
    device_label: str
    direction_breakdown: Dict[str, int] = field(default_factory=dict)


@dataclass
class ActivityLogEntry:
    """Human-readable recent activity item displayed in the dashboard."""

    timestamp_sec: float
    frame_index: int
    event_type: str  # "TRACK_NEW" | "LINE_CROSSING" | "DIRECTION"
    message: str


class AnalyticsEngine:
    """Aggregates real-time detection, tracking, direction, and counting telemetry."""

    def __init__(
        self,
        max_timeline_points: int = 5000,
        max_activity_log: int = 100,
        max_crossing_events: int = 5000,
        max_tracks: int = 5000,
    ) -> None:
        self._max_timeline_points = max(1, int(max_timeline_points))
        self._max_activity_log = max(1, int(max_activity_log))
        self._max_crossing_events = max(1, int(max_crossing_events))
        self._max_tracks = max(1, int(max_tracks))
        self.reset()

    def reset(self) -> None:
        self._tracks: Dict[int, TrackSummary] = {}
        self._timeline: Deque[FrameAnalyticsSnapshot] = deque(maxlen=self._max_timeline_points)
        self._activity_log: Deque[ActivityLogEntry] = deque(maxlen=self._max_activity_log)
        self._crossing_events: Deque[CrossingEvent] = deque(maxlen=self._max_crossing_events)
        self._line_stats: Dict[str, LineCounterStats] = {}
        self._total_detections: int = 0
        self._total_unique_objects: int = 0
        self._total_unique_people: int = 0
        self._total_unique_vehicles: int = 0
        self._cumulative_class_counts: Counter = Counter()
        self._cumulative_direction_obs: Counter = Counter({d: 0 for d in ALL_DIRECTIONS})
        self._latest_snapshot: Optional[FrameAnalyticsSnapshot] = None

    def _evict_oldest_tracks(self, protected_ids: set[int]) -> None:
        """Keep track summary dictionary bounded without evicting active or recoverable tracks."""
        overflow = len(self._tracks) - self._max_tracks
        if overflow <= 0:
            return
        candidates = sorted(
            (s for tid, s in self._tracks.items() if tid not in protected_ids),
            key=lambda s: (s.last_seen_frame, s.track_id),
        )
        for summary in candidates[:overflow]:
            del self._tracks[summary.track_id]

    def update(
        self,
        frame_index: int,
        timestamp_sec: float,
        tracks: List[TrackedObject],
        directions: Dict[int, DirectionState],
        new_crossings: List[CrossingEvent],
        line_stats: Dict[str, LineCounterStats],
        fps: float,
        device_label: str,
        raw_detection_count: Optional[int] = None,
        retained_track_ids: Optional[Iterable[int]] = None,
    ) -> FrameAnalyticsSnapshot:
        """Ingest one processed frame's outputs and update all analytics structures."""
        self._total_detections += (
            raw_detection_count if raw_detection_count is not None else len(tracks)
        )
        self._line_stats = line_stats

        dir_exact_now: Dict[str, int] = {d: 0 for d in ALL_DIRECTIONS}
        cardinal_now: Counter = Counter()
        active_people = 0
        active_vehicles = 0
        speed_values: List[float] = []

        for trk in tracks:
            d_state = directions.get(trk.track_id, DirectionState())
            d_label = d_state.label
            dir_exact_now[d_label] = dir_exact_now.get(d_label, 0) + 1
            cardinal_now[bucket_cardinal_direction(d_label)] += 1
            self._cumulative_direction_obs[d_label] += 1

            if trk.class_name in PERSON_CLASSES:
                active_people += 1
            elif trk.class_name in VEHICLE_CLASSES:
                active_vehicles += 1

            speed_values.append(d_state.speed_px_per_frame)

            summary = self._tracks.get(trk.track_id)
            if summary is None:
                summary = TrackSummary(
                    track_id=trk.track_id,
                    class_name=trk.class_name,
                    first_seen_frame=frame_index,
                    last_seen_frame=frame_index,
                    first_seen_sec=round(timestamp_sec, 3),
                    last_seen_sec=round(timestamp_sec, 3),
                    last_center=trk.center,
                    last_direction=d_label,
                )
                self._tracks[trk.track_id] = summary
                self._total_unique_objects += 1
                self._cumulative_class_counts[trk.class_name] += 1
                if trk.class_name in PERSON_CLASSES:
                    self._total_unique_people += 1
                elif trk.class_name in VEHICLE_CLASSES:
                    self._total_unique_vehicles += 1
                self._activity_log.appendleft(
                    ActivityLogEntry(
                        timestamp_sec=round(timestamp_sec, 2),
                        frame_index=frame_index,
                        event_type="TRACK_NEW",
                        message=f"Tracked #{trk.track_id} ({trk.class_name}) entered scene",
                    )
                )
            elif summary.class_name != trk.class_name:
                old_cls = summary.class_name
                if self._cumulative_class_counts[old_cls] > 0:
                    self._cumulative_class_counts[old_cls] -= 1
                    if self._cumulative_class_counts[old_cls] == 0:
                        del self._cumulative_class_counts[old_cls]
                self._cumulative_class_counts[trk.class_name] += 1
                if old_cls in PERSON_CLASSES and trk.class_name not in PERSON_CLASSES:
                    self._total_unique_people = max(0, self._total_unique_people - 1)
                elif old_cls not in PERSON_CLASSES and trk.class_name in PERSON_CLASSES:
                    self._total_unique_people += 1
                if old_cls in VEHICLE_CLASSES and trk.class_name not in VEHICLE_CLASSES:
                    self._total_unique_vehicles = max(0, self._total_unique_vehicles - 1)
                elif old_cls not in VEHICLE_CLASSES and trk.class_name in VEHICLE_CLASSES:
                    self._total_unique_vehicles += 1

            if summary.last_center is not None:
                step_dist = math.hypot(
                    trk.center[0] - summary.last_center[0],
                    trk.center[1] - summary.last_center[1],
                )
                summary.total_distance_px += step_dist

            summary.class_name = trk.class_name
            summary.last_seen_frame = frame_index
            summary.last_seen_sec = round(timestamp_sec, 3)
            summary.frames_seen += 1
            summary.last_center = trk.center
            summary.last_direction = d_label
            summary.direction_counts[d_label] += 1
            summary.speed_sum_px += d_state.speed_px_per_frame
            if d_state.speed_px_per_frame > summary.max_speed_px:
                summary.max_speed_px = d_state.speed_px_per_frame

        for ev in new_crossings:
            self._crossing_events.append(ev)
            self._activity_log.appendleft(
                ActivityLogEntry(
                    timestamp_sec=round(ev.timestamp_sec, 2),
                    frame_index=ev.frame_index,
                    event_type="LINE_CROSSING",
                    message=(
                        f"#{ev.track_id} ({ev.class_name}) crossed '{ev.line_name}' "
                        f"[{ev.crossing_direction}, {ev.movement_direction}]"
                    ),
                )
            )

        if len(self._tracks) > self._max_tracks:
            protected = {t.track_id for t in tracks}
            if retained_track_ids is not None:
                protected.update(retained_track_ids)
            self._evict_oldest_tracks(protected)

        unique_people = self._total_unique_people
        unique_vehicles = self._total_unique_vehicles
        stationary_now = dir_exact_now.get(STATIONARY, 0)
        moving_now = len(tracks) - stationary_now

        snapshot = FrameAnalyticsSnapshot(
            frame_index=frame_index,
            timestamp_sec=round(timestamp_sec, 3),
            active_objects=len(tracks),
            unique_objects=self._total_unique_objects,
            active_people=active_people,
            active_vehicles=active_vehicles,
            unique_people=unique_people,
            unique_vehicles=unique_vehicles,
            moving_left=cardinal_now[MOVING_LEFT],
            moving_right=cardinal_now[MOVING_RIGHT],
            moving_up=cardinal_now[MOVING_UP],
            moving_down=cardinal_now[MOVING_DOWN],
            stationary=stationary_now,
            moving_total=moving_now,
            avg_speed_px=round(sum(speed_values) / len(speed_values), 2) if speed_values else 0.0,
            fps=round(fps, 1),
            device_label=device_label,
            direction_breakdown=dir_exact_now,
        )
        self._timeline.append(snapshot)
        self._latest_snapshot = snapshot
        return snapshot

    @property
    def total_detections(self) -> int:
        return self._total_detections

    @property
    def unique_object_count(self) -> int:
        return self._total_unique_objects

    @property
    def latest_snapshot(self) -> Optional[FrameAnalyticsSnapshot]:
        return self._latest_snapshot

    @property
    def recent_activity(self) -> List[ActivityLogEntry]:
        return list(self._activity_log)

    @property
    def line_stats(self) -> Dict[str, LineCounterStats]:
        return self._line_stats

    def get_class_distribution(self) -> Dict[str, int]:
        """Cumulative count of unique tracked objects grouped by COCO class."""
        return dict(self._cumulative_class_counts.most_common())

    def get_direction_distribution(self, cumulative: bool = True) -> Dict[str, int]:
        """Return distribution across all 9 direction classifications."""
        if cumulative:
            return {d: int(self._cumulative_direction_obs.get(d, 0)) for d in ALL_DIRECTIONS}
        if self._latest_snapshot is None:
            return {d: 0 for d in ALL_DIRECTIONS}
        return dict(self._latest_snapshot.direction_breakdown)

    def get_tracks_dataframe(self) -> pd.DataFrame:
        """Return per-track summary table suitable for UI display and CSV export."""
        rows = []
        for s in sorted(self._tracks.values(), key=lambda x: x.track_id):
            rows.append(
                {
                    "track_id": s.track_id,
                    "class_name": s.class_name,
                    "dominant_direction": s.dominant_direction,
                    "last_direction": s.last_direction,
                    "frames_seen": s.frames_seen,
                    "first_seen_sec": s.first_seen_sec,
                    "last_seen_sec": s.last_seen_sec,
                    "total_distance_px": round(s.total_distance_px, 1),
                    "avg_speed_px_per_frame": s.avg_speed_px,
                    "max_speed_px_per_frame": round(s.max_speed_px, 2),
                }
            )
        return pd.DataFrame(rows)

    def get_timeline_dataframe(self) -> pd.DataFrame:
        """Return per-frame time-series analytics suitable for charts and CSV export."""
        rows = [
            {
                "frame_index": snap.frame_index,
                "timestamp_sec": snap.timestamp_sec,
                "active_objects": snap.active_objects,
                "unique_objects": snap.unique_objects,
                "active_people": snap.active_people,
                "active_vehicles": snap.active_vehicles,
                "moving_left": snap.moving_left,
                "moving_right": snap.moving_right,
                "moving_up": snap.moving_up,
                "moving_down": snap.moving_down,
                "stationary": snap.stationary,
                "moving_total": snap.moving_total,
                "avg_speed_px": snap.avg_speed_px,
                "fps": snap.fps,
                "device": snap.device_label,
            }
            for snap in self._timeline
        ]
        return pd.DataFrame(rows)

    def get_crossings_dataframe(self) -> pd.DataFrame:
        """Return virtual counting line crossing events as a DataFrame."""
        rows = [
            {
                "frame_index": ev.frame_index,
                "timestamp_sec": ev.timestamp_sec,
                "line_id": ev.line_id,
                "line_name": ev.line_name,
                "track_id": ev.track_id,
                "class_name": ev.class_name,
                "crossing_direction": ev.crossing_direction,
                "movement_direction": ev.movement_direction,
                "crossing_x": round(ev.crossing_point[0], 1),
                "crossing_y": round(ev.crossing_point[1], 1),
            }
            for ev in self._crossing_events
        ]
        return pd.DataFrame(rows)

    def export_csv(self, output_path: Path, kind: str = "tracks") -> Path:
        """Write analytics table ('tracks', 'timeline', or 'crossings') to CSV on disk."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "timeline":
            df = self.get_timeline_dataframe()
        elif kind == "crossings":
            df = self.get_crossings_dataframe()
        else:
            df = self.get_tracks_dataframe()
        df.to_csv(output_path, index=False, encoding="utf-8")
        return output_path
