"""Multi-object tracking engine implementing ByteTrack with Kalman filtering.

Implements two-stage IoU + linear-assignment association (Zhang et al., ECCV 2022):
- Stage 1 matches high-confidence detections against confirmed and temporarily lost tracks.
- Stage 2 matches remaining unmatched active tracks against low-confidence detections to
  preserve consistent IDs through partial occlusions and motion blur.
- Unmatched tracks are propagated via a constant-velocity Kalman filter for `track_buffer`
  frames before retirement.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import TrackingConfig
from detector import Detection


def _bbox_to_cxcywh(bbox: Tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float64)


def _cxcywh_to_bbox(state: np.ndarray) -> Tuple[float, float, float, float]:
    cx, cy, w, h = float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3]))
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


def compute_iou_matrix(
    boxes_a: List[Tuple[float, float, float, float]],
    boxes_b: List[Tuple[float, float, float, float]],
) -> np.ndarray:
    """Compute pairwise Intersection-over-Union (IoU) matrix of shape (len(a), len(b))."""
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])

    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-6, inter / union, 0.0)


class BoxKalmanFilter:
    """Constant-velocity 8-state Kalman filter tracking [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, initial_bbox: Tuple[float, float, float, float]) -> None:
        z = _bbox_to_cxcywh(initial_bbox)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = z

        # State transition matrix (dt = 1 frame)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        # Measurement matrix (we observe [cx, cy, w, h])
        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0

        # Initial covariance: higher uncertainty on unobserved velocities
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 200.0, 200.0, 50.0, 50.0]).astype(np.float64)

        # Process noise & measurement noise
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.05, 0.05]).astype(np.float64)
        self.R = np.diag([4.0, 4.0, 8.0, 8.0]).astype(np.float64)
        self._I = np.eye(8, dtype=np.float64)

    def predict(self) -> Tuple[float, float, float, float]:
        # Mildly damp size velocities to prevent runaway box expansion while occluded
        self.x[6] *= 0.8
        self.x[7] *= 0.8
        self.x = self.F @ self.x
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        return _cxcywh_to_bbox(self.x)

    def update(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        z = _bbox_to_cxcywh(bbox)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        # Solve S @ K.T = H @ P.T instead of explicit matrix inversion for numerical stability
        K = np.linalg.solve(S, self.H @ self.P.T).T
        self.x = self.x + K @ y
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])
        # Joseph form preserves symmetry and positive semi-definiteness across long streams
        i_kh = self._I - K @ self.H
        self.P = i_kh @ self.P @ i_kh.T + K @ self.R @ K.T
        return _cxcywh_to_bbox(self.x)

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return _cxcywh_to_bbox(self.x)


@dataclass
class TrackedObject:
    """Public snapshot of a confirmed tracked object for downstream direction/counting/UI."""

    track_id: int
    bbox: Tuple[float, float, float, float]
    center: Tuple[float, float]
    confidence: float
    class_id: int
    class_name: str
    history: List[Tuple[float, float]]
    hits: int
    age: int
    time_since_update: int
    velocity: Tuple[float, float] = (0.0, 0.0)


@dataclass
class _InternalTrack:
    track_id: int
    kf: BoxKalmanFilter
    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    max_history: int
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    is_confirmed: bool = False
    state: str = "active"  # "active" | "lost" | "removed"
    history: Deque[Tuple[float, float]] = field(default_factory=deque)
    class_votes: Counter = field(default_factory=Counter)
    class_names: Dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.history = deque(maxlen=self.max_history)
        self.history.append(self.center)
        self.class_votes[self.class_id] += max(0.1, float(self.confidence))
        self.class_names[self.class_id] = self.class_name

    @property
    def center(self) -> Tuple[float, float]:
        return (0.5 * (self.bbox[0] + self.bbox[2]), 0.5 * (self.bbox[1] + self.bbox[3]))

    def predict(self) -> Tuple[float, float, float, float]:
        self.age += 1
        self.time_since_update += 1
        self.bbox = self.kf.predict()
        return self.bbox

    def update(self, det: Detection, min_hits: int) -> None:
        self.kf.update(det.bbox)
        # Keep raw detection bbox for crisp visual alignment while Kalman tracks smooth motion
        self.bbox = det.bbox
        self.confidence = det.confidence
        # Confidence-weighted majority voting prevents single noisy frames from mutating track class
        self.class_votes[det.class_id] += max(0.1, float(det.confidence))
        self.class_names[det.class_id] = det.class_name
        dominant_cls = max(self.class_votes.items(), key=lambda kv: kv[1])[0]
        self.class_id = dominant_cls
        self.class_name = self.class_names.get(dominant_cls, det.class_name)
        self.hits += 1
        self.time_since_update = 0
        self.state = "active"
        if self.hits >= min_hits:
            self.is_confirmed = True
        self.history.append(det.center)

    def to_public(self) -> TrackedObject:
        return TrackedObject(
            track_id=self.track_id,
            bbox=self.bbox,
            center=self.center,
            confidence=self.confidence,
            class_id=self.class_id,
            class_name=self.class_name,
            history=list(self.history),
            hits=self.hits,
            age=self.age,
            time_since_update=self.time_since_update,
            velocity=(float(self.kf.x[4]), float(self.kf.x[5])),
        )


def _linear_assignment(
    tracks: List[_InternalTrack],
    detections: List[Detection],
    min_iou: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Solve optimal track-to-detection assignment using IoU cost and class affinity."""
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    iou_mat = compute_iou_matrix([t.bbox for t in tracks], [d.bbox for d in detections])
    # Assign a huge sentinel cost to below-threshold pairs so an ineligible zero-overlap
    # same-class detection can never displace an eligible overlapping detection.
    ineligible_cost = 1e6
    cost_mat = np.full(iou_mat.shape, ineligible_cost, dtype=np.float64)

    for t_idx, trk in enumerate(tracks):
        for d_idx, det in enumerate(detections):
            if iou_mat[t_idx, d_idx] >= min_iou:
                penalty = 0.15 if trk.class_id != det.class_id else 0.0
                cost_mat[t_idx, d_idx] = (1.0 - iou_mat[t_idx, d_idx]) + penalty

    row_ind, col_ind = linear_sum_assignment(cost_mat)

    matches: List[Tuple[int, int]] = []
    matched_tracks = set()
    matched_dets = set()

    for r, c in zip(row_ind, col_ind):
        if iou_mat[r, c] >= min_iou:
            matches.append((int(r), int(c)))
            matched_tracks.add(int(r))
            matched_dets.add(int(c))

    unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_tracks]
    unmatched_dets = [i for i in range(len(detections)) if i not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets


class ByteTracker:
    """ByteTrack multi-object tracker maintaining stable IDs and movement trajectories."""

    def __init__(self, config: Optional[TrackingConfig] = None) -> None:
        cfg = config or TrackingConfig()
        cfg.validate()
        self.config = cfg
        self._next_id: int = 1
        self._tracks: List[_InternalTrack] = []
        self._frame_count: int = 0

    def reset(self) -> None:
        """Clear all active and lost tracks and restart ID numbering."""
        self._tracks.clear()
        self._next_id = 1
        self._frame_count = 0

    def update_config(self, config: TrackingConfig) -> None:
        """Validate and apply updated tracking settings, resizing existing trail buffers."""
        config.validate()
        self.config = config
        for trk in self._tracks:
            if trk.history.maxlen != config.max_history:
                trk.history = deque(trk.history, maxlen=config.max_history)
            trk.max_history = config.max_history

    def update(self, detections: List[Detection]) -> List[TrackedObject]:
        """Update tracker state with current frame detections and return confirmed active tracks."""
        self._frame_count += 1

        # Separate detections into high-confidence and low-confidence tiers (core ByteTrack design)
        high_dets: List[Detection] = []
        low_dets: List[Detection] = []
        for det in detections:
            if det.confidence >= self.config.track_high_thresh:
                high_dets.append(det)
            elif det.confidence >= self.config.track_low_thresh:
                low_dets.append(det)

        # Predict new locations for all existing tracks via Kalman filter
        for trk in self._tracks:
            trk.predict()

        confirmed_pool = [t for t in self._tracks if t.is_confirmed and t.state in ("active", "lost")]
        unconfirmed_pool = [t for t in self._tracks if not t.is_confirmed]

        # Stage 1: Match confirmed (active + lost) tracks with high-confidence detections
        matches_1, unmatched_conf_idx, unmatched_high_idx = _linear_assignment(
            confirmed_pool, high_dets, min_iou=self.config.match_thresh
        )
        for t_idx, d_idx in matches_1:
            confirmed_pool[t_idx].update(high_dets[d_idx], self.config.min_hits)

        # Stage 2: Match remaining unmatched ACTIVE confirmed tracks with low-confidence detections
        rem_active = [confirmed_pool[i] for i in unmatched_conf_idx if confirmed_pool[i].state == "active"]
        rem_lost = [confirmed_pool[i] for i in unmatched_conf_idx if confirmed_pool[i].state == "lost"]

        matches_2, unmatched_active_idx, _ = _linear_assignment(
            rem_active, low_dets, min_iou=self.config.second_match_thresh
        )
        for t_idx, d_idx in matches_2:
            rem_active[t_idx].update(low_dets[d_idx], self.config.min_hits)

        for idx in unmatched_active_idx:
            rem_active[idx].state = "lost"

        # Stage 3: Match remaining high-confidence detections with unconfirmed tracks
        rem_high_dets = [high_dets[i] for i in unmatched_high_idx]
        matches_3, unmatched_unconf_idx, final_unmatched_high_idx = _linear_assignment(
            unconfirmed_pool, rem_high_dets, min_iou=self.config.match_thresh
        )
        for t_idx, d_idx in matches_3:
            unconfirmed_pool[t_idx].update(rem_high_dets[d_idx], self.config.min_hits)

        for idx in unmatched_unconf_idx:
            if unconfirmed_pool[idx].time_since_update > self.config.tentative_buffer:
                unconfirmed_pool[idx].state = "removed"

        # Spawn new tracks for remaining high-confidence detections exceeding new_track_thresh
        for d_idx in final_unmatched_high_idx:
            det = rem_high_dets[d_idx]
            if det.confidence >= self.config.new_track_thresh:
                new_trk = _InternalTrack(
                    track_id=self._next_id,
                    kf=BoxKalmanFilter(det.bbox),
                    bbox=det.bbox,
                    confidence=det.confidence,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    max_history=self.config.max_history,
                    is_confirmed=(self.config.min_hits <= 1),
                )
                self._next_id += 1
                self._tracks.append(new_trk)

        # Retire tracks that exceeded the occlusion buffer
        for trk in rem_lost:
            if trk.time_since_update > self.config.track_buffer:
                trk.state = "removed"
        for idx in unmatched_active_idx:
            if rem_active[idx].time_since_update > self.config.track_buffer:
                rem_active[idx].state = "removed"

        self._tracks = [t for t in self._tracks if t.state != "removed"]

        # Return confirmed tracks matched on the current frame, sorted by track_id
        active_confirmed = [
            t.to_public()
            for t in self._tracks
            if t.is_confirmed and t.state == "active" and t.time_since_update == 0
        ]
        active_confirmed.sort(key=lambda item: item.track_id)
        return active_confirmed

    @property
    def active_track_count(self) -> int:
        return sum(1 for t in self._tracks if t.is_confirmed and t.state == "active")

    @property
    def lost_track_count(self) -> int:
        return sum(1 for t in self._tracks if t.is_confirmed and t.state == "lost")

    @property
    def retained_track_ids(self) -> Set[int]:
        """IDs of all tracks currently retained (active, lost, and tentative within buffer)."""
        return {t.track_id for t in self._tracks}
