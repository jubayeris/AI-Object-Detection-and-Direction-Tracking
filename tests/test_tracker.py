"""Unit tests for ByteTrack multi-object tracking, ID stability, and occlusion recovery."""

from __future__ import annotations

from typing import List

from config import TrackingConfig
from detector import Detection
from tracker import ByteTracker


def _make_det(
    cx: float,
    cy: float,
    w: float = 50.0,
    h: float = 80.0,
    conf: float = 0.85,
    class_id: int = 0,
    class_name: str = "person",
) -> Detection:
    x1, y1 = cx - w / 2.0, cy - h / 2.0
    x2, y2 = cx + w / 2.0, cy + h / 2.0
    return Detection(
        bbox=(x1, y1, x2, y2),
        confidence=conf,
        class_id=class_id,
        class_name=class_name,
        center=(cx, cy),
    )


def test_multi_object_tracking_and_id_consistency() -> None:
    """Track three objects moving simultaneously and verify stable, unique IDs across frames."""
    tracker = ByteTracker(TrackingConfig(min_hits=2, max_history=30))
    id_history_a: List[int] = []
    id_history_b: List[int] = []
    id_history_c: List[int] = []

    for frame in range(15):
        dets = [
            _make_det(100 + frame * 8, 120, class_id=0, class_name="person"),
            _make_det(600 - frame * 7, 300, w=90, h=55, class_id=2, class_name="car"),
            _make_det(350, 80 + frame * 6, w=70, h=90, class_id=5, class_name="bus"),
        ]
        tracks = tracker.update(dets)
        if frame >= 1:
            assert len(tracks) == 3
            by_cls = {t.class_name: t for t in tracks}
            id_history_a.append(by_cls["person"].track_id)
            id_history_b.append(by_cls["car"].track_id)
            id_history_c.append(by_cls["bus"].track_id)

    assert len(set(id_history_a)) == 1
    assert len(set(id_history_b)) == 1
    assert len(set(id_history_c)) == 1
    assert len({id_history_a[0], id_history_b[0], id_history_c[0]}) == 3


def test_temporary_occlusion_recovery_preserves_id() -> None:
    """A track that disappears for several frames must recover its original ID when re-detected."""
    tracker = ByteTracker(
        TrackingConfig(min_hits=2, track_buffer=15, match_thresh=0.25)
    )
    original_id = None

    for frame in range(22):
        cx = 100.0 + frame * 6.0
        cy = 240.0
        # Drop detections for 4 consecutive frames (temporary occlusion)
        if 8 <= frame <= 11:
            dets = []
        else:
            dets = [_make_det(cx, cy, w=60, h=90, conf=0.88)]

        tracks = tracker.update(dets)
        if frame == 5:
            assert len(tracks) == 1
            original_id = tracks[0].track_id
        if frame == 15:
            assert len(tracks) == 1
            assert tracks[0].track_id == original_id


def test_bytetrack_low_confidence_stage_two_association() -> None:
    """Confidence dip into ByteTrack's low-score tier must preserve ID without creating duplicates."""
    tracker = ByteTracker(
        TrackingConfig(
            track_high_thresh=0.45,
            track_low_thresh=0.15,
            new_track_thresh=0.50,
            min_hits=2,
        )
    )

    confirmed_id = None
    for frame in range(14):
        conf = 0.22 if 6 <= frame <= 9 else 0.85
        tracks = tracker.update([_make_det(150.0 + frame * 7.0, 200.0, conf=conf)])
        if frame == 3:
            confirmed_id = tracks[0].track_id
        if frame >= 3:
            assert len(tracks) == 1
            assert tracks[0].track_id == confirmed_id


def test_trajectory_history_bounded_length() -> None:
    """Movement history must accumulate centers and respect max_history limit."""
    tracker = ByteTracker(TrackingConfig(min_hits=1, max_history=10))
    last_tracks = []
    for frame in range(25):
        last_tracks = tracker.update([_make_det(80.0 + frame * 5.0, 180.0)])

    assert len(last_tracks) == 1
    assert len(last_tracks[0].history) == 10
    assert last_tracks[0].history[-1][0] > last_tracks[0].history[0][0]
