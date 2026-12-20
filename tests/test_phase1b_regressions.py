"""Regression tests for Phase 1B engineering fixes across counting, direction, tracking, video, and sessions."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from analytics import AnalyticsEngine
from config import AppConfig, CountingLineConfig, DirectionConfig, TrackingConfig
from counting import CountingEngine
from detector import Detection, _validate_model_name
from direction import (
    MOVING_DOWN,
    MOVING_LEFT,
    MOVING_LOWER_LEFT,
    MOVING_LOWER_RIGHT,
    MOVING_RIGHT,
    MOVING_UP,
    MOVING_UPPER_LEFT,
    MOVING_UPPER_RIGHT,
    STATIONARY,
    DirectionEstimator,
    DirectionState,
    classify_angle_to_direction,
)
from tracker import BoxKalmanFilter, ByteTracker, TrackedObject
from utils.session import (
    cleanup_registered_resources,
    consume_live_reset_flag,
    register_resource,
    register_temp_dir,
    request_live_start,
    request_live_stop,
    reset_analytics_video_state,
    should_throttle_metrics_update,
)
from utils.visualization import FrameVisualizer
from video_processor import ManagedVideoReader, VideoPipeline, _SafeVideoWriter


def _det(
    cx: float,
    cy: float,
    w: float = 40.0,
    h: float = 60.0,
    conf: float = 0.85,
    class_id: int = 0,
    class_name: str = "person",
) -> Detection:
    return Detection(
        bbox=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
        confidence=conf,
        class_id=class_id,
        class_name=class_name,
        center=(cx, cy),
    )


def _write_indexed_video(path: Path, num_frames: int = 24, fps: float = 20.0) -> Path:
    """Create a deterministic MP4 with 5 high-contrast binary bands encoding the 0-based frame index."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (160, 120))
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            for bit in range(5):
                if (idx >> bit) & 1:
                    x0 = bit * 32
                    frame[:, x0 : x0 + 32, :] = 255
            writer.write(frame)
    finally:
        writer.release()
    return path


def _decode_frame_index(frame: np.ndarray) -> int:
    """Decode the 5-bit frame index encoded by ``_write_indexed_video`` (immune to adjacent drift)."""
    idx = 0
    for bit in range(5):
        band_mean = float(frame[40:80, bit * 32 + 8 : bit * 32 + 24, :].mean())
        if band_mean > 127.0:
            idx |= 1 << bit
    return idx


# ---------------------------------------------------------------------------
# 2B: Counting line update invalidation, resolution change, pruning & capping
# ---------------------------------------------------------------------------
def test_update_lines_moved_geometry_recomputes_previous_position() -> None:
    """Moving an enabled line from y=50 to y=70 catches (50,60)->(50,80) instead of skipping it."""
    line_v1 = CountingLineConfig("h", "Line", start_norm=(0.1, 0.5), end_norm=(0.9, 0.5), enabled=True)
    engine = CountingEngine([line_v1])

    # Frame 1: track 1 at (50, 60) -> strictly side A relative to y=50
    assert engine.update(1, (50, 60), "person", "Moving Down", 100, 100, 1, 0.1) == []

    # Move line to y=70 while keeping same line_id
    line_v2 = CountingLineConfig("h", "Line", start_norm=(0.1, 0.7), end_norm=(0.9, 0.7), enabled=True)
    engine.update_lines([line_v2])

    # Frame 2: track 1 moves to (50, 80) -> crosses moved line y=70 from side B -> side A
    evs = engine.update(1, (50, 80), "person", "Moving Down", 100, 100, 2, 0.2)
    assert len(evs) == 1
    assert evs[0].crossing_direction == "B->A"


def test_update_lines_disable_reenable_and_remove_preserve_stats() -> None:
    """Disabling/re-enabling never fires retroactive crossings; removed lines clear side state."""
    line = CountingLineConfig("h", "Gate", start_norm=(0.0, 0.5), end_norm=(1.0, 0.5), enabled=True)
    engine = CountingEngine([line])

    engine.update(1, (50, 20), "car", "Moving Down", 100, 100, 1, 0.1)
    assert len(engine.update(1, (50, 80), "car", "Moving Down", 100, 100, 2, 0.2)) == 1
    assert engine.stats["h"].total == 1

    # Disable, move track 2 across the line while disabled, re-enable, then move farther on same side
    disabled = CountingLineConfig("h", "Gate", start_norm=(0.0, 0.5), end_norm=(1.0, 0.5), enabled=False)
    engine.update_lines([disabled])
    assert engine.update(2, (50, 20), "car", "Moving Down", 100, 100, 3, 0.3) == []
    assert engine.update(2, (50, 80), "car", "Moving Down", 100, 100, 4, 0.4) == []
    engine.update_lines([line])
    assert engine.update(2, (50, 90), "car", "Moving Down", 100, 100, 5, 0.5) == []
    assert engine.stats["h"].total == 1  # No retroactive false count

    # Removing line clears cached sides while preserving historical stats
    engine.update_lines([])
    assert engine._last_sides == {}
    assert engine.stats["h"].total == 1


def test_counting_resolution_change_and_prune_and_event_cap() -> None:
    """Resolution change clears pixel state; prune drops retired tracks; max_events keeps total accurate."""
    line = CountingLineConfig("h", "Gate", start_norm=(0.0, 0.5), end_norm=(1.0, 0.5), enabled=True)
    engine = CountingEngine([line], max_events=2)

    for tid in range(1, 5):
        engine.update(tid, (50, 20), "car", "Moving Down", 100, 100, tid, tid * 0.1)
        engine.update(tid, (50, 80), "car", "Moving Down", 100, 100, tid + 10, tid * 0.2)

    assert engine.total_crossings == 4
    assert len(engine.events) == 2

    pruned = engine.prune_tracks(active_track_ids={4})
    assert pruned == 3
    assert set(engine._prev_positions.keys()) == {4}
    assert all(k[1] == 4 for k in engine._last_sides)
    assert all(k[1] == 4 for k in engine._counted_keys)
    assert engine.total_crossings == 4

    # Resolution change clears stale pixel history cleanly
    engine.update(4, (200, 10), "car", "Moving Down", 400, 200, 99, 9.9)
    assert engine._last_frame_dims == (400, 200)
    assert engine.total_crossings == 4


# ---------------------------------------------------------------------------
# 3A: ManagedVideoReader seeking accuracy & _SafeVideoWriter safety
# ---------------------------------------------------------------------------
def test_managed_video_reader_sequential_seek_and_cleanup(tmp_path: Path) -> None:
    """Sequential reads, no-op seeks, forward/backward seeks land accurately and release handle."""
    video = _write_indexed_video(tmp_path / "indexed.mp4", num_frames=24, fps=20.0)

    with ManagedVideoReader(video) as reader:
        assert reader.is_opened
        assert reader.source_fps == pytest.approx(20.0, abs=0.1)

        ok1, f1, idx1, ts1 = reader.read_next()
        assert ok1 and f1 is not None and idx1 == 1
        assert ts1 == pytest.approx(1 / 20.0)
        assert _decode_frame_index(f1) == 0

        # No-op seek at cursor
        assert reader.seek(1) == 1
        # Forward seek to non-keyframe frame 13
        ok13, f13 = reader.read_frame_at(13)
        assert ok13 and f13 is not None
        assert _decode_frame_index(f13) == 13
        assert reader.cursor == 14

        # Backward seek to frame 4
        ok4, f4 = reader.read_frame_at(4)
        assert ok4 and f4 is not None
        assert _decode_frame_index(f4) == 4
        assert reader.cursor == 5

        # Seeking past end cleanly hits EOF
        reader.seek(24)
        ok_eof, f_eof, _, _ = reader.read_next()
        assert not ok_eof and f_eof is None

    assert not reader.is_opened
    reader.close()  # Idempotent close


def test_safe_video_writer_guards_and_fallback_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_SafeVideoWriter rejects invalid dims, closed writes, and failed fallback writers."""
    with pytest.raises(ValueError):
        _SafeVideoWriter(tmp_path / "bad.mp4", 24.0, 0, 100)

    out = tmp_path / "ok.mp4"
    writer = _SafeVideoWriter(out, 24.0, 160, 120)
    assert writer.is_opened
    writer.write_bgr(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.close()
    assert not writer.is_opened
    assert out.exists() and out.stat().st_size > 0
    with pytest.raises(RuntimeError):
        writer.write_bgr(np.zeros((120, 160, 3), dtype=np.uint8))

    # Simulate both imageio and OpenCV failing to open
    import imageio.v2 as imageio_v2

    monkeypatch.setattr(imageio_v2, "get_writer", lambda *a, **kw: (_ for _ in ()).throw(OSError("no ffmpeg")))
    monkeypatch.setattr(
        cv2,
        "VideoWriter",
        lambda *a, **kw: SimpleNamespace(isOpened=lambda: False, release=lambda: None),
    )
    with pytest.raises(RuntimeError, match="Unable to open video writer"):
        _SafeVideoWriter(tmp_path / "fail.mp4", 24.0, 160, 120)


# ---------------------------------------------------------------------------
# 3B & 3F: Live session stability, throttling & resource cleanup registry
# ---------------------------------------------------------------------------
def test_live_session_state_preserves_across_overlay_changes() -> None:
    """Session resets only on start or camera-spec change, never on overlay toggles."""
    state: dict = {"live_running": False}
    request_live_start(state, camera_index=0)
    assert state["live_running"] is True
    assert consume_live_reset_flag(state, (0, 1280, 720, 30)) is True

    # Subsequent rerun with same camera spec (e.g., overlay checkbox toggled) -> NO reset
    assert consume_live_reset_flag(state, (0, 1280, 720, 30)) is False

    # Changing camera resolution/index -> reset
    assert consume_live_reset_flag(state, (1, 1280, 720, 30)) is True

    request_live_stop(state)
    assert state["live_running"] is False
    request_live_start(state, camera_index=1)
    assert consume_live_reset_flag(state, (1, 1280, 720, 30)) is True

    assert should_throttle_metrics_update(10.0, 10.1, 0.25) is False
    assert should_throttle_metrics_update(10.0, 10.26, 0.25) is True


def test_resource_registry_closes_handles_and_temp_dirs() -> None:
    """cleanup_registered_resources closes tracked handles and deletes managed temp dirs."""
    closed = {"flag": False}

    class DummyHandle:
        def close(self) -> None:
            closed["flag"] = True

    handle = DummyHandle()
    tdir = Path(tempfile.mkdtemp(prefix="visiontrack_"))
    register_resource(handle)
    register_temp_dir(tdir)
    cleanup_registered_resources()
    assert closed["flag"] is True
    assert not tdir.exists()


# ---------------------------------------------------------------------------
# 3C: Direction label <-> arrow vector consistency & diagonal_sector_deg
# ---------------------------------------------------------------------------
def test_direction_label_and_vector_consistent_during_reversal_and_stop() -> None:
    """During voting windows on reversal or pause, label, angle_deg, and (dx, dy) never contradict."""
    cfg = DirectionConfig(
        min_displacement_px=6.0,
        stationary_hysteresis_px=3.5,
        window_size=4,
        ema_alpha=0.7,
        smoothing_frames=3,
    )
    est = DirectionEstimator(cfg)

    pts = [(100 + i * 10, 200) for i in range(10)]  # steady Right
    pts += [(190, 200 + i * 12) for i in range(1, 10)]  # abrupt turn Down
    pts += [(190, 308)] * 12  # stop

    for frame_idx, pt in enumerate(pts, start=1):
        st = est.update(1, pt, frame_index=frame_idx)
        if st.is_moving:
            assert st.label != STATIONARY
            assert math.hypot(st.dx, st.dy) > 0.0
            assert classify_angle_to_direction(st.angle_deg) == st.label
            assert classify_angle_to_direction(math.degrees(math.atan2(st.dy, st.dx))) == st.label
        else:
            assert st.label == STATIONARY
            assert st.angle_deg == 0.0
            assert st.dx == 0.0 and st.dy == 0.0


def test_direction_sector_boundaries_and_diagonal_sector_deg() -> None:
    """All 8 sector boundaries map accurately and diagonal_sector_deg reshapes sectors."""
    assert classify_angle_to_direction(0.0) == MOVING_RIGHT
    assert classify_angle_to_direction(22.4) == MOVING_RIGHT
    assert classify_angle_to_direction(22.5) == MOVING_LOWER_RIGHT
    assert classify_angle_to_direction(67.5) == MOVING_DOWN
    assert classify_angle_to_direction(112.5) == MOVING_LOWER_LEFT
    assert classify_angle_to_direction(157.5) == MOVING_LEFT
    assert classify_angle_to_direction(-157.6) == MOVING_LEFT
    assert classify_angle_to_direction(-157.5) == MOVING_UPPER_LEFT
    assert classify_angle_to_direction(-112.5) == MOVING_UP
    assert classify_angle_to_direction(-67.5) == MOVING_UPPER_RIGHT

    # Widening diagonal sectors to 60 deg puts 18 deg in Lower-Right (cardinal half = 15 deg)
    assert classify_angle_to_direction(18.0, diagonal_sector_deg=60.0) == MOVING_LOWER_RIGHT
    assert classify_angle_to_direction(14.0, diagonal_sector_deg=60.0) == MOVING_RIGHT


def test_visualizer_roi_hud_narrow_frame_and_empty_guard() -> None:
    """FrameVisualizer handles empty frames, tiny frames, stationary dots, and moving arrows safely."""
    vis = FrameVisualizer()
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert vis.draw(empty, [], {}, [], {}) is empty

    tiny = np.zeros((90, 140, 3), dtype=np.uint8)
    line = CountingLineConfig("h", "Very Long Line Name", (0.1, 0.5), (0.9, 0.5), enabled=True)
    trk = TrackedObject(
        track_id=1,
        bbox=(20, 20, 60, 60),
        center=(40, 40),
        confidence=0.9,
        class_id=0,
        class_name="person",
        history=[(30, 40), (40, 40)],
        hits=3,
        age=3,
        time_since_update=0,
    )
    out = vis.draw(
        tiny,
        [trk],
        {1: DirectionState(label=MOVING_RIGHT, angle_deg=0.0, dx=0.0, dy=0.0, is_moving=True)},
        [line],
        {},
        fps=30.0,
        device_label="CPU",
        in_place=False,
    )
    assert out.shape == tiny.shape
    assert not np.array_equal(out, tiny)


# ---------------------------------------------------------------------------
# 3D: Frame-based direction pruning & short vs long tracking gaps
# ---------------------------------------------------------------------------
def test_direction_pruning_uses_frames_not_track_updates() -> None:
    """With 25 active objects per frame, an occluded track survives within max_idle_frames."""
    est = DirectionEstimator(DirectionConfig(window_size=5, smoothing_frames=3))
    # Frame 1: track 99 seen alongside 25 other tracks
    est.update(99, (100, 100), frame_index=1)
    for frame in range(1, 45):
        for tid in range(1, 26):
            est.update(tid, (100 + frame * 2, 100 + tid), frame_index=frame)

    # 44 * 25 = 1100 update calls (> old 600 step bug!), yet only 43 frames elapsed
    pruned = est.prune_stale(active_track_ids=range(1, 26), max_idle_frames=60, current_frame=44)
    assert pruned == 0
    assert 99 in est._memory

    # Past 60 idle frames, track 99 is cleanly evicted
    pruned_later = est.prune_stale(active_track_ids=range(1, 26), max_idle_frames=60, current_frame=70)
    assert pruned_later == 1
    assert 99 not in est._memory


def test_direction_short_gap_preserves_and_long_gap_resets() -> None:
    """Short occlusion keeps committed direction; long gap resets to avoid bogus jump vectors."""
    cfg = DirectionConfig(min_displacement_px=6.0, window_size=4, ema_alpha=0.6, smoothing_frames=2)
    est = DirectionEstimator(cfg)
    for f in range(1, 10):
        est.update(1, (100 + f * 10, 100), frame_index=f)
    assert est.update(1, (200, 100), frame_index=10).label == MOVING_RIGHT

    # Short 3-frame gap -> retains Moving Right
    short_after = est.update(1, (230, 100), frame_index=13)
    assert short_after.label == MOVING_RIGHT

    # Long 25-frame gap -> resets cleanly to Stationary instead of fake displacement jump
    long_after = est.update(1, (230, 350), frame_index=38)
    assert long_after.label == STATIONARY
    assert long_after.is_moving is False


# ---------------------------------------------------------------------------
# 3E: TrackingConfig validation & track_high_thresh respected in VideoPipeline
# ---------------------------------------------------------------------------
def test_tracking_config_validation() -> None:
    """Invalid tracking thresholds raise ValueError instead of silently misbehaving."""
    with pytest.raises(ValueError):
        TrackingConfig(track_low_thresh=0.5, track_high_thresh=0.5).validate()
    with pytest.raises(ValueError):
        TrackingConfig(track_low_thresh=0.6, track_high_thresh=0.4).validate()
    with pytest.raises(ValueError):
        TrackingConfig(match_thresh=0.0).validate()
    with pytest.raises(ValueError):
        TrackingConfig(track_buffer=-1).validate()
    with pytest.raises(ValueError):
        TrackingConfig(min_hits=0).validate()
    with pytest.raises(ValueError):
        ByteTracker(TrackingConfig(track_low_thresh=0.7, track_high_thresh=0.2))


def test_pipeline_respects_user_track_high_thresh() -> None:
    """VideoPipeline must NOT overwrite user-configured track_high_thresh with detection.confidence."""
    seen_confs = []

    class StubDetector:
        device_label = "Stub"

        def update_config(self, cfg) -> None:
            pass

        def detect(self, frame, conf_override=None):
            seen_confs.append(conf_override)
            # Single detection with conf=0.50: ABOVE detection.confidence (0.35),
            # BELOW track_high_thresh (0.70) -> must NOT spawn a new track!
            return [_det(100, 100, conf=0.50)]

        def release(self) -> None:
            pass

    cfg = AppConfig()
    cfg.detection.confidence = 0.35
    cfg.tracking.track_low_thresh = 0.12
    cfg.tracking.track_high_thresh = 0.70
    cfg.tracking.new_track_thresh = 0.40  # Below 0.50 so ONLY track_high_thresh=0.70 blocks spawning
    cfg.tracking.min_hits = 1

    pipeline = VideoPipeline(config=cfg, detector=StubDetector())
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    res = pipeline.process_frame(frame, annotate=False)

    assert pipeline.tracker.config.track_high_thresh == pytest.approx(0.70)
    assert seen_confs[-1] == pytest.approx(0.12)
    assert res.tracks == []  # conf=0.50 was treated as low-tier, proving 0.70 was respected


# ---------------------------------------------------------------------------
# 3F & 4: Analytics bounds, tracker stability, Kalman PSD, model name guard
# ---------------------------------------------------------------------------
def test_analytics_engine_bounds_memory_while_keeping_totals() -> None:
    """AnalyticsEngine evicts old inactive tracks beyond max_tracks while preserving lifetime KPIs."""
    eng = AnalyticsEngine(max_tracks=3, max_crossing_events=2)
    for tid in range(1, 7):
        trk = TrackedObject(
            track_id=tid,
            bbox=(10, 10, 30, 30),
            center=(20, 20),
            confidence=0.9,
            class_id=0 if tid % 2 else 2,
            class_name="person" if tid % 2 else "car",
            history=[(20, 20)],
            hits=2,
            age=2,
            time_since_update=0,
        )
        snap = eng.update(tid, tid * 0.1, [trk], {tid: DirectionState()}, [], {}, 30.0, "CPU")

    assert len(eng._tracks) == 3
    assert eng.unique_object_count == 6
    assert snap.unique_people == 3
    assert snap.unique_vehicles == 3


def test_tracker_class_voting_tentative_grace_and_kalman_psd() -> None:
    """Single noisy misclassification cannot flip track class; tentative tracks survive flicker."""
    tracker = ByteTracker(TrackingConfig(min_hits=2, tentative_buffer=2, track_buffer=5))

    # Tentative track survives 1 missed frame
    tracker.update([_det(100, 100, class_id=5, class_name="bus")])
    tracker.update([])  # 1-frame flicker
    confirmed = tracker.update([_det(102, 100, class_id=5, class_name="bus")])
    assert len(confirmed) == 1
    assert confirmed[0].class_name == "bus"
    assert confirmed[0].track_id in tracker.retained_track_ids

    # Build strong 'bus' votes then inject a single 'truck' detection
    for f in range(5):
        out = tracker.update([_det(104 + f * 2, 100, conf=0.90, class_id=5, class_name="bus")])
    out = tracker.update([_det(114, 100, conf=0.45, class_id=7, class_name="truck")])
    assert out[0].class_name == "bus"

    # Kalman covariance remains symmetric positive semi-definite across 200 updates
    kf = BoxKalmanFilter((10.0, 20.0, 60.0, 100.0))
    for i in range(200):
        kf.predict()
        kf.update((10.0 + i, 20.0, 60.0 + i, 100.0))
    assert np.allclose(kf.P, kf.P.T, atol=1e-8)
    assert np.all(np.linalg.eigvalsh(kf.P) >= -1e-9)


def test_validate_model_name_rejects_traversal() -> None:
    """Model loader rejects path traversal and non-.pt filenames."""
    assert _validate_model_name("yolo11n.pt") == "yolo11n.pt"
    for bad in ("../evil.pt", "sub/yolo11n.pt", "C:\\evil.pt", "weights.bin", ""):
        with pytest.raises(ValueError):
            _validate_model_name(bad)


# ---------------------------------------------------------------------------
# CodeRabbit Review-Driven Regression Tests
# ---------------------------------------------------------------------------
def test_normalize_fps_preserves_valid_low_and_high_fps() -> None:
    """_normalize_fps preserves finite positive FPS (including 1.0 and 300.0) and replaces invalid."""
    from video_processor import _normalize_fps

    assert _normalize_fps(1.0) == 1.0
    assert _normalize_fps(300.0) == 300.0
    assert _normalize_fps(0.0, fallback=24.0) == 24.0
    assert _normalize_fps(-5.0, fallback=24.0) == 24.0
    assert _normalize_fps(float("nan"), fallback=24.0) == 24.0
    assert _normalize_fps(float("inf"), fallback=24.0) == 24.0


def test_moved_line_retains_recomputed_origin_across_line_touch() -> None:
    """Origin recomputed after moving an enabled line survives an intermediate touch (curr_side == 0)."""
    line_v1 = CountingLineConfig("h", "Line", start_norm=(0.0, 0.4), end_norm=(1.0, 0.4), enabled=True)
    engine = CountingEngine([line_v1])
    assert engine.update(1, (50, 20), "person", "Moving Down", 100, 100, 1, 0.1) == []

    line_v2 = CountingLineConfig("h", "Line", start_norm=(0.0, 0.5), end_norm=(1.0, 0.5), enabled=True)
    engine.update_lines([line_v2])
    # Exact touch on moved line y=50 must retain origin side B (-1) from prev=(50,20)
    assert engine.update(1, (50, 50), "person", "Moving Down", 100, 100, 2, 0.2) == []
    # Next step to (50,60) completes crossing B->A
    evs = engine.update(1, (50, 60), "person", "Moving Down", 100, 100, 3, 0.3)
    assert len(evs) == 1
    assert evs[0].crossing_direction == "B->A"


def test_decode_error_reports_incomplete_video_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenCV decode errors are distinct from normal EOF and mark summary.completed=False."""
    video = _write_indexed_video(tmp_path / "err.mp4", num_frames=10, fps=20.0)

    calls = {"n": 0}
    orig_read_next = ManagedVideoReader.read_next

    def failing_read_next(self):
        calls["n"] += 1
        if calls["n"] == 3:
            self._eof = True
            raise RuntimeError("Video decode error at frame 3: simulated cv2.error")
        return orig_read_next(self)

    monkeypatch.setattr(ManagedVideoReader, "read_next", failing_read_next)

    class EmptyDetector:
        device_label = "Stub"

        def update_config(self, cfg) -> None:
            pass

        def detect(self, frame, conf_override=None):
            return []

        def release(self) -> None:
            pass

    pipeline = VideoPipeline(detector=EmptyDetector())
    summary = pipeline.process_video_file(video)
    assert summary.total_frames_processed == 2
    assert summary.completed is False


def test_analytics_cumulative_class_counts_and_retained_id_protection() -> None:
    """Cumulative class distribution survives eviction; retained IDs are never evicted while recoverable."""
    eng = AnalyticsEngine(max_tracks=1, max_crossing_events=2)

    def _trk(tid: int, cls_id: int, cls_name: str) -> TrackedObject:
        return TrackedObject(
            track_id=tid,
            bbox=(10, 10, 30, 30),
            center=(20, 20),
            confidence=0.9,
            class_id=cls_id,
            class_name=cls_name,
            history=[(20, 20)],
            hits=2,
            age=2,
            time_since_update=0,
        )

    # Frame 1: ID 1 (person)
    eng.update(1, 0.1, [_trk(1, 0, "person")], {1: DirectionState()}, [], {}, 30.0, "CPU", retained_track_ids={1})
    # Frame 2: ID 2 (car) appears while ID 1 is temporarily lost (still retained by tracker!)
    eng.update(2, 0.2, [_trk(2, 2, "car")], {2: DirectionState()}, [], {}, 30.0, "CPU", retained_track_ids={1, 2})
    assert 1 in eng._tracks and 2 in eng._tracks
    # Frame 3: ID 1 returns -> MUST NOT double-count unique objects
    snap = eng.update(3, 0.3, [_trk(1, 0, "person")], {1: DirectionState()}, [], {}, 30.0, "CPU", retained_track_ids={1})
    assert eng.unique_object_count == 2
    assert snap.unique_people == 1
    assert snap.unique_vehicles == 1
    assert eng.get_class_distribution() == {"person": 1, "car": 1}

    # Frame 4: ID 2 is now retired (not in retained_track_ids) -> evicted, yet class count stays!
    eng.update(4, 0.4, [_trk(1, 0, "person")], {1: DirectionState()}, [], {}, 30.0, "CPU", retained_track_ids={1})
    assert 2 not in eng._tracks
    assert eng.get_class_distribution() == {"person": 1, "car": 1}


def test_tracker_assignment_excludes_ineligible_pairs_before_class_penalty() -> None:
    """An ineligible zero-overlap same-class det must not displace an eligible overlapping cross-class det."""
    tracker = ByteTracker(TrackingConfig(min_hits=1, match_thresh=0.30, track_high_thresh=0.40, track_low_thresh=0.10, new_track_thresh=0.40))
    # Frame 1: establish bus track at (100, 100, 200, 200)
    t1 = tracker.update([Detection(bbox=(100, 100, 200, 200), confidence=0.9, class_id=5, class_name="bus", center=(150, 150))])
    orig_id = t1[0].track_id

    # Frame 2: overlapping truck (IoU ~ 0.43 >= 0.30) + distant zero-overlap bus (IoU = 0.0)
    overlapping_truck = Detection(bbox=(130, 100, 230, 200), confidence=0.9, class_id=7, class_name="truck", center=(180, 150))
    distant_bus = Detection(bbox=(500, 500, 600, 600), confidence=0.9, class_id=5, class_name="bus", center=(550, 550))
    t2 = tracker.update([overlapping_truck, distant_bus])
    matched = [t for t in t2 if t.track_id == orig_id]
    assert len(matched) == 1


def test_tracker_class_affinity_stays_below_strong_geometric_match() -> None:
    """A mislabelled exact-box detection must stay with its geometric track over a weaker neighbor."""
    tracker = ByteTracker(
        TrackingConfig(
            min_hits=1,
            match_thresh=0.30,
            track_high_thresh=0.40,
            track_low_thresh=0.10,
            new_track_thresh=0.40,
        )
    )
    t1 = tracker.update(
        [
            Detection(bbox=(100, 100, 200, 200), confidence=0.9, class_id=5, class_name="bus", center=(150, 150)),
            Detection(bbox=(130, 100, 230, 200), confidence=0.9, class_id=7, class_name="truck", center=(180, 150)),
        ]
    )
    bus_id = next(t.track_id for t in t1 if t.class_name == "bus")

    # Next frame: only the bus box is detected, transiently misclassified as truck
    t2 = tracker.update(
        [Detection(bbox=(100, 100, 200, 200), confidence=0.9, class_id=7, class_name="truck", center=(150, 150))]
    )
    assert len(t2) == 1
    assert t2[0].track_id == bus_id


def test_reader_timestamp_uses_sub_one_normalized_fps(tmp_path: Path) -> None:
    """Sub-1.0 finite FPS values must be used directly in timestamp_for_frame (no 1.0 clamp)."""
    video = _write_indexed_video(tmp_path / "half_fps.mp4", num_frames=4, fps=20.0)
    with ManagedVideoReader(video) as reader:
        reader.source_fps = 0.5
        assert reader.timestamp_for_frame(10) == pytest.approx(20.0)


@pytest.mark.parametrize("initial_state", ["running", "paused", "completed"])
def test_reset_analytics_video_state_closes_handles_and_clears_stale_output(initial_state: str) -> None:
    """Resetting analytics during or after video processing must close handles and exit resumable state."""
    closed = {"count": 0}
    state = {
        "video_state": initial_state,
        "video_cursor": 42,
        "video_output_path": "outputs/processed_partial.mp4",
        "video_replay_autoplay": True,
        "video_input_path": "sample_videos/demo_traffic.mp4",
        "video_writer": object() if initial_state in ("running", "paused") else None,
    }

    def _close() -> None:
        closed["count"] += 1
        state["video_writer"] = None

    assert reset_analytics_video_state(state, close_resources=_close) is True
    assert closed["count"] == 1
    assert state["video_writer"] is None
    assert state["video_state"] == "idle"
    assert state["video_cursor"] == 0
    assert state["video_output_path"] is None
    assert state["video_replay_autoplay"] is False
    # Keep loaded input path so users can restart cleanly from frame 0
    assert state["video_input_path"] == "sample_videos/demo_traffic.mp4"


def test_reset_analytics_video_state_handles_close_error_and_idle_orphan_writer() -> None:
    """State must reset even if close raises, and an orphaned writer in idle state must still be closed."""
    state = {
        "video_state": "idle",
        "video_cursor": 5,
        "video_output_path": "outputs/orphan.mp4",
        "video_replay_autoplay": True,
        "video_writer": object(),
    }

    def _failing_close() -> None:
        state["video_writer"] = None
        raise RuntimeError("ffmpeg close failed")

    with pytest.raises(RuntimeError, match="ffmpeg close failed"):
        reset_analytics_video_state(state, close_resources=_failing_close)

    assert state["video_writer"] is None
    assert state["video_state"] == "idle"
    assert state["video_cursor"] == 0
    assert state["video_output_path"] is None
    assert state["video_replay_autoplay"] is False


def test_reset_analytics_video_state_noop_when_already_idle_without_writer() -> None:
    """When no video processing or export session is active, leave idle state untouched."""
    closed = {"count": 0}
    state = {
        "video_state": "idle",
        "video_cursor": 0,
        "video_output_path": None,
        "video_replay_autoplay": False,
        "video_writer": None,
    }

    def _close() -> None:
        closed["count"] += 1

    assert reset_analytics_video_state(state, close_resources=_close) is False
    assert closed["count"] == 0
