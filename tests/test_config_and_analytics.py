"""Unit tests for centralized configuration helpers and analytics aggregation engine."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from analytics import AnalyticsEngine, TrackSummary
from config import (
    COCO_CLASSES,
    AppConfig,
    DetectionConfig,
    _env_bool,
    _env_float,
    _env_int,
)
from counting import CrossingEvent, LineCounterStats
from direction import (
    ALL_DIRECTIONS,
    MOVING_DOWN,
    MOVING_RIGHT,
    MOVING_UPPER_RIGHT,
    STATIONARY,
    DirectionState,
)
from tracker import TrackedObject


def _make_track(
    track_id: int,
    class_name: str,
    center: tuple[float, float],
    class_id: int = 0,
    bbox: tuple[float, float, float, float] | None = None,
) -> TrackedObject:
    cx, cy = center
    box = bbox if bbox is not None else (cx - 10.0, cy - 10.0, cx + 10.0, cy + 10.0)
    return TrackedObject(
        track_id=track_id,
        bbox=box,
        center=center,
        confidence=0.9,
        class_id=class_id,
        class_name=class_name,
        history=[center],
        hits=3,
        age=3,
        time_since_update=0,
    )


def test_detection_config_selected_class_ids_subset_and_dedup() -> None:
    """Subset class names resolve to sorted unique COCO IDs, ignoring unknowns."""
    cfg = DetectionConfig(selected_classes=["car", "person", "car", "nonexistent_label"])
    assert cfg.selected_class_ids == [0, 2]


def test_detection_config_selected_class_ids_empty_unknown_and_all() -> None:
    """Empty, unknown-only, or full 80-class lists disable class filtering (None)."""
    assert DetectionConfig(selected_classes=[]).selected_class_ids is None
    assert DetectionConfig(selected_classes=["unknown_a", "unknown_b"]).selected_class_ids is None
    assert (
        DetectionConfig(selected_classes=list(COCO_CLASSES.values())).selected_class_ids is None
    )


def test_env_helpers_valid_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment helpers parse valid strings and fall back safely on invalid/missing input."""
    monkeypatch.delenv("TEST_BOOL", raising=False)
    monkeypatch.delenv("TEST_FLOAT", raising=False)
    monkeypatch.delenv("TEST_INT", raising=False)
    assert _env_bool("TEST_BOOL", True) is True
    assert _env_float("TEST_FLOAT", 0.42) == pytest.approx(0.42)
    assert _env_int("TEST_INT", 7) == 7

    for truthy in ("1", "true", "YES", " on "):
        monkeypatch.setenv("TEST_BOOL", truthy)
        assert _env_bool("TEST_BOOL", False) is True

    monkeypatch.setenv("TEST_BOOL", "false")
    assert _env_bool("TEST_BOOL", True) is False

    monkeypatch.setenv("TEST_FLOAT", "0.75")
    assert _env_float("TEST_FLOAT", 0.1) == pytest.approx(0.75)
    monkeypatch.setenv("TEST_FLOAT", "not-a-float")
    assert _env_float("TEST_FLOAT", 0.25) == pytest.approx(0.25)

    monkeypatch.setenv("TEST_INT", "640")
    assert _env_int("TEST_INT", 320) == 640
    monkeypatch.setenv("TEST_INT", "abc")
    assert _env_int("TEST_INT", 320) == 320


def test_app_config_to_dict_serializes_output_dir() -> None:
    """AppConfig.to_dict converts output_dir Path to str and retains nested sections."""
    cfg = AppConfig(output_dir=Path("custom_outputs"))
    payload = cfg.to_dict()

    assert payload["output_dir"] == "custom_outputs"
    assert isinstance(payload["output_dir"], str)
    for key in ("detection", "tracking", "direction", "counting_lines", "visualization", "camera"):
        assert key in payload


def test_track_summary_avg_speed_and_dominant_direction() -> None:
    """TrackSummary computes average speed and honors the 35% moving threshold."""
    empty = TrackSummary(
        track_id=1,
        class_name="person",
        first_seen_frame=1,
        last_seen_frame=1,
        first_seen_sec=0.0,
        last_seen_sec=0.0,
        frames_seen=0,
        speed_sum_px=0.0,
        last_direction=STATIONARY,
    )
    assert empty.avg_speed_px == 0.0
    assert empty.dominant_direction == STATIONARY

    moving = TrackSummary(
        track_id=2,
        class_name="car",
        first_seen_frame=1,
        last_seen_frame=10,
        first_seen_sec=0.0,
        last_seen_sec=0.9,
        frames_seen=10,
        speed_sum_px=45.67,
        direction_counts=Counter({STATIONARY: 6, MOVING_RIGHT: 3, MOVING_DOWN: 1}),
    )
    # 4 / 10 = 0.40 >= 0.35 moving threshold -> dominant moving label is MOVING_RIGHT
    assert moving.avg_speed_px == 4.57
    assert moving.dominant_direction == MOVING_RIGHT

    mostly_stationary = TrackSummary(
        track_id=3,
        class_name="person",
        first_seen_frame=1,
        last_seen_frame=10,
        first_seen_sec=0.0,
        last_seen_sec=0.9,
        frames_seen=10,
        speed_sum_px=5.0,
        direction_counts=Counter({STATIONARY: 7, MOVING_RIGHT: 3}),
    )
    # 3 / 10 = 0.30 < 0.35 moving threshold -> STATIONARY
    assert mostly_stationary.dominant_direction == STATIONARY


def test_analytics_engine_update_distributions_and_exports(tmp_path: Path) -> None:
    """AnalyticsEngine aggregates frames, reports distributions, and writes CSV exports."""
    engine = AnalyticsEngine()
    stats = {
        "mid_h": LineCounterStats(
            line_id="mid_h",
            name="Mid Horizontal",
            total=1,
            a_to_b=1,
            by_class={"car": 1},
        )
    }

    # Frame 1: person (stationary) + car (moving right)
    snap1 = engine.update(
        frame_index=1,
        timestamp_sec=0.1,
        tracks=[
            _make_track(1, "person", (100.0, 100.0), class_id=0),
            _make_track(2, "car", (200.0, 150.0), class_id=2),
        ],
        directions={
            1: DirectionState(label=STATIONARY, speed_px_per_frame=0.0, is_moving=False),
            2: DirectionState(label=MOVING_RIGHT, speed_px_per_frame=10.0, is_moving=True),
        },
        new_crossings=[],
        line_stats=stats,
        fps=30.0,
        device_label="CPU",
        raw_detection_count=3,
    )
    assert snap1.active_objects == 2
    assert snap1.unique_objects == 2
    assert snap1.active_people == 1
    assert snap1.active_vehicles == 1
    assert snap1.moving_right == 1
    assert snap1.stationary == 1
    assert snap1.moving_total == 1
    assert snap1.avg_speed_px == 5.0
    assert engine.total_detections == 3

    # Frame 2: only car remains, moves upper-right and crosses mid_h
    crossing = CrossingEvent(
        frame_index=2,
        timestamp_sec=0.2,
        line_id="mid_h",
        line_name="Mid Horizontal",
        track_id=2,
        class_name="car",
        crossing_direction="A->B",
        movement_direction=MOVING_UPPER_RIGHT,
        crossing_point=(203.0, 154.0),
    )
    snap2 = engine.update(
        frame_index=2,
        timestamp_sec=0.2,
        tracks=[_make_track(2, "car", (203.0, 154.0), class_id=2)],
        directions={
            2: DirectionState(label=MOVING_UPPER_RIGHT, speed_px_per_frame=5.0, is_moving=True),
        },
        new_crossings=[crossing],
        line_stats=stats,
        fps=28.5,
        device_label="CPU",
    )
    assert snap2.active_objects == 1
    assert snap2.unique_objects == 2
    assert snap2.unique_people == 1
    assert snap2.unique_vehicles == 1
    assert engine.total_detections == 4

    assert engine.get_class_distribution() == {"person": 1, "car": 1}

    cum_dist = engine.get_direction_distribution(cumulative=True)
    lat_dist = engine.get_direction_distribution(cumulative=False)
    assert set(cum_dist.keys()) == set(ALL_DIRECTIONS)
    assert cum_dist[STATIONARY] == 1
    assert cum_dist[MOVING_RIGHT] == 1
    assert cum_dist[MOVING_UPPER_RIGHT] == 1
    assert lat_dist[MOVING_UPPER_RIGHT] == 1
    assert lat_dist[MOVING_RIGHT] == 0

    tracks_df = engine.get_tracks_dataframe()
    timeline_df = engine.get_timeline_dataframe()
    crossings_df = engine.get_crossings_dataframe()
    assert len(tracks_df) == 2
    car_row = tracks_df.loc[tracks_df["track_id"] == 2].iloc[0]
    assert car_row["total_distance_px"] == pytest.approx(5.0, abs=0.1)
    assert car_row["max_speed_px_per_frame"] == pytest.approx(10.0)
    assert len(timeline_df) == 2
    assert len(crossings_df) == 1
    assert crossings_df.iloc[0]["crossing_direction"] == "A->B"

    for kind, expected_rows in (("tracks", 2), ("timeline", 2), ("crossings", 1)):
        csv_path = engine.export_csv(tmp_path / f"{kind}.csv", kind=kind)
        assert csv_path.exists()
        loaded = pd.read_csv(csv_path)
        assert len(loaded) == expected_rows
