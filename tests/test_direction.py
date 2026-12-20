"""Unit tests for trajectory-based movement direction classification using synthetic coordinates."""

from __future__ import annotations

import pytest

from config import DirectionConfig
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
)


def _linear_sequence(start_x: float, start_y: float, step_x: float, step_y: float, n: int = 16):
    return [(start_x + i * step_x, start_y + i * step_y) for i in range(n)]


@pytest.mark.parametrize(
    "step_x, step_y, expected_label",
    [
        (8.0, 0.0, MOVING_RIGHT),
        (-8.0, 0.0, MOVING_LEFT),
        (0.0, -8.0, MOVING_UP),
        (0.0, 8.0, MOVING_DOWN),
        (-7.0, -7.0, MOVING_UPPER_LEFT),
        (7.0, -7.0, MOVING_UPPER_RIGHT),
        (-7.0, 7.0, MOVING_LOWER_LEFT),
        (7.0, 7.0, MOVING_LOWER_RIGHT),
    ],
)
def test_eight_movement_directions_synthetic(step_x: float, step_y: float, expected_label: str) -> None:
    """Verify all 8 cardinal and intercardinal movement directions on deterministic trajectories."""
    cfg = DirectionConfig(
        min_displacement_px=6.0,
        stationary_hysteresis_px=3.5,
        window_size=5,
        ema_alpha=0.5,
        smoothing_frames=3,
    )
    estimator = DirectionEstimator(cfg)
    coords = _linear_sequence(300.0, 300.0, step_x, step_y, n=18)
    states = estimator.evaluate_sequence(coords, track_id=1)

    assert states[-1].label == expected_label
    assert states[-1].is_moving is True
    assert states[-1].speed_px_per_frame > 1.0


def test_stationary_classification_with_detection_jitter() -> None:
    """Small sub-threshold bounding-box jitter must remain classified as Stationary."""
    cfg = DirectionConfig(
        min_displacement_px=8.0,
        stationary_hysteresis_px=4.0,
        window_size=5,
        ema_alpha=0.45,
        smoothing_frames=3,
    )
    estimator = DirectionEstimator(cfg)
    jitter_offsets = [0.0, 1.2, -1.0, 0.8, -1.3, 0.5, -0.7, 1.1, -0.9, 0.4, -0.6, 0.9]
    coords = [(200.0 + dx, 150.0 - dx * 0.7) for dx in jitter_offsets]
    states = estimator.evaluate_sequence(coords, track_id=42)

    assert all(s.label == STATIONARY for s in states)
    assert all(not s.is_moving for s in states)


def test_temporal_smoothing_rejects_single_frame_spike() -> None:
    """A single noisy coordinate jump must not cause an immediate spurious direction flip."""
    cfg = DirectionConfig(
        min_displacement_px=6.0,
        stationary_hysteresis_px=3.5,
        window_size=4,
        ema_alpha=0.5,
        smoothing_frames=3,
    )
    estimator = DirectionEstimator(cfg)

    # Establish steady rightward motion
    coords = _linear_sequence(100.0, 200.0, 8.0, 0.0, n=14)
    states = estimator.evaluate_sequence(coords, track_id=7)
    assert states[-1].label == MOVING_RIGHT

    # Inject a 1-frame upward spike and immediately resume rightward motion
    last_x, last_y = coords[-1]
    spike_state = estimator.update(7, (last_x + 2.0, last_y - 45.0))
    recover_state = estimator.update(7, (last_x + 16.0, last_y))
    assert spike_state.label == MOVING_RIGHT
    assert recover_state.label == MOVING_RIGHT


def test_moving_to_stationary_transition() -> None:
    """Object that moves right and then stops must transition cleanly back to Stationary."""
    cfg = DirectionConfig(
        min_displacement_px=6.0,
        stationary_hysteresis_px=3.0,
        window_size=5,
        ema_alpha=0.5,
        smoothing_frames=3,
    )
    estimator = DirectionEstimator(cfg)

    moving_pts = _linear_sequence(50.0, 100.0, 10.0, 0.0, n=14)
    stop_x, stop_y = moving_pts[-1]
    stopped_pts = [(stop_x, stop_y)] * 16

    states = estimator.evaluate_sequence(moving_pts + stopped_pts, track_id=9)
    assert states[13].label == MOVING_RIGHT
    assert states[-1].label == STATIONARY
    assert states[-1].is_moving is False
