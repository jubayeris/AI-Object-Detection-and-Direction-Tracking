"""Unit tests for virtual counting line intersections and duplicate-count prevention."""

from __future__ import annotations

from config import CountingLineConfig
from counting import CountingEngine


def test_horizontal_line_crossing_both_directions() -> None:
    """Objects crossing a horizontal midline downward and upward are counted accurately."""
    line = CountingLineConfig(
        line_id="mid_h",
        name="Mid Horizontal",
        start_norm=(0.1, 0.5),
        end_norm=(0.9, 0.5),
        direction_filter="any",
        enabled=True,
    )
    engine = CountingEngine([line])

    # Track 1 crosses from top (y=200) to bottom (y=320) across y=250
    ev1 = engine.update(1, (300, 200), "person", "Moving Down", 600, 500, 1, 0.1)
    ev2 = engine.update(1, (300, 320), "person", "Moving Down", 600, 500, 2, 0.2)
    assert len(ev1) == 0
    assert len(ev2) == 1

    # Track 2 crosses from bottom (y=340) to top (y=180) across y=250
    engine.update(2, (350, 340), "car", "Moving Up", 600, 500, 1, 0.1)
    ev3 = engine.update(2, (350, 180), "car", "Moving Up", 600, 500, 2, 0.2)
    assert len(ev3) == 1
    assert ev2[0].crossing_direction != ev3[0].crossing_direction

    stat = engine.stats["mid_h"]
    assert stat.total == 2
    assert stat.a_to_b == 1
    assert stat.b_to_a == 1


def test_duplicate_counting_prevented_on_line_jitter() -> None:
    """Same track ID oscillating across a line in the same direction must not be double-counted."""
    line = CountingLineConfig(
        line_id="mid_v",
        name="Mid Vertical",
        start_norm=(0.5, 0.1),
        end_norm=(0.5, 0.9),
        direction_filter="A->B",
        enabled=True,
    )
    engine = CountingEngine([line])

    # Repeatedly cross x=500 back and forth with the same track ID 10
    xs = [460, 540, 470, 535, 480, 550]
    total_new = 0
    for idx, x in enumerate(xs, start=1):
        events = engine.update(
            track_id=10,
            center=(float(x), 250.0),
            class_name="car",
            movement_direction="Moving Right",
            frame_width=1000,
            frame_height=500,
            frame_index=idx,
            timestamp_sec=idx * 0.1,
        )
        total_new += len(events)

    assert total_new == 1
    assert engine.total_crossings == 1


def test_direction_filter_blocks_opposite_crossing() -> None:
    """Line configured for B->A must ignore crossings moving in A->B."""
    line = CountingLineConfig(
        line_id="one_way",
        name="One-Way Gate",
        start_norm=(0.0, 0.5),
        end_norm=(1.0, 0.5),
        direction_filter="B->A",
        enabled=True,
    )
    engine = CountingEngine([line])

    # Determine direction: line goes left->right at y=250.
    # For l1=(0,250), l2=(600,250), cross(l1,l2,p) = 600*(py - 250).
    # So y > 250 has positive cross (side A), y < 250 has negative cross (side B).
    # Moving from y=300 (A) -> y=200 (B) is A->B (filtered out).
    engine.update(1, (200, 300), "person", "Moving Up", 600, 500, 1, 0.1)
    ignored = engine.update(1, (200, 200), "person", "Moving Up", 600, 500, 2, 0.2)
    assert len(ignored) == 0

    # Moving from y=200 (B) -> y=300 (A) is B->A (counted!).
    engine.update(2, (250, 200), "person", "Moving Down", 600, 500, 3, 0.3)
    counted = engine.update(2, (250, 300), "person", "Moving Down", 600, 500, 4, 0.4)
    assert len(counted) == 1
    assert counted[0].crossing_direction == "B->A"
