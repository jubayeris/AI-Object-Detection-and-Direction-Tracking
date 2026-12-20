"""Regression tests for virtual counting line touch, collinear, diagonal, and filter edge cases."""

from __future__ import annotations

from config import CountingLineConfig
from counting import CountingEngine

# Horizontal line (0.1, 0.5) -> (0.9, 0.5) on a 600x500 frame => pixels (60, 250) -> (540, 250).
# Cross product (l2 - l1) x (p - l1) = 480 * (py - 250): y > 250 is side A (+), y < 250 is side B (-).
W, H = 600, 500


def _line(
    line_id: str = "h",
    start: tuple[float, float] = (0.1, 0.5),
    end: tuple[float, float] = (0.9, 0.5),
    direction_filter: str = "any",
) -> CountingLineConfig:
    return CountingLineConfig(
        line_id=line_id,
        name=line_id.upper(),
        start_norm=start,
        end_norm=end,
        direction_filter=direction_filter,
        enabled=True,
    )


def _run(
    engine: CountingEngine,
    track_id: int,
    points: list[tuple[float, float]],
    w: int = W,
    h: int = H,
) -> list[list]:
    return [
        engine.update(track_id, (float(x), float(y)), "person", "Moving Up", w, h, i, i * 0.1)
        for i, (x, y) in enumerate(points, start=1)
    ]


def test_touch_line_and_return_to_origin_side_is_not_counted() -> None:
    """Side A -> line -> Side A must produce zero crossing events."""
    engine = CountingEngine([_line()])
    steps = _run(engine, 1, [(300, 300), (300, 250), (300, 300)])

    assert all(len(ev) == 0 for ev in steps)
    assert engine.total_crossings == 0
    assert engine.stats["h"].total == 0


def test_side_a_to_line_to_side_b_counts_once_when_crossing_completes() -> None:
    """Side A -> line -> Side B counts exactly once when arriving strictly on Side B."""
    engine = CountingEngine([_line()])
    steps = _run(engine, 1, [(300, 300), (300, 250), (300, 200)])

    assert [len(ev) for ev in steps] == [0, 0, 1]
    ev = steps[2][0]
    assert ev.crossing_direction == "A->B"
    assert ev.frame_index == 3
    stat = engine.stats["h"]
    assert stat.total == 1
    assert stat.a_to_b == 1
    assert stat.b_to_a == 0


def test_side_b_to_line_to_side_a_counts_once_when_crossing_completes() -> None:
    """Side B -> line -> Side A counts exactly once when arriving strictly on Side A."""
    engine = CountingEngine([_line()])
    steps = _run(engine, 1, [(300, 200), (300, 250), (300, 300)])

    assert [len(ev) for ev in steps] == [0, 0, 1]
    ev = steps[2][0]
    assert ev.crossing_direction == "B->A"
    assert ev.frame_index == 3
    stat = engine.stats["h"]
    assert stat.total == 1
    assert stat.a_to_b == 0
    assert stat.b_to_a == 1


def test_diagonal_line_crossings_both_directions() -> None:
    """Diagonal line (100,100)->(900,900) counts crossings accurately in both directions."""
    # For l1=(100,100), l2=(900,900): cross = 800*((py-100)-(px-100)) = 800*(py-px).
    # So y > x is side A (+), y < x is side B (-).
    engine = CountingEngine([_line("d", (0.1, 0.1), (0.9, 0.9))])

    steps_1 = _run(engine, 1, [(600, 400), (400, 600)], w=1000, h=1000)
    steps_2 = _run(engine, 2, [(300, 500), (500, 300)], w=1000, h=1000)

    assert len(steps_1[1]) == 1 and steps_1[1][0].crossing_direction == "B->A"
    assert len(steps_2[1]) == 1 and steps_2[1][0].crossing_direction == "A->B"
    assert engine.total_crossings == 2
    assert engine.stats["d"].a_to_b == 1
    assert engine.stats["d"].b_to_a == 1


def test_crossing_beyond_segment_endpoint_is_not_counted() -> None:
    """Paths crossing the infinite line extension beyond segment endpoints must be ignored."""
    diag_engine = CountingEngine([_line("d", (0.1, 0.1), (0.9, 0.9))])
    _run(diag_engine, 3, [(1000, 950), (950, 1000)], w=1000, h=1000)
    assert diag_engine.total_crossings == 0

    horiz_engine = CountingEngine([_line()])
    _run(horiz_engine, 1, [(580, 300), (580, 200)])
    assert horiz_engine.total_crossings == 0


def test_collinear_sliding_along_line_is_not_counted() -> None:
    """Moving strictly along the counting line segment never triggers a crossing."""
    engine = CountingEngine([_line()])
    _run(engine, 1, [(100, 250), (200, 250), (300, 250), (400, 250)])
    assert engine.total_crossings == 0


def test_touch_slide_and_return_is_not_counted() -> None:
    """Touching the line, sliding along it, and returning to the origin side must not count."""
    engine = CountingEngine([_line()])
    _run(engine, 1, [(150, 300), (200, 250), (300, 250), (350, 300)])
    assert engine.total_crossings == 0


def test_touch_slide_and_cross_counts_once() -> None:
    """Touching the line, sliding along it, then exiting to the opposite side counts once."""
    engine = CountingEngine([_line()])
    steps = _run(engine, 1, [(150, 300), (200, 250), (300, 250), (350, 200)])

    assert [len(ev) for ev in steps] == [0, 0, 0, 1]
    assert steps[3][0].crossing_direction == "A->B"


def test_repeated_touch_attempts_never_count() -> None:
    """Repeatedly touching the counting line from Side A without crossing must total zero."""
    engine = CountingEngine([_line()])
    _run(
        engine,
        1,
        [(300, 300), (300, 250), (300, 290), (300, 250), (300, 280), (300, 250), (300, 300)],
    )
    assert engine.total_crossings == 0


def test_repeated_genuine_crossings_dedup_per_direction() -> None:
    """Existing deduplication key (line_id, track_id, crossing_direction) caps each direction once."""
    engine = CountingEngine([_line()])
    steps = _run(engine, 1, [(300, 300), (300, 200), (300, 300), (300, 200), (300, 300)])

    dirs = [ev.crossing_direction for step in steps for ev in step]
    assert dirs == ["A->B", "B->A"]
    assert engine.total_crossings == 2
    assert engine.stats["h"].a_to_b == 1
    assert engine.stats["h"].b_to_a == 1


def test_touch_then_cross_respects_direction_filter() -> None:
    """One-way B->A filter blocks A->line->B and counts B->line->A on completion frame."""
    engine = CountingEngine([_line(direction_filter="B->A")])

    steps_1 = _run(engine, 1, [(300, 300), (300, 250), (300, 200)])
    assert all(len(ev) == 0 for ev in steps_1)

    steps_2 = _run(engine, 2, [(250, 200), (250, 250), (250, 300)])
    assert [len(ev) for ev in steps_2] == [0, 0, 1]
    assert steps_2[2][0].crossing_direction == "B->A"
