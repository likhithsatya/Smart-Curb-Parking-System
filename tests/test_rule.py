import numpy as np
import pytest

from src.tracking import Track
from src.violation import ViolationRule, Zone, bbox_overlap_ratio, polygon_mask

SQUARE = [(100, 100), (200, 100), (200, 200), (100, 200)]
SHAPE = (300, 300, 3)
INSIDE, OUTSIDE = (110, 110, 150, 150), (0, 0, 40, 40)


def track(bbox=INSIDE):
    return Track(1, bbox, 0.9, "car", 0.0, 0.0)


def run(rule, steps):
    """steps: (time, box or None when the vehicle isn't seen). Returns the times it was flagged."""
    t, flagged = track(), []
    for time, bbox in steps:
        if bbox:
            t.bbox = bbox
        flagged += [time for _ in rule.evaluate([t] if bbox else [], time)]
    return flagged


def test_overlap_is_share_of_visible_vehicle():
    mask = polygon_mask(SHAPE, SQUARE)
    assert bbox_overlap_ratio(INSIDE, mask) == 1
    assert bbox_overlap_ratio(OUTSIDE, mask) == 0
    assert bbox_overlap_ratio((60, 110, 140, 150), mask) == pytest.approx(0.5, abs=0.02)
    assert bbox_overlap_ratio((-50, -50, -10, -10), mask) == 0


def test_flags_once_when_limit_is_reached():
    rule = ViolationRule(Zone("z", SQUARE, 10), SHAPE)
    assert run(rule, [(t, INSIDE) for t in range(30)]) == [10]


def test_leaving_resets_the_clock():
    rule = ViolationRule(Zone("z", SQUARE, 10), SHAPE)
    steps = [(t, INSIDE) for t in range(8)] + [(t, OUTSIDE) for t in (8, 9, 10)] + [(t, INSIDE) for t in range(11, 25)]
    assert run(rule, steps) == [21]


def test_one_jittery_box_does_not_reset_the_clock():
    rule = ViolationRule(Zone("z", SQUARE, 10), SHAPE, grace_seconds=1)
    steps = [(t / 2, OUTSIDE if t == 8 else INSIDE) for t in range(30)]
    assert run(rule, steps) == [10]


def test_being_hidden_does_not_reset_the_clock():
    rule = ViolationRule(Zone("z", SQUARE, 10), SHAPE)
    steps = [(t, None if 4 <= t <= 7 else INSIDE) for t in range(20)]
    assert run(rule, steps) == [10]


@pytest.mark.parametrize(
    "change",
    [
        {"polygon": SQUARE[:2]},
        {"polygon": [(0, 0), (5, 5), (10, 10)]},
        {"dwell_seconds": -1},
        {"min_overlap": 0},
        {"min_overlap": 1.1},
        {"name": " "},
    ],
)
def test_bad_zones_are_refused(change):
    with pytest.raises(ValueError):
        Zone(**{"name": "z", "polygon": SQUARE, **change})


def test_mask_matches_frame():
    assert polygon_mask(SHAPE, SQUARE).shape == (300, 300)
    assert np.count_nonzero(polygon_mask(SHAPE, SQUARE)) == 101 * 101
