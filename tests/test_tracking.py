from eval.simulate import CentroidTracker, evaluate, v1_rule
from src.detector import Detection
from src.tracking import VehicleTracker
from src.violation import ViolationRule

SHAPE = (400, 800, 3)


def car(x, y=100, confidence=0.9, kind="car"):
    return Detection((x, y, x + 100, y + 60), confidence, kind)


def test_identity_survives_a_short_gap():
    tracker = VehicleTracker(max_missed_updates=10)
    ids = set()
    for i in range(20):
        ids |= {t.track_id for t in tracker.update([] if 8 <= i <= 12 else [car(300)], i / 5, SHAPE)}
    assert ids == {1}


def test_passing_vehicles_keep_their_ids():
    tracker = VehicleTracker()
    for i in range(30):
        tracks = tracker.update([car(20 * i, 100), car(600 - 20 * i, 140)], i / 5, SHAPE)
    by_row = {t.bbox[1]: t.track_id for t in tracks}
    assert len(tracker.tracks) == 2
    assert by_row == {100: 1, 140: 2}


def test_weak_detection_extends_but_never_starts_a_track():
    tracker = VehicleTracker()
    assert tracker.update([car(300, confidence=0.2)], 0, SHAPE) == []
    tracker = VehicleTracker()
    tracker.update([car(300)], 0, SHAPE)
    assert len(tracker.update([car(300, confidence=0.2)], 0.2, SHAPE)) == 1


def test_vehicle_type_is_the_majority_vote():
    tracker = VehicleTracker()
    for i, kind in enumerate(["car", "car", "truck", "car"]):
        tracks = tracker.update([car(300, kind=kind)], i / 5, SHAPE)
    assert tracks[0].vehicle_type == "car"


def test_simulation_is_no_worse_than_version_1():
    old = evaluate(CentroidTracker, v1_rule, scenes=15)
    new = evaluate(lambda: VehicleTracker(15), ViolationRule, scenes=15)
    assert new["precision"] >= old["precision"] and new["recall"] >= old["recall"]
    assert new["id_switches"] < old["id_switches"]
