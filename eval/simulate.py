"""Score the tracker and parking rule on simulated streets where the right answer is known.

python -m eval.simulate

Each scene has cars that park, cars that drive past and cars that stop briefly. The simulated
detector misses boxes, jitters them and loses cars behind passing traffic. This measures the
tracking and rule logic only. It says nothing about how well YOLOv8 sees real vehicles.
"""

import json
from math import hypot

import numpy as np

from src.detector import Detection
from src.tracking import Track, VehicleTracker
from src.violation import ViolationRule, Zone, bbox_overlap_ratio, polygon_mask

FRAME = (480, 960, 3)
FPS, SECONDS, LIMIT = 5, 60, 10.0
# Traffic brushes the zone by about 17%, so this street uses a 30% overlap rule.
ZONE = Zone("curb", [(100, 300), (860, 300), (860, 372), (100, 372)], LIMIT, 0.30)


class CentroidTracker:
    """Version 1 of this project's tracker, kept as the baseline."""

    def __init__(self) -> None:
        self.next_id, self.tracks, self.missed = 1, {}, {}

    def update(self, detections, timestamp, _shape):
        def center(b):
            return (b[0] + b[2]) // 2, (b[1] + b[3]) // 2

        unmatched, out = set(self.tracks), []
        for d in (d for d in detections if d.confidence >= 0.35):
            best, best_distance = None, 80.0
            for i in unmatched:
                (ax, ay), (bx, by) = center(d.bbox), center(self.tracks[i].bbox)
                if hypot(ax - bx, ay - by) < best_distance:
                    best, best_distance = i, hypot(ax - bx, ay - by)
            if best is None:
                best, self.next_id = self.next_id, self.next_id + 1
                self.tracks[best] = Track(best, d.bbox, d.confidence, d.vehicle_type, timestamp, timestamp)
            unmatched.discard(best)
            self.tracks[best].bbox, self.missed[best] = d.bbox, 0
            out.append(self.tracks[best])
        for i in unmatched:
            self.missed[i] += 1
            if self.missed[i] > 20:
                del self.tracks[i]
        return out


def v1_rule(zone, shape):
    """Version 1 reset the clock on any sighting outside the zone."""
    return ViolationRule(zone, shape, grace_seconds=0.0)


def scene(rng: np.random.Generator):
    """Returns the true box per car per frame: parked cars at the curb, traffic in the lane beside them."""
    frames = FPS * SECONDS
    cars = []
    for x in rng.permutation(np.arange(120, 760, 130))[: rng.integers(2, 5)]:
        start = rng.uniform(2, 20)
        stay = rng.uniform(1, 7) if rng.random() < 0.4 else rng.uniform(13, 35)
        cars.append([(x, 310) if start <= f / FPS <= start + stay else None for f in range(frames)])
    for _ in range(rng.integers(3, 8)):
        start, speed = rng.uniform(0, 45), rng.uniform(90, 200)
        path = [(-100 + speed * (f / FPS - start), 362) for f in range(frames)]
        cars.append([p if f / FPS >= start and p[0] < 960 else None for f, p in enumerate(path)])
    return [[None if p is None else (p[0], p[1], p[0] + 100, p[1] + 60) for p in car] for car in cars]


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def observe(cars, frame: int, rng, miss: float):
    """What a detector would report: noisy boxes, some weak, some missing."""
    seen = []
    # Traffic drives between the camera and the curb, so it hides the parked cars it covers.
    traffic = [car[frame] for car in cars if car[frame] is not None and car[frame][1] == 362]
    for index, car in enumerate(cars):
        if car[frame] is None or rng.random() < miss:
            continue
        if car[frame][1] == 310 and any(abs(car[frame][0] - other[0]) < 60 for other in traffic):
            continue
        box = np.clip(np.array(car[frame]) + rng.normal(0, 3, 4), 0, [959, 479, 959, 479])
        if box[2] - box[0] < 10 or box[3] - box[1] < 10:
            continue
        confidence = rng.uniform(0.12, 0.34) if rng.random() < 0.1 else rng.uniform(0.45, 0.95)
        seen.append((index, Detection(tuple(int(v) for v in box), float(confidence), "car")))
    rng.shuffle(seen)
    return seen


def evaluate(make_tracker, make_rule, scenes: int = 100, miss: float = 0.1, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    mask = polygon_mask(FRAME, ZONE.polygon)
    hits = false = truth_total = switches = 0
    for _ in range(scenes):
        cars = scene(rng)
        truth = set()
        for index, car in enumerate(cars):
            inside = [b is not None and bbox_overlap_ratio(tuple(map(int, b)), mask) >= ZONE.min_overlap for b in car]
            run = best = 0
            for value in inside:
                run = run + 1 if value else 0
                best = max(best, run)
            if (best - 1) / FPS >= LIMIT:
                truth.add(index)
        tracker, rule = make_tracker(), make_rule(ZONE, FRAME)
        flagged, last_id = [], {}
        for frame in range(FPS * SECONDS):
            seen = observe(cars, frame, rng, miss)
            tracks = tracker.update([d for _, d in seen], frame / FPS, FRAME)
            for index, d in seen:
                owner = next((t.track_id for t in tracks if t.bbox == d.bbox), None)
                if owner is not None:
                    switches += last_id.get(index, owner) != owner
                    last_id[index] = owner
            for event in rule.evaluate(tracks, frame / FPS):
                flagged.append(max(range(len(cars)), key=lambda i: iou(cars[i][frame] or (0, 0, 0, 0), event.bbox)))
        hits += len(truth & set(flagged))
        false += len(flagged) - len(truth & set(flagged))
        truth_total += len(truth)
    return {
        "scenes": scenes,
        "true_violations": truth_total,
        "precision": round(hits / max(hits + false, 1), 3),
        "recall": round(hits / max(truth_total, 1), 3),
        "id_switches": int(switches),
    }


def main() -> None:
    report = {}
    for miss in (0.0, 0.1, 0.3):
        report[f"{miss:.0%} of boxes missed"] = {
            "v1 centroid tracker": evaluate(CentroidTracker, v1_rule, miss=miss),
            "v2 ByteTrack": evaluate(lambda: VehicleTracker(15), ViolationRule, miss=miss),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
