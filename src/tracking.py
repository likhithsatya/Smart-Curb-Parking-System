"""Vehicle identity across frames, using the ByteTrack implementation that ships with Ultralytics."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from src.config import VEHICLE_CLASSES
from src.detector import BBox, Detection


@dataclass
class Track:
    track_id: int
    bbox: BBox
    confidence: float
    vehicle_type: str
    first_seen: float
    last_seen: float
    zone_entry_time: float | None = None
    last_in_zone: float | None = None
    outside_since: float | None = None
    violation_recorded: bool = False
    type_votes: Counter = field(default_factory=Counter)


class VehicleTracker:
    """ByteTrack for the association, plus the per-vehicle state the parking rule needs.

    ByteTrack predicts motion with a Kalman filter and matches boxes by overlap, so two cars that
    pass each other keep their own ids. The earlier nearest-centroid tracker swapped them.
    """

    def __init__(self, max_missed_updates: int = 30, high_threshold: float = 0.35) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace

        self._tracker = BYTETracker(
            IterableSimpleNamespace(
                track_high_thresh=high_threshold,
                track_low_thresh=0.1,
                new_track_thresh=high_threshold,
                track_buffer=max_missed_updates,
                match_thresh=0.8,
                fuse_score=False,
            )
        )
        self._ids: dict[int, int] = {}
        self.tracks: dict[int, Track] = {}

    def update(self, detections: list[Detection], timestamp: float, frame_shape: tuple[int, ...]) -> list[Track]:
        from ultralytics.engine.results import Boxes

        rows = [[*d.bbox, d.confidence, VEHICLE_CLASSES.index(d.vehicle_type)] for d in detections]
        data = np.array(rows, dtype=np.float32).reshape(-1, 6)
        visible = []
        for row in self._tracker.update(Boxes(data, frame_shape[:2])):
            # row: x1, y1, x2, y2, id, score, class, index of the detection it matched
            detection = detections[int(row[7])]
            # ByteTrack's own counter is global to the process, so number vehicles from 1 per run.
            track_id = self._ids.setdefault(int(row[4]), len(self._ids) + 1)
            track = self.tracks.get(track_id)
            if track is None:
                track = Track(
                    track_id,
                    detection.bbox,
                    detection.confidence,
                    detection.vehicle_type,
                    timestamp,
                    timestamp,
                )
                self.tracks[track_id] = track
            track.bbox, track.confidence, track.last_seen = detection.bbox, detection.confidence, timestamp
            # The detector can call one vehicle "car" then "truck": report what it said most often.
            track.type_votes[detection.vehicle_type] += 1
            track.vehicle_type = track.type_votes.most_common(1)[0][0]
            visible.append(track)
        return visible
