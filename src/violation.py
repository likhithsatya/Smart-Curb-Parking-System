from dataclasses import dataclass

import cv2
import numpy as np

from src.detector import BBox
from src.tracking import Track

Polygon = list[tuple[int, int]]


@dataclass(frozen=True)
class Zone:
    """A no-parking area with its own rule. Points are pixels in the source frame."""

    name: str
    polygon: Polygon
    dwell_seconds: float = 10.0
    min_overlap: float = 0.15

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Give the zone a name.")
        if len(self.polygon) < 3 or cv2.contourArea(np.array(self.polygon, dtype=np.int32)) < 1:
            raise ValueError("A zone needs at least three points that enclose an area.")
        if self.dwell_seconds < 0 or not 0 < self.min_overlap <= 1:
            raise ValueError("Dwell time can't be negative, and overlap must be between 0 and 1.")


@dataclass(frozen=True)
class ViolationEvent:
    track_id: int
    bbox: BBox
    confidence: float
    vehicle_type: str
    dwell_time_seconds: float
    overlap_ratio: float


class ViolationRule:
    """Flags a vehicle once when it has stayed in the zone for the allowed time.

    Only being seen outside the zone for longer than `grace_seconds` resets the clock, so a box that
    jitters across the overlap limit doesn't. Neither does being hidden by passing traffic: a hidden
    vehicle keeps its clock for as long as the tracker still remembers it.
    """

    def __init__(self, zone: Zone, frame_shape: tuple[int, ...], grace_seconds: float = 1.0) -> None:
        self.zone = zone
        self.grace_seconds = grace_seconds
        self.mask = polygon_mask(frame_shape, zone.polygon)

    def evaluate(self, tracks: list[Track], timestamp: float) -> list[ViolationEvent]:
        events = []
        for track in tracks:
            overlap = bbox_overlap_ratio(track.bbox, self.mask)
            if overlap < self.zone.min_overlap:
                if track.outside_since is None:
                    track.outside_since = timestamp
                if timestamp - track.outside_since >= self.grace_seconds:
                    track.zone_entry_time = None
                continue
            track.outside_since = None
            if track.zone_entry_time is None:
                track.zone_entry_time = timestamp
            track.last_in_zone = timestamp

            dwell = timestamp - track.zone_entry_time
            if dwell >= self.zone.dwell_seconds and not track.violation_recorded:
                track.violation_recorded = True
                events.append(
                    ViolationEvent(track.track_id, track.bbox, track.confidence, track.vehicle_type, dwell, overlap)
                )
        return events


def polygon_mask(frame_shape: tuple[int, ...], polygon: Polygon) -> np.ndarray:
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 255)
    return mask


def bbox_overlap_ratio(bbox: BBox, zone_mask: np.ndarray) -> float:
    """Share of the visible part of the box that lies inside the zone."""
    height, width = zone_mask.shape
    x1, x2 = (min(max(v, 0), width) for v in (bbox[0], bbox[2]))
    y1, y2 = (min(max(v, 0), height) for v in (bbox[1], bbox[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return cv2.countNonZero(zone_mask[y1:y2, x1:x2]) / ((x2 - x1) * (y2 - y1))
