import cv2
import numpy as np

from src.tracking import Track
from src.violation import Polygon

RED, GREEN, AMBER = (40, 40, 230), (60, 170, 40), (0, 165, 255)


def draw_zone(frame: np.ndarray, polygon: Polygon) -> np.ndarray:
    output = frame.copy()
    points = np.array(polygon, dtype=np.int32).reshape(-1, 2)
    if len(points) >= 3:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [points], RED)
        output = cv2.addWeighted(overlay, 0.25, output, 0.75, 0)
        cv2.polylines(output, [points], True, RED, 2)
    for x, y in points.tolist():
        cv2.circle(output, (x, y), 4, RED, -1)
    return output


def draw_tracks(frame: np.ndarray, tracks: list[Track], timestamp: float) -> np.ndarray:
    """Green: allowed. Amber: in the zone with the clock running. Red: flagged, until it leaves the view."""
    output = frame.copy()
    for track in tracks:
        waiting = track.zone_entry_time is not None and track.last_in_zone == timestamp
        color = RED if track.violation_recorded else AMBER if waiting else GREEN
        label = f"#{track.track_id} {track.vehicle_type}"
        if waiting:
            label += f" {timestamp - track.zone_entry_time:.1f}s"
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1 - height - 8, 0)
        cv2.rectangle(output, (x1, top), (x1 + width + 6, top + height + 8), color, -1)
        cv2.putText(
            output,
            label,
            (x1 + 3, top + height + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return output
