"""Detection, tracking, rule and storage for one image or video. Used by the app, the CLI and the tests."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import cv2
import numpy as np

from src.detector import Detection
from src.storage import Store
from src.tracking import Track, VehicleTracker
from src.violation import ViolationEvent, ViolationRule, Zone
from src.visualization import draw_tracks, draw_zone

log = logging.getLogger(__name__)
IMAGE_TYPES = ("jpg", "jpeg", "png")
VIDEO_TYPES = ("mp4", "mov", "avi", "mkv")


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


@dataclass
class Result:
    frames_processed: int = 0
    vehicles_seen: int = 0
    events: list[ViolationEvent] = field(default_factory=list)
    last_frame: np.ndarray | None = None
    evidence: np.ndarray | None = None  # the frame of the latest violation in a video
    video_path: Path | None = None


def is_image(path: Path) -> bool:
    return path.suffix.lower().lstrip(".") in IMAGE_TYPES


def read_first_frame(path: Path) -> np.ndarray:
    if is_image(path):
        frame = cv2.imread(str(path))
    else:
        capture = cv2.VideoCapture(str(path))
        frame = capture.read()[1]
        capture.release()
    if frame is None:
        raise ValueError(f"{path.name} could not be read as an image or video.")
    return frame


def process(
    path: Path,
    detector: Detector,
    zone: Zone,
    store: Store,
    frame_dir: Path,
    source_name: str | None = None,
    video_out: Path | None = None,
    confidence: float = 0.35,
    stride: int = 5,
    on_frame: Callable[[float, np.ndarray], None] | None = None,
) -> Result:
    if stride < 1:
        raise ValueError("Frame stride must be at least 1.")
    source_name = source_name or path.name
    first = read_first_frame(path)
    result = Result()

    def save(event: ViolationEvent, annotated: np.ndarray, timestamp: float) -> None:
        frame_dir.mkdir(parents=True, exist_ok=True)
        image_path = frame_dir / f"{uuid4().hex}.jpg"
        cv2.imwrite(str(image_path), annotated)
        store.add_violation(source_name, zone.name, timestamp, image_path, event)
        result.events.append(event)
        log.info("violation source=%s track=%s dwell=%.1f", source_name, event.track_id, event.dwell_time_seconds)

    if is_image(path):
        # One picture has no clock and nothing to track, so overlap alone decides.
        rule = ViolationRule(replace(zone, dwell_seconds=0), first.shape)
        tracks = [
            Track(i, d.bbox, d.confidence, d.vehicle_type, 0.0, 0.0)
            for i, d in enumerate((d for d in detector.detect(first) if d.confidence >= confidence), start=1)
        ]
        events = rule.evaluate(tracks, 0.0)
        result.last_frame = draw_tracks(draw_zone(first, zone.polygon), tracks, 0.0)
        result.frames_processed, result.vehicles_seen = 1, len(tracks)
        for event in events:
            save(event, result.last_frame, 0.0)
        return result

    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    # Remember a hidden vehicle for about three seconds, however many frames that is.
    tracker = VehicleTracker(max_missed_updates=max(5, round(3 * fps / stride)), high_threshold=confidence)
    rule = ViolationRule(zone, first.shape, grace_seconds=max(1.0, 2 * stride / fps))
    writer = None
    if video_out:
        size = (first.shape[1], first.shape[0])
        writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, size)
        if not writer.isOpened():
            raise RuntimeError("The annotated video could not be created.")
    index = 0
    try:
        while capture.grab():
            if index % stride == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                timestamp = index / fps
                tracks = tracker.update(detector.detect(frame), timestamp, frame.shape)
                events = rule.evaluate(tracks, timestamp)
                annotated = draw_tracks(draw_zone(frame, zone.polygon), tracks, timestamp)
                for event in events:
                    save(event, annotated, timestamp)
                    result.evidence = annotated
                if writer:
                    writer.write(annotated)
                result.frames_processed += 1
                result.last_frame = annotated
                if on_frame:
                    on_frame(min(index / total, 1.0) if total else 0.0, annotated)
            index += 1
    finally:
        capture.release()
        if writer:
            writer.release()
            result.video_path = video_out
    result.vehicles_seen = len(tracker.tracks)
    return result
