import cv2
import numpy as np
import pytest

from src.detector import Detection
from src.storage import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.db")


class BlueBoxDetector:
    """Finds solid blue rectangles, so the pipeline can be tested without model weights."""

    def detect(self, frame):
        mask = cv2.inRange(frame, (180, 0, 0), (255, 90, 90))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 200]
        return [Detection((x, y, x + w, y + h), 0.9, "car") for x, y, w, h in boxes]


@pytest.fixture
def detector():
    return BlueBoxDetector()


def street(*boxes):
    frame = np.full((240, 320, 3), 90, np.uint8)
    for x, y in boxes:
        cv2.rectangle(frame, (x, y), (x + 60, y + 40), (255, 0, 0), -1)
    return frame


@pytest.fixture
def parked_video(tmp_path):
    """Six seconds at 10 fps: one car stays in the zone, one drives past it."""
    path = tmp_path / "street.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(60):
        writer.write(street((20, 180), (i * 4, 20)))
    writer.release()
    return path
