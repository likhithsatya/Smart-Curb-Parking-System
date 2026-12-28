from dataclasses import dataclass

import numpy as np

from src.config import VEHICLE_CLASSES

BBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class Detection:
    bbox: BBox
    confidence: float
    vehicle_type: str


class VehicleDetector:
    """YOLOv8 wrapper that takes OpenCV BGR frames and returns vehicles only.

    Weak detections are kept down to MIN_CONFIDENCE. The tracker uses them to follow a vehicle it
    already knows through a blurred or half-hidden frame, but never to start a new one.
    """

    MIN_CONFIDENCE = 0.1

    def __init__(self, model_path: str) -> None:
        from ultralytics import YOLO  # slow import, only needed when a model is really loaded

        self.model = YOLO(model_path)
        self.class_ids = [i for i, name in self.model.names.items() if name in VEHICLE_CLASSES]
        if not self.class_ids:
            raise ValueError(f"{model_path} has none of these classes: {', '.join(VEHICLE_CLASSES)}")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(frame, conf=self.MIN_CONFIDENCE, classes=self.class_ids, verbose=False)[0]
        return [
            Detection(tuple(int(v) for v in box.xyxy[0]), float(box.conf[0]), result.names[int(box.cls[0])])
            for box in result.boxes
        ]
