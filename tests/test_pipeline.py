import sqlite3
from pathlib import Path

import cv2
import pytest

from src.pipeline import process
from src.storage import Store
from src.violation import Zone
from tests.conftest import street

ZONE = Zone("curb", [(0, 160), (319, 160), (319, 239), (0, 239)], dwell_seconds=3)


def test_video_flags_only_the_parked_car(parked_video, detector, store, tmp_path):
    out = tmp_path / "out.mp4"
    result = process(parked_video, detector, ZONE, store, tmp_path / "frames", video_out=out, stride=2)
    assert (result.frames_processed, result.vehicles_seen, len(result.events)) == (30, 2, 1)
    record = store.list_violations().iloc[0]
    assert record.zone_name == "curb"
    assert record.dwell_time_seconds == pytest.approx(3, abs=0.21)
    assert Path(record.frame_image_path).exists()
    capture = cv2.VideoCapture(str(out))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 30


def test_image_flags_on_overlap_alone(detector, store, tmp_path):
    path = tmp_path / "photo.png"
    cv2.imwrite(str(path), street((20, 180), (100, 20)))
    result = process(path, detector, ZONE, store, tmp_path)
    assert (result.vehicles_seen, len(result.events)) == (2, 1)


def test_unreadable_file_is_refused(detector, store, tmp_path):
    path = tmp_path / "bad.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="could not be read"):
        process(path, detector, ZONE, store, tmp_path)


def test_zones_round_trip(store):
    store.save_zone(ZONE)
    assert store.list_zones() == {"curb": ZONE}
    store.delete_zone("curb")
    assert store.list_zones() == {}


def test_version_1_database_is_upgraded(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            """CREATE TABLE violations (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, source_name TEXT,
            frame_time_seconds REAL, frame_image_path TEXT, confidence REAL, vehicle_type TEXT, track_id INTEGER,
            dwell_time_seconds REAL, overlap_ratio REAL, bbox TEXT)"""
        )
        conn.execute("INSERT INTO violations VALUES (1,'2026','a.mp4',1,'x.jpg',0.9,'car',1,12,0.5,'1,2,3,4')")
    records = Store(path).list_violations()
    assert len(records) == 1 and records.zone_name[0] == ""


@pytest.mark.model
def test_real_model_finds_a_vehicle():
    from ultralytics.utils import ASSETS

    from src.config import DEFAULT_MODEL
    from src.detector import VehicleDetector

    found = VehicleDetector(DEFAULT_MODEL).detect(cv2.imread(str(ASSETS / "bus.jpg")))
    assert "bus" in {d.vehicle_type for d in found if d.confidence > 0.5}
