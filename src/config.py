import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("CURB_DATA_DIR", BASE_DIR / "data"))
FRAME_DIR = DATA_DIR / "frames"
VIDEO_DIR = DATA_DIR / "videos"
DB_PATH = DATA_DIR / "smart_curb.db"

DEFAULT_MODEL = os.getenv("CURB_MODEL", "yolov8n.pt")
VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")


def ensure_directories() -> None:
    for folder in (FRAME_DIR, VIDEO_DIR):
        folder.mkdir(parents=True, exist_ok=True)
