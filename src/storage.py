import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.violation import ViolationEvent, Zone

SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source_name TEXT NOT NULL,
    frame_time_seconds REAL NOT NULL,
    frame_image_path TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    vehicle_type TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    dwell_time_seconds REAL NOT NULL CHECK (dwell_time_seconds >= 0),
    overlap_ratio REAL NOT NULL CHECK (overlap_ratio BETWEEN 0 AND 1),
    bbox TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS zones (
    name TEXT PRIMARY KEY,
    polygon TEXT NOT NULL,
    dwell_seconds REAL NOT NULL,
    min_overlap REAL NOT NULL
);
"""


class Store:
    """Violation records and saved zones in one SQLite file."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            # Databases made by version 1 have no zone_name column.
            if "zone_name" not in {row[1] for row in conn.execute("PRAGMA table_info(violations)")}:
                conn.execute("ALTER TABLE violations ADD COLUMN zone_name TEXT NOT NULL DEFAULT ''")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()  # sqlite3's own context manager commits but never closes

    def add_violation(
        self, source_name: str, zone_name: str, timestamp: float, image_path: Path, event: ViolationEvent
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO violations (created_at, source_name, zone_name, frame_time_seconds,
                   frame_image_path, confidence, vehicle_type, track_id, dwell_time_seconds,
                   overlap_ratio, bbox) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    source_name,
                    zone_name,
                    timestamp,
                    str(image_path),
                    event.confidence,
                    event.vehicle_type,
                    event.track_id,
                    event.dwell_time_seconds,
                    event.overlap_ratio,
                    ",".join(map(str, event.bbox)),
                ),
            )

    def list_violations(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM violations ORDER BY id DESC", conn)

    def clear_violations(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM violations")

    def save_zone(self, zone: Zone) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO zones VALUES (?, ?, ?, ?)",
                (zone.name, json.dumps(zone.polygon), zone.dwell_seconds, zone.min_overlap),
            )

    def list_zones(self) -> dict[str, Zone]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM zones ORDER BY name").fetchall()
        return {r[0]: Zone(r[0], [tuple(p) for p in json.loads(r[1])], r[2], r[3]) for r in rows}

    def delete_zone(self, name: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM zones WHERE name = ?", (name,))
