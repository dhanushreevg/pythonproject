from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from flask import Flask, current_app

from motionai.data import sample_detections


DEFAULT_SETTINGS: dict[str, Any] = {
    "sensitivity": "75",
    "detection_interval": "1000",
    "min_trigger_duration": "500",
    "classes": [
        {"name": "Person Detection", "enabled": True},
        {"name": "Vehicle Detection", "enabled": True},
        {"name": "Animal Detection", "enabled": False},
        {"name": "Other Object Detection", "enabled": True},
    ],
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _database_path(app: Flask | None = None) -> Path:
    active_app = app or current_app
    return Path(active_app.config["MOTIONAI_DATABASE"])


@contextmanager
def _connect(app: Flask | None = None) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(_database_path(app), timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def check_database_connection() -> None:
    database_uri = f"{_database_path().resolve().as_uri()}?mode=rw"
    connection = sqlite3.connect(database_uri, uri=True, timeout=5)
    try:
        result = connection.execute("SELECT 1").fetchone()
        if result is None or result[0] != 1:
            raise sqlite3.DatabaseError("SQLite health query returned an unexpected result.")
    finally:
        connection.close()


def init_database(app: Flask) -> None:
    path = _database_path(app)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(app) as database:
        database.executescript(
            """
            CREATE TABLE IF NOT EXISTS demo_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                settings_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS motion_events (
                event_id TEXT PRIMARY KEY,
                occurred_at TEXT NOT NULL,
                kind TEXT NOT NULL,
                area_pixels INTEGER NOT NULL,
                bounding_box_json TEXT NOT NULL,
                source TEXT NOT NULL,
                sample_data INTEGER NOT NULL CHECK (sample_data IN (0, 1))
            );
            CREATE INDEX IF NOT EXISTS idx_motion_events_time
                ON motion_events (occurred_at DESC);
            CREATE INDEX IF NOT EXISTS idx_motion_events_sample_time
                ON motion_events (sample_data, occurred_at DESC);
            CREATE TABLE IF NOT EXISTS telemetry_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                occurred_at TEXT NOT NULL,
                level TEXT NOT NULL,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL,
                sample_data INTEGER NOT NULL CHECK (sample_data IN (0, 1))
            );
            CREATE TABLE IF NOT EXISTS app_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )

        settings_row = database.execute(
            "SELECT settings_json FROM demo_settings WHERE id = 1"
        ).fetchone()
        if settings_row is None:
            database.execute(
                "INSERT INTO demo_settings (id, settings_json, updated_at) VALUES (1, ?, ?)",
                (json.dumps(DEFAULT_SETTINGS), _utc_now()),
            )
        else:
            stored_settings = json.loads(settings_row["settings_json"])
            migrated_classes = []
            for item in stored_settings.get("classes", []):
                name = item.get("name")
                if name == "Other / Drones & Packages":
                    name = "Other Object Detection"
                if name in {
                    "Person Detection",
                    "Vehicle Detection",
                    "Animal Detection",
                    "Other Object Detection",
                }:
                    migrated_classes.append(
                        {"name": name, "enabled": bool(item.get("enabled", False))}
                    )
            migrated = {
                "sensitivity": str(stored_settings.get("sensitivity", "75")),
                "detection_interval": str(stored_settings.get("detection_interval", "1000")),
                "classes": migrated_classes or DEFAULT_SETTINGS["classes"],
            }
            if migrated != stored_settings:
                database.execute(
                    "UPDATE demo_settings SET settings_json = ?, updated_at = ? WHERE id = 1",
                    (json.dumps(migrated), _utc_now()),
                )

        seeded = database.execute(
            "SELECT value FROM app_metadata WHERE key = 'sample_motion_events_seeded'"
        ).fetchone()
        if seeded is None:
            has_events = database.execute(
                "SELECT 1 FROM motion_events LIMIT 1"
            ).fetchone()
            if has_events is None:
                for event in sample_detections():
                    _insert_motion_event(database, event)
            database.execute(
                "INSERT INTO app_metadata (key, value) VALUES ('sample_motion_events_seeded', '1')"
            )

        if database.execute("SELECT 1 FROM telemetry_events LIMIT 1").fetchone() is None:
            for message, event_type in (
                ("Sample telemetry history initialized.", "sample_initialized"),
                ("Sample API health check completed.", "sample_api_check"),
            ):
                database.execute(
                    """
                    INSERT INTO telemetry_events
                        (occurred_at, level, event_type, message, sample_data)
                    VALUES (?, 'info', ?, ?, 1)
                    """,
                    (_utc_now(), event_type, message),
                )

    record_telemetry_event(
        "info",
        "application_started",
        "Local Flask application started.",
        sample_data=False,
        app=app,
    )
    app.logger.info("Initialized SQLite demo store at %s", path)


def _insert_motion_event(database: sqlite3.Connection, event: dict[str, Any]) -> None:
    database.execute(
        """
        INSERT OR IGNORE INTO motion_events
            (event_id, occurred_at, kind, area_pixels, bounding_box_json, source, sample_data)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event["id"],
            event["timestamp"],
            event["kind"],
            int(event["area_pixels"]),
            json.dumps(event["bounding_box"]),
            event["source"],
            int(bool(event.get("sample", False))),
        ),
    )


def save_motion_event(event: dict[str, Any]) -> None:
    with _connect() as database:
        _insert_motion_event(database, event)
        database.execute(
            """
            INSERT INTO telemetry_events
                (occurred_at, level, event_type, message, sample_data)
            VALUES (?, 'info', 'motion_event', ?, 0)
            """,
            (_utc_now(), "Local motion region recorded; no video frame was stored."),
        )


def get_motion_events(
    *,
    sample_data: bool | None = None,
    limit: int = 100000,
) -> list[dict[str, Any]]:
    query = "SELECT * FROM motion_events"
    parameters: tuple[Any, ...] = ()
    if sample_data is not None:
        query += " WHERE sample_data = ?"
        parameters = (int(sample_data),)
    query += " ORDER BY occurred_at DESC, event_id DESC LIMIT ?"
    parameters += (limit,)
    with _connect() as database:
        rows = database.execute(query, parameters).fetchall()
    return [
        {
            "id": row["event_id"],
            "timestamp": row["occurred_at"],
            "kind": row["kind"],
            "area_pixels": row["area_pixels"],
            "bounding_box": json.loads(row["bounding_box_json"]),
            "source": row["source"],
            "sample": bool(row["sample_data"]),
        }
        for row in rows
    ]


def delete_motion_event(event_id: str) -> bool:
    with _connect() as database:
        cursor = database.execute(
            "DELETE FROM motion_events WHERE event_id = ?",
            (event_id,),
        )
    return cursor.rowcount > 0


def delete_motion_events() -> int:
    with _connect() as database:
        cursor = database.execute("DELETE FROM motion_events")
    return cursor.rowcount


def get_settings() -> dict[str, Any]:
    with _connect() as database:
        row = database.execute(
            "SELECT settings_json FROM demo_settings WHERE id = 1"
        ).fetchone()
    if row is None:
        raise RuntimeError("The local settings row is missing from SQLite.")
    return json.loads(row["settings_json"])


def save_settings(settings: dict[str, Any]) -> str:
    updated_at = _utc_now()
    with _connect() as database:
        database.execute(
            """
            INSERT INTO demo_settings (id, settings_json, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                settings_json = excluded.settings_json,
                updated_at = excluded.updated_at
            """,
            (json.dumps(settings, separators=(",", ":"), sort_keys=True), updated_at),
        )
        database.execute(
            """
            INSERT INTO telemetry_events
                (occurred_at, level, event_type, message, sample_data)
            VALUES (?, 'info', 'settings_saved', ?, 0)
            """,
            (updated_at, "Demonstration configuration saved to local SQLite."),
        )
    return updated_at


def record_telemetry_event(
    level: str,
    event_type: str,
    message: str,
    *,
    sample_data: bool,
    app: Flask | None = None,
) -> None:
    with _connect(app) as database:
        database.execute(
            """
            INSERT INTO telemetry_events
                (occurred_at, level, event_type, message, sample_data)
            VALUES (?, ?, ?, ?, ?)
            """,
            (_utc_now(), level, event_type, message, int(sample_data)),
        )


def get_telemetry_events(limit: int = 30) -> list[dict[str, Any]]:
    with _connect() as database:
        rows = database.execute(
            """
            SELECT occurred_at, level, event_type, message, sample_data
            FROM telemetry_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "timestamp": row["occurred_at"],
            "level": row["level"],
            "type": row["event_type"],
            "message": row["message"],
            "sample_data": bool(row["sample_data"]),
        }
        for row in rows
    ]


def database_counts() -> dict[str, int]:
    with _connect() as database:
        return {
            "motion_events": database.execute(
                "SELECT COUNT(*) FROM motion_events"
            ).fetchone()[0],
            "telemetry_events": database.execute(
                "SELECT COUNT(*) FROM telemetry_events"
            ).fetchone()[0],
        }
