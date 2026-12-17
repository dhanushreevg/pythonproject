from __future__ import annotations

import secrets
import sqlite3
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    make_response,
    render_template,
    request,
    send_from_directory,
)
from werkzeug.exceptions import BadRequest, NotFound

from motionai.data import summarize_detections
from motionai.services.motion import CameraSession, CameraSessionError, FrameError
from motionai.services.telemetry import system_metrics
from motionai.settings import normalize_settings
from motionai.storage import (
    database_counts,
    check_database_connection,
    delete_motion_event,
    delete_motion_events,
    get_motion_events,
    get_settings,
    get_telemetry_events,
    record_telemetry_event,
    save_motion_event,
    save_settings,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCREEN_ROOT = PROJECT_ROOT / "stitch_screens"
SCREEN_DIRS = {
    "dashboard": "motionai_command_dashboard",
    "live": "live_monitoring_multi_camera_matrix",
    "configuration": "object_detection_ai_configuration",
    "history": "detection_history_incident_forensics",
    "analytics": "surveillance_intelligence_analytics",
    "telemetry": "cybernetic_telemetry",
}
PAGE_TITLES = {
    "dashboard": "Dashboard",
    "live": "Live Monitoring",
    "configuration": "Object Detection",
    "history": "Detection History",
    "analytics": "Analytics",
    "telemetry": "Cybernetic Telemetry",
}
web = Blueprint("web", __name__)


def _session() -> CameraSession:
    return current_app.extensions["motionai.camera_session"]


def _success(data: dict[str, Any], status: int = 200) -> tuple[Response, int]:
    return jsonify({"ok": True, "data": data}), status


def _failure(message: str, status: int) -> tuple[Response, int]:
    return jsonify({"ok": False, "error": {"message": message}}), status


def _data_source(items: list[dict[str, Any]]) -> str:
    sample_count = sum(bool(item["sample"]) for item in items)
    local_count = len(items) - sample_count
    camera_count = sum(
        item["source"] == "authorized local browser camera"
        for item in items
    )
    if not items:
        source = "empty"
    elif local_count and sample_count:
        source = "mixed"
    elif sample_count:
        source = "sample"
    elif camera_count:
        source = "local-camera" if camera_count == local_count else "mixed"
    else:
        source = "recorded"
    return source


def _events() -> tuple[list[dict[str, Any]], str]:
    items = get_motion_events(sample_data=None)
    return items, _data_source(items)


def _parse_bound(value: str, name: str) -> datetime:
    try:
        if len(value) == 10:
            parsed_date = date.fromisoformat(value)
            return datetime.combine(
                parsed_date,
                time.min if name == "start" else time.max,
                tzinfo=timezone.utc,
            )
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{name} must be an ISO date or timestamp.") from error
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _filtered_events(*, ignore_date_filters: bool = False) -> tuple[list[dict[str, Any]], str]:
    items, _ = _events()
    query = request.args.get("q", "").strip().casefold()
    category = request.args.get("category", "").strip().casefold()
    source_type = request.args.get("source_type", "").strip().casefold()
    start_value = request.args.get("start")
    end_value = request.args.get("end")
    if source_type and source_type not in {"demo", "camera", "recorded"}:
        raise ValueError("source_type must be demo, camera, or recorded.")
    start = _parse_bound(start_value, "start") if start_value and not ignore_date_filters else None
    end = _parse_bound(end_value, "end") if end_value and not ignore_date_filters else None
    if start and end and start > end:
        raise ValueError("start must be earlier than or equal to end.")
    filtered = []
    for item in items:
        searchable = " ".join(
            str(item.get(key, ""))
            for key in ("id", "kind", "source", "timestamp")
        ).casefold()
        timestamp = datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00"))
        if query and query not in searchable:
            continue
        if category and category != item["kind"].casefold():
            continue
        is_camera_event = (
            not item["sample"]
            and item["source"] == "authorized local browser camera"
        )
        if source_type == "demo" and not item["sample"]:
            continue
        if source_type == "camera" and not is_camera_event:
            continue
        if source_type == "recorded" and (item["sample"] or is_camera_event):
            continue
        if start and timestamp < start:
            continue
        if end and timestamp > end:
            continue
        filtered.append(item)
    return filtered, _data_source(filtered)


def _render_page(page: str) -> Response:
    return make_response(
        render_template(f"{page}.html", page=page, title=PAGE_TITLES[page])
    )


@web.get("/")
@web.get("/dashboard")
def dashboard() -> Response:
    return _render_page("dashboard")


@web.get("/live")
def live_monitoring() -> Response:
    return _render_page("live")


@web.get("/configuration")
def configuration() -> Response:
    return _render_page("configuration")


@web.get("/history")
def detection_history() -> Response:
    return _render_page("history")


@web.get("/analytics")
def analytics() -> Response:
    return _render_page("analytics")


@web.get("/telemetry")
def telemetry() -> Response:
    return _render_page("telemetry")


@web.get("/screens/<screen_id>/<path:filename>")
def screen_asset(screen_id: str, filename: str) -> Response | tuple[Response, int]:
    directory = SCREEN_DIRS.get(screen_id)
    if directory is None:
        return _failure("No exported screen exists at this path.", 404)
    try:
        return send_from_directory(SCREEN_ROOT / directory, filename, conditional=True)
    except NotFound:
        return _failure("The requested screen asset does not exist.", 404)


@web.get("/healthz")
@web.get("/api/health")
def health() -> tuple[Response, int]:
    try:
        check_database_connection()
    except sqlite3.Error:
        current_app.logger.exception("SQLite health check failed")
        return (
            jsonify(
                {
                    "ok": False,
                    "data": {
                        "status": "unhealthy",
                        "application_status": "degraded",
                        "database_status": "unavailable",
                    },
                    "error": {"message": "SQLite is unavailable."},
                }
            ),
            503,
        )
    return _success(
        {
            "status": "healthy",
            "application_status": "healthy",
            "database_status": "connected",
        }
    )


@web.get("/api/status")
def api_status() -> tuple[Response, int]:
    try:
        _, source = _events()
        camera = _session().status()
    except sqlite3.Error:
        current_app.logger.exception("Could not read MotionAI status from SQLite")
        return _failure("Local application status is temporarily unavailable.", 503)
    return _success(
        {
            "mode": source,
            "sample_data": source in {"sample", "mixed"},
            "data_source": source,
            "camera": camera,
            "message": (
                "Sample event records are for demonstration only; no camera is being accessed."
                if source == "sample"
                else "Camera access requires explicit browser permission; frames are processed locally in memory."
            ),
        }
    )


@web.get("/api/summary")
def api_summary() -> tuple[Response, int]:
    try:
        items, source = _events()
        summary = summarize_detections(items)
        summary["active_cameras"] = int(_session().status()["capture_active"])
    except sqlite3.Error:
        current_app.logger.exception("Could not read MotionAI summary from SQLite")
        return _failure("Local summary data is temporarily unavailable.", 503)
    return _success(
        {
            "sample_data": source in {"sample", "mixed"},
            "data_source": source,
            **summary,
        }
    )


@web.get("/api/detections")
def api_detections() -> tuple[Response, int]:
    try:
        limit = int(request.args.get("limit", "500"))
        offset = int(request.args.get("offset", "0"))
        items, source = _filtered_events()
    except ValueError as error:
        return _failure(str(error), 400)
    except sqlite3.Error:
        current_app.logger.exception("Could not read motion events from SQLite")
        return _failure("Motion event records are temporarily unavailable.", 503)
    if not 1 <= limit <= 100000 or offset < 0:
        return _failure("limit must be 1-100000 and offset must be non-negative.", 400)
    sort_order = request.args.get("sort", "newest").casefold()
    if sort_order not in {"newest", "oldest"}:
        return _failure("sort must be newest or oldest.", 400)
    items.sort(key=lambda item: (item["timestamp"], item["id"]), reverse=sort_order == "newest")
    return _success(
        {
            "sample_data": source in {"sample", "mixed"},
            "data_source": source,
            "items": items[offset : offset + limit],
            "total": len(items),
            "limit": limit,
            "offset": offset,
            "sort": sort_order,
        }
    )


@web.post("/api/detections")
def api_create_detection() -> tuple[Response, int]:
    if not request.is_json:
        return _failure("Send the motion event as application/json.", 415)
    try:
        payload = request.get_json()
    except BadRequest:
        return _failure("The motion event request contains invalid JSON.", 400)
    if not isinstance(payload, dict):
        return _failure("A motion event must be a JSON object.", 400)

    kind = payload.get("kind", "motion")
    if not isinstance(kind, str) or kind not in {"motion", "person", "vehicle", "animal", "other"}:
        return _failure("kind must be motion, person, vehicle, animal, or other.", 400)
    area = payload.get("area_pixels", 0)
    if isinstance(area, bool) or not isinstance(area, int) or not 0 <= area <= 100_000_000:
        return _failure("area_pixels must be an integer from 0 to 100000000.", 400)
    source = payload.get("source", "manual entry")
    if not isinstance(source, str) or source not in {"manual entry", "demo simulation", "authorized local browser camera"}:
        return _failure("source is not a supported event source.", 400)
    timestamp_value = payload.get("timestamp")
    try:
        timestamp = (
            _parse_bound(timestamp_value, "timestamp").astimezone(timezone.utc)
            if isinstance(timestamp_value, str)
            else datetime.now(timezone.utc)
        )
    except ValueError as error:
        return _failure(str(error), 400)
    bounding_box = payload.get("bounding_box", {})
    if not isinstance(bounding_box, dict):
        return _failure("bounding_box must be a JSON object.", 400)
    normalized_box: dict[str, int] = {}
    for key in ("x", "y", "width", "height"):
        value = bounding_box.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100_000:
            return _failure(f"bounding_box.{key} must be a non-negative integer.", 400)
        normalized_box[key] = value
    event = {
        "id": f"MOTION-{timestamp.strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(3)}",
        "timestamp": timestamp.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "kind": kind,
        "area_pixels": area,
        "bounding_box": normalized_box,
        "source": source,
        "sample": source == "demo simulation",
    }
    try:
        save_motion_event(event)
    except sqlite3.Error:
        current_app.logger.exception("Could not persist a motion event")
        return _failure("The motion event could not be saved to SQLite.", 503)
    return _success({"item": event}, 201)


@web.delete("/api/detections/<event_id>")
def api_delete_detection(event_id: str) -> tuple[Response, int]:
    try:
        deleted = delete_motion_event(event_id)
    except sqlite3.Error:
        current_app.logger.exception("Could not delete motion event %s", event_id)
        return _failure("The motion event could not be deleted.", 503)
    if not deleted:
        return _failure("The requested motion event does not exist.", 404)
    return _success({"deleted": event_id})


@web.delete("/api/detections")
def api_clear_detections() -> tuple[Response, int]:
    try:
        deleted = delete_motion_events()
    except sqlite3.Error:
        current_app.logger.exception("Could not clear motion events")
        return _failure("Motion history could not be cleared.", 503)
    return _success({"deleted": deleted})


@web.get("/api/settings")
def api_get_settings() -> tuple[Response, int]:
    try:
        return _success({"settings": get_settings()})
    except sqlite3.Error:
        current_app.logger.exception("Could not read MotionAI settings from SQLite")
        return _failure("Local settings are temporarily unavailable.", 503)


@web.route("/api/settings", methods=["POST", "PUT"])
def api_save_settings() -> tuple[Response, int]:
    if not request.is_json:
        return _failure("Send settings as application/json.", 415)
    try:
        payload = request.get_json()
    except BadRequest:
        return _failure("The settings request contains invalid JSON.", 400)
    try:
        settings = normalize_settings(payload)
        updated_at = save_settings(settings)
    except (TypeError, ValueError) as error:
        return _failure(str(error), 400)
    except sqlite3.Error:
        current_app.logger.exception("Could not persist MotionAI settings")
        return _failure("Local settings could not be saved to SQLite.", 503)
    return _success({"settings": settings, "updated_at": updated_at})


@web.get("/api/analytics")
def api_analytics() -> tuple[Response, int]:
    try:
        items, source = _filtered_events(ignore_date_filters=True)
    except ValueError as error:
        return _failure(str(error), 400)
    except sqlite3.Error:
        current_app.logger.exception("Could not read analytics events from SQLite")
        return _failure("Analytics data is temporarily unavailable.", 503)
    end_value = request.args.get("end")
    try:
        end = _parse_bound(end_value, "end").date() if end_value else datetime.now(timezone.utc).date()
    except ValueError as error:
        return _failure(str(error), 400)
    days = 7
    start_value = request.args.get("start")
    if start_value:
        try:
            start = _parse_bound(start_value, "start").date()
        except ValueError as error:
            return _failure(str(error), 400)
        days = (end - start).days + 1
        if not 1 <= days <= 366:
            return _failure("The analytics date range must be 1-366 days.", 400)
    else:
        start = end - timedelta(days=days - 1)

    selected = []
    for item in items:
        occurred = datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00")).astimezone(timezone.utc)
        if start <= occurred.date() <= end:
            selected.append(item)
    previous_start = start - timedelta(days=days)
    previous_end = start - timedelta(days=1)
    previous_total = sum(
        previous_start
        <= datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00"))
        .astimezone(timezone.utc)
        .date()
        <= previous_end
        for item in items
    )
    event_change = len(selected) - previous_total
    percent_change = (
        round(event_change * 100 / previous_total, 1)
        if previous_total
        else None
    )
    day_counts: dict[str, int] = {}
    hour_counts: dict[str, int] = {f"{hour:02d}:00": 0 for hour in range(24)}
    category_counts: dict[str, int] = {}
    for item in selected:
        occurred = datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00")).astimezone(timezone.utc)
        day_key = occurred.date().isoformat()
        day_counts[day_key] = day_counts.get(day_key, 0) + 1
        hour_key = occurred.strftime("%H:00")
        hour_counts[hour_key] += 1
        category_counts[item["kind"]] = category_counts.get(item["kind"], 0) + 1
    daily = [
        {"date": (start + timedelta(days=index)).isoformat(), "count": day_counts.get((start + timedelta(days=index)).isoformat(), 0)}
        for index in range(days)
    ]
    weekly_start = end - timedelta(days=6)
    weekly = [
        {"date": (weekly_start + timedelta(days=index)).isoformat(), "count": day_counts.get((weekly_start + timedelta(days=index)).isoformat(), 0)}
        for index in range(7)
    ]
    selected_hours = [
        {"hour": key, "count": value}
        for key, value in hour_counts.items()
    ]
    return _success(
        {
            "sample_data": source in {"sample", "mixed"},
            "data_source": source,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "total_events": len(selected),
            "previous_period": {
                "start": previous_start.isoformat(),
                "end": previous_end.isoformat(),
                "total_events": previous_total,
            },
            "change": event_change,
            "change_percent": percent_change,
            "daily_activity": daily,
            "weekly_activity": weekly,
            "hourly_activity": selected_hours,
            "category_distribution": [
                {"category": category, "count": count}
                for category, count in sorted(category_counts.items())
            ],
        }
    )


@web.get("/api/system-status")
@web.get("/api/telemetry")
def api_system_status() -> tuple[Response, int]:
    started = perf_counter()
    try:
        counts = database_counts()
        events = get_telemetry_events()
        motion_events, source = _events()
    except sqlite3.Error:
        current_app.logger.exception("Could not read local system telemetry from SQLite")
        return _failure("System telemetry is temporarily unavailable.", 503)
    metrics = system_metrics(current_app.extensions["motionai.started_at"])
    return _success(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "application": {
                "status": "healthy",
                "uptime_seconds": metrics["uptime_seconds"],
                "python_version": sys.version.split()[0],
            },
            "api": {
                "status": "available",
                "reachable": True,
                "response_build_ms": round((perf_counter() - started) * 1000, 3),
            },
            "database": {"status": "healthy", "engine": "SQLite", **counts},
            "camera": _session().status(),
            "system": {"cpu": metrics["cpu"], "memory": metrics["memory"]},
            "motion_event_count": len(motion_events),
            "data_source": source,
            "last_activity_at": motion_events[0]["timestamp"] if motion_events else None,
            "events": events,
            "sample_data": any(event["sample_data"] for event in events) or source in {"sample", "mixed"},
        }
    )


@web.post("/api/camera/start")
def api_camera_start() -> tuple[Response, int]:
    if not request.is_json:
        return _failure("Send camera settings as application/json.", 415)
    try:
        payload = request.get_json()
    except BadRequest:
        return _failure("The camera settings request contains invalid JSON.", 400)
    if not isinstance(payload, dict):
        return _failure("Camera settings must be a JSON object.", 400)
    permission_granted = payload.get("permission_granted") is True
    var_threshold = payload.get("var_threshold", 50)
    min_area = payload.get("min_area", 800)
    if (
        isinstance(var_threshold, bool)
        or not isinstance(var_threshold, int)
        or isinstance(min_area, bool)
        or not isinstance(min_area, int)
    ):
        return _failure("Motion settings must be integers.", 400)
    try:
        token = _session().start(permission_granted, var_threshold, min_area)
        record_telemetry_event(
            "info", "camera_session_started",
            "A browser-authorized local camera session started.", sample_data=False,
        )
    except CameraSessionError as error:
        return _failure(str(error), 409)
    except ValueError as error:
        return _failure(str(error), 400)
    except sqlite3.Error:
        _session().stop(token)
        current_app.logger.exception("Could not record local camera startup in SQLite")
        return _failure("The camera session could not be recorded in SQLite.", 503)
    return _success({"session_token": token, "state": "awaiting_first_frame"}, 201)


@web.post("/api/camera/frame")
def api_camera_frame() -> tuple[Response, int]:
    if request.mimetype != "image/jpeg":
        return _failure("Frame content type must be image/jpeg.", 415)
    try:
        result = _session().process_frame(
            request.headers.get("X-MotionAI-Session"),
            request.get_data(cache=False),
        )
    except CameraSessionError as error:
        return _failure(str(error), 409)
    except FrameError as error:
        return _failure(str(error), 400)
    if result["event"]:
        try:
            save_motion_event(result["event"])
        except sqlite3.Error:
            current_app.logger.exception("Could not persist a local motion event")
            return _failure("The motion event could not be saved to SQLite.", 503)
    return _success(result)


@web.post("/api/camera/pause")
def api_camera_pause() -> tuple[Response, int]:
    if not request.is_json:
        return _failure("Send the camera session state as application/json.", 415)
    try:
        payload = request.get_json()
    except BadRequest:
        return _failure("The camera session request contains invalid JSON.", 400)
    if not isinstance(payload, dict) or not isinstance(payload.get("paused"), bool):
        return _failure("paused must be a boolean in a JSON object.", 400)
    token = payload.get("session_token")
    if not isinstance(token, str):
        return _failure("session_token must be a string.", 400)
    try:
        _session().set_paused(token, payload["paused"])
        record_telemetry_event(
            "info",
            "camera_session_paused" if payload["paused"] else "camera_session_resumed",
            "The local browser camera state changed.",
            sample_data=False,
        )
    except CameraSessionError as error:
        return _failure(str(error), 409)
    except sqlite3.Error:
        current_app.logger.exception("Could not record local camera state in SQLite")
        return _failure("The camera state changed but could not be recorded in SQLite.", 503)
    return _success({"state": "paused" if payload["paused"] else "active"})


@web.post("/api/camera/stop")
def api_camera_stop() -> tuple[Response, int]:
    if not request.is_json:
        return _failure("Send the camera session token as application/json.", 415)
    try:
        payload = request.get_json()
    except BadRequest:
        return _failure("The camera stop request contains invalid JSON.", 400)
    if not isinstance(payload, dict) or not isinstance(payload.get("session_token"), str):
        return _failure("The camera session token must be a JSON string.", 400)
    try:
        _session().stop(payload["session_token"])
        record_telemetry_event(
            "info", "camera_session_stopped",
            "The browser-authorized local camera session stopped.", sample_data=False,
        )
    except CameraSessionError as error:
        return _failure(str(error), 409)
    except sqlite3.Error:
        current_app.logger.exception("Could not record camera stop in SQLite")
        return _failure("The camera stopped but its event could not be recorded.", 503)
    return _success({"state": "stopped", "video_saved": False})
