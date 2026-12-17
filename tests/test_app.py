import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np

from motionai import create_app
from motionai.services.motion import CameraSession, CameraSessionError, MotionDetector


class MotionAIWebTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "motionai.sqlite3"
        self.app = create_app(
            {"TESTING": True, "MOTIONAI_DATABASE": str(self.database_path)}
        )
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_six_pages_render_and_navigation_links_are_valid(self) -> None:
        routes = (
            "/",
            "/dashboard",
            "/live",
            "/configuration",
            "/history",
            "/analytics",
            "/telemetry",
        )
        for route in routes:
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"MotionAI", response.data)
                for destination in (
                    b'href="/dashboard"',
                    b'href="/live"',
                    b'href="/configuration"',
                    b'href="/history"',
                    b'href="/analytics"',
                    b'href="/telemetry"',
                ):
                    self.assertIn(destination, response.data)

    def test_health_summary_and_system_status_endpoints(self) -> None:
        for route in ("/healthz", "/api/health"):
            response = self.client.get(route)
            self.assertEqual(response.status_code, 200)
            health = response.get_json()["data"]
            self.assertEqual(health["status"], "healthy")
            self.assertEqual(health["application_status"], "healthy")
            self.assertEqual(health["database_status"], "connected")

        summary = self.client.get("/api/summary").get_json()["data"]
        self.assertEqual(summary["total_motion_events"], 3)
        self.assertIn(summary["data_source"], {"sample", "mixed", "local-camera"})
        self.assertEqual(len(summary["events_by_hour"]), 24)

        for route in ("/api/system-status", "/api/telemetry"):
            response = self.client.get(route)
            self.assertEqual(response.status_code, 200)
            body = response.get_json()["data"]
            self.assertEqual(body["application"]["status"], "healthy")
            self.assertEqual(body["database"]["engine"], "SQLite")
            self.assertEqual(body["motion_event_count"], 3)
            self.assertIn("usage_percent", body["system"]["cpu"])
            self.assertIn("process_rss_mb", body["system"]["memory"])

    def test_health_returns_503_when_database_cannot_be_opened_without_creating_it(self) -> None:
        missing_path = Path(self.temporary_directory.name) / "missing" / "motionai.sqlite3"
        self.app.config["MOTIONAI_DATABASE"] = str(missing_path)

        response = self.client.get("/healthz")

        self.assertEqual(response.status_code, 503)
        body = response.get_json()
        self.assertEqual(body["data"]["status"], "unhealthy")
        self.assertEqual(body["data"]["database_status"], "unavailable")
        self.assertFalse(missing_path.exists())

    def test_health_check_does_not_change_existing_database_tables(self) -> None:
        database = sqlite3.connect(self.database_path)
        try:
            before = database.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            ).fetchall()
        finally:
            database.close()

        response = self.client.get("/healthz")

        self.assertEqual(response.status_code, 200)
        database = sqlite3.connect(self.database_path)
        try:
            after = database.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            ).fetchall()
        finally:
            database.close()
        self.assertEqual(after, before)

    def test_api_status_and_unknown_api_routes_use_json_responses(self) -> None:
        status = self.client.get("/api/status")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.get_json()["data"]["camera"]["state"], "waiting_for_user")
        self.assertFalse(status.get_json()["data"]["camera"]["device_accessed_by_python"])

        missing = self.client.get("/api/not-a-route")
        self.assertEqual(missing.status_code, 404)
        self.assertFalse(missing.get_json()["ok"])
        wrong_method = self.client.post("/api/summary", json={})
        self.assertEqual(wrong_method.status_code, 405)
        self.assertFalse(wrong_method.get_json()["ok"])

    def test_detection_create_search_date_category_sort_and_delete(self) -> None:
        timestamp = datetime.now(timezone.utc).replace(microsecond=0)
        created = self.client.post(
            "/api/detections",
            json={
                "kind": "vehicle",
                "area_pixels": 832,
                "source": "manual entry",
                "timestamp": timestamp.isoformat(),
                "bounding_box": {"x": 1, "y": 2, "width": 30, "height": 40},
            },
        )
        self.assertEqual(created.status_code, 201)
        item = created.get_json()["data"]["item"]
        self.assertEqual(item["kind"], "vehicle")
        self.assertFalse(item["sample"])

        query = urlencode(
            {
                "q": item["id"],
                "category": "vehicle",
                "start": timestamp.date().isoformat(),
                "end": timestamp.date().isoformat(),
            }
        )
        filtered = self.client.get(f"/api/detections?{query}")
        self.assertEqual(filtered.status_code, 200)
        self.assertEqual(filtered.get_json()["data"]["items"][0]["id"], item["id"])

        oldest = self.client.get("/api/detections?sort=oldest").get_json()["data"]["items"]
        newest = self.client.get("/api/detections?sort=newest").get_json()["data"]["items"]
        self.assertEqual(oldest[0]["timestamp"], min(x["timestamp"] for x in oldest))
        self.assertEqual(newest[0]["timestamp"], max(x["timestamp"] for x in newest))

        deleted = self.client.delete(f"/api/detections/{item['id']}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(
            self.client.delete(f"/api/detections/{item['id']}").status_code,
            404,
        )

    def test_detection_source_filter_separates_demo_camera_and_manual_records(self) -> None:
        for source in (
            "demo simulation",
            "authorized local browser camera",
            "manual entry",
        ):
            response = self.client.post(
                "/api/detections",
                json={"source": source, "area_pixels": 123},
            )
            self.assertEqual(response.status_code, 201)

        demo = self.client.get("/api/detections?source_type=demo").get_json()["data"]
        camera = self.client.get("/api/detections?source_type=camera").get_json()["data"]
        recorded = self.client.get("/api/detections?source_type=recorded").get_json()["data"]
        self.assertEqual(demo["total"], 4)
        self.assertEqual(camera["total"], 1)
        self.assertEqual(recorded["total"], 1)
        self.assertEqual(demo["data_source"], "sample")
        self.assertEqual(camera["data_source"], "local-camera")
        self.assertEqual(recorded["data_source"], "recorded")
        self.assertTrue(all(item["sample"] for item in demo["items"]))
        self.assertEqual(camera["items"][0]["source"], "authorized local browser camera")

        invalid = self.client.get("/api/detections?source_type=external")
        self.assertEqual(invalid.status_code, 400)

    def test_detection_validation_and_invalid_filters_return_json_errors(self) -> None:
        invalid_payloads = (
            {"kind": ["motion"]},
            {"kind": "unknown"},
            {"area_pixels": True},
            {"source": ["demo simulation"]},
            {"bounding_box": {"x": -1}},
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                response = self.client.post("/api/detections", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertFalse(response.get_json()["ok"])

        invalid = self.client.get("/api/detections?sort=random")
        self.assertEqual(invalid.status_code, 400)
        self.assertIn("error", invalid.get_json())

    def test_clear_history_stays_empty_after_database_reinitialization(self) -> None:
        cleared = self.client.delete("/api/detections")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.get_json()["data"]["deleted"], 3)
        self.assertEqual(
            self.client.get("/api/detections").get_json()["data"]["total"],
            0,
        )

        restarted = create_app(
            {"TESTING": True, "MOTIONAI_DATABASE": str(self.database_path)}
        )
        response = restarted.test_client().get("/api/detections")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["data"]["items"], [])

    def test_settings_validate_and_persist_across_app_restart(self) -> None:
        settings = self.client.get("/api/settings").get_json()["data"]["settings"]
        self.assertEqual(settings["detection_interval"], "1000")
        settings["sensitivity"] = "42"
        settings["detection_interval"] = "2000"
        settings["classes"][0]["enabled"] = False
        response = self.client.post("/api/settings", json=settings)
        self.assertEqual(response.status_code, 200)
        saved = response.get_json()["data"]["settings"]

        restarted = create_app(
            {"TESTING": True, "MOTIONAI_DATABASE": str(self.database_path)}
        )
        result = restarted.test_client().get("/api/settings")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.get_json()["data"]["settings"], saved)

    def test_settings_reject_invalid_values(self) -> None:
        invalid = self.client.post(
            "/api/settings",
            json={
                "sensitivity": "101",
                "detection_interval": "300",
                "classes": [],
            },
        )
        self.assertEqual(invalid.status_code, 400)
        self.assertFalse(invalid.get_json()["ok"])

    def test_analytics_uses_recorded_events_and_applies_date_range(self) -> None:
        day = datetime.now(timezone.utc).date().isoformat()
        result = self.client.get(f"/api/analytics?start={day}&end={day}")
        self.assertEqual(result.status_code, 200)
        data = result.get_json()["data"]
        self.assertEqual(data["start"], day)
        self.assertEqual(data["end"], day)
        self.assertEqual(data["total_events"], 3)
        self.assertEqual(len(data["daily_activity"]), 1)
        self.assertEqual(len(data["hourly_activity"]), 24)
        self.assertEqual(data["category_distribution"], [{"category": "motion", "count": 3}])

        invalid_range = self.client.get("/api/analytics?start=2026-01-03&end=2026-01-01")
        self.assertEqual(invalid_range.status_code, 400)

    def test_analytics_compares_selected_period_with_previous_stored_events(self) -> None:
        previous_day = datetime.now(timezone.utc) - timedelta(days=1)
        created = self.client.post(
            "/api/detections",
            json={
                "source": "manual entry",
                "timestamp": previous_day.isoformat(),
                "area_pixels": 10,
            },
        )
        self.assertEqual(created.status_code, 201)

        today = datetime.now(timezone.utc).date().isoformat()
        result = self.client.get(f"/api/analytics?start={today}&end={today}")

        self.assertEqual(result.status_code, 200)
        data = result.get_json()["data"]
        self.assertEqual(data["previous_period"]["total_events"], 1)
        self.assertEqual(data["change"], 2)
        self.assertEqual(data["change_percent"], 200)

    def test_demo_records_are_explicit_and_saved_to_sqlite(self) -> None:
        response = self.client.post(
            "/api/detections",
            json={"source": "demo simulation", "area_pixels": 123},
        )
        self.assertEqual(response.status_code, 201)
        self.assertTrue(response.get_json()["data"]["item"]["sample"])
        results = self.client.get("/api/detections?q=demo+simulation")
        self.assertEqual(results.status_code, 200)
        self.assertTrue(results.get_json()["data"]["items"][0]["sample"])

    def test_all_frontend_assets_are_served(self) -> None:
        for path in ("/static/motionai.js", "/static/motionai.css"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertGreater(len(response.data), 100)
            response.close()

    def test_export_controls_are_present_and_connected_in_client_script(self) -> None:
        history_response = self.client.get("/history")
        analytics_response = self.client.get("/analytics")
        script_response = self.client.get("/static/motionai.js")
        history = history_response.get_data(as_text=True)
        analytics = analytics_response.get_data(as_text=True)
        script = script_response.get_data(as_text=True)
        self.assertIn('id="history-export"', history)
        self.assertIn('id="analytics-export"', analytics)
        self.assertIn('addEventListener("click", exportHistory)', script)
        self.assertIn('addEventListener("click", exportAnalytics)', script)
        self.assertIn("text.replaceAll", script)
        self.assertIn("text/csv", script)
        self.assertEqual(script.count("function exportAnalytics()"), 1)
        history_response.close()
        analytics_response.close()
        script_response.close()

    def test_browser_camera_requires_user_permission_and_stops_cleanly(self) -> None:
        denied = self.client.post(
            "/api/camera/start",
            json={"permission_granted": False, "var_threshold": 50, "min_area": 500},
        )
        self.assertEqual(denied.status_code, 409)

        started = self.client.post(
            "/api/camera/start",
            json={"permission_granted": True, "var_threshold": 50, "min_area": 500},
        )
        self.assertEqual(started.status_code, 201)
        token = started.get_json()["data"]["session_token"]
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        jpeg = cv2.imencode(".jpg", image)[1].tobytes()
        frame = self.client.post(
            "/api/camera/frame",
            data=jpeg,
            content_type="image/jpeg",
            headers={"X-MotionAI-Session": token},
        )
        self.assertEqual(frame.status_code, 200)
        self.assertFalse(frame.get_json()["data"]["motion_detected"])
        stopped = self.client.post("/api/camera/stop", json={"session_token": token})
        self.assertEqual(stopped.status_code, 200)
        self.assertFalse(self.client.get("/api/status").get_json()["data"]["camera"]["capture_active"])

    def test_camera_pause_and_resume_api(self) -> None:
        started = self.client.post(
            "/api/camera/start",
            json={"permission_granted": True, "var_threshold": 50, "min_area": 500},
        )
        token = started.get_json()["data"]["session_token"]
        paused = self.client.post(
            "/api/camera/pause",
            json={"session_token": token, "paused": True},
        )
        self.assertEqual(paused.status_code, 200)
        self.assertEqual(self.client.get("/api/status").get_json()["data"]["camera"]["state"], "paused")

        resumed = self.client.post(
            "/api/camera/pause",
            json={"session_token": token, "paused": False},
        )
        self.assertEqual(resumed.status_code, 200)
        self.assertFalse(self.client.get("/api/status").get_json()["data"]["camera"]["paused"])
        self.assertEqual(
            self.client.post("/api/camera/stop", json={"session_token": token}).status_code,
            200,
        )

    def test_motion_detector_compares_consecutive_frames(self) -> None:
        detector = MotionDetector(var_threshold=20, min_area=1000)
        still = np.zeros((180, 240, 3), dtype=np.uint8)
        still_jpeg = cv2.imencode(".jpg", still)[1].tobytes()
        first = detector.process_jpeg(still_jpeg)
        self.assertEqual(first, [])

        changed = still.copy()
        changed[30:130, 50:160] = (255, 255, 255)
        changed_jpeg = cv2.imencode(".jpg", changed)[1].tobytes()
        detections = detector.process_jpeg(changed_jpeg)
        self.assertTrue(detections)
        self.assertGreater(detections[0]["area_pixels"], 1000)

    def test_invalid_camera_frame_and_session_token_are_rejected(self) -> None:
        session = CameraSession()
        with self.assertRaises(CameraSessionError):
            session.process_frame("invalid", b"not-a-jpeg")

        response = self.client.post(
            "/api/camera/frame",
            data=b"not-a-jpeg",
            content_type="image/jpeg",
            headers={"X-MotionAI-Session": "invalid"},
        )
        self.assertEqual(response.status_code, 409)


if __name__ == "__main__":
    unittest.main()
