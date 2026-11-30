from __future__ import annotations

import secrets
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np


class CameraSessionError(Exception):
    """Raised when a camera session is not in the expected state."""


class FrameError(ValueError):
    """Raised when a submitted local frame cannot be decoded."""


class MotionDetector:
    def __init__(self, var_threshold: int, min_area: int) -> None:
        self._pixel_threshold = var_threshold
        self._min_area = min_area
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._previous_gray: np.ndarray | None = None

    def process_jpeg(self, jpeg: bytes) -> list[dict[str, int]]:
        if not jpeg:
            raise FrameError("The submitted frame is empty.")

        encoded = np.frombuffer(jpeg, dtype=np.uint8)
        try:
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if frame is None:
                raise FrameError("The submitted frame is not a valid JPEG image.")

            height, width = frame.shape[:2]
            scale = min(1.0, 640 / width, 480 / height)
            if scale < 1:
                frame = cv2.resize(
                    frame,
                    (int(width * scale), int(height * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self._previous_gray is None:
                self._previous_gray = gray
                return []
            difference = cv2.absdiff(self._previous_gray, gray)
            self._previous_gray = gray
            _, foreground = cv2.threshold(
                difference,
                self._pixel_threshold,
                255,
                cv2.THRESH_BINARY,
            )
            foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, self._kernel)
            contours, _ = cv2.findContours(
                foreground,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
        except cv2.error as error:
            raise FrameError("OpenCV could not process the submitted frame.") from error

        detections = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = int(cv2.contourArea(contour))
            if area < self._min_area:
                continue
            x, y, box_width, box_height = cv2.boundingRect(contour)
            detections.append(
                {
                    "x": int(x),
                    "y": int(y),
                    "width": int(box_width),
                    "height": int(box_height),
                    "area_pixels": area,
                }
            )
            if len(detections) == 5:
                break
        return detections


class CameraSession:
    """Processes browser-authorized frames in memory; it never opens or stores video."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active = False
        self._paused = False
        self._has_started = False
        self._token: str | None = None
        self._detector: MotionDetector | None = None
        self._events: deque[dict[str, Any]] = deque(maxlen=200)
        self._last_event_at = 0.0
        self._last_frame_at: str | None = None

    @property
    def has_started(self) -> bool:
        with self._lock:
            return self._has_started

    def start(self, permission_granted: bool, var_threshold: int, min_area: int) -> str:
        if permission_granted is not True:
            raise CameraSessionError("Browser camera permission must be granted first.")
        if not 5 <= var_threshold <= 100:
            raise ValueError("Motion sensitivity must be between 5 and 100.")
        if not 100 <= min_area <= 20_000:
            raise ValueError("Minimum motion area must be between 100 and 20000 pixels.")

        with self._lock:
            if self._active:
                raise CameraSessionError("A local camera session is already active.")
            self._token = secrets.token_urlsafe(24)
            self._detector = MotionDetector(var_threshold, min_area)
            self._active = True
            self._paused = False
            self._has_started = True
            self._events.clear()
            self._last_event_at = 0.0
            self._last_frame_at = None
            return self._token

    def process_frame(self, token: str | None, jpeg: bytes) -> dict[str, Any]:
        with self._lock:
            if not self._active or not self._token or not token:
                raise CameraSessionError("Start a camera session before sending frames.")
            if not secrets.compare_digest(token, self._token):
                raise CameraSessionError("The camera session token is invalid.")
            if self._paused:
                raise CameraSessionError("The local camera session is paused.")
            if self._detector is None:
                raise CameraSessionError("The motion detector is not available.")

            detections = self._detector.process_jpeg(jpeg)
            now = datetime.now(timezone.utc)
            self._last_frame_at = now.isoformat(timespec="seconds").replace("+00:00", "Z")
            event = None
            monotonic_now = time.monotonic()
            if detections and monotonic_now - self._last_event_at >= 1.0:
                first = detections[0]
                event = {
                    "id": f"MOTION-{now.strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(2)}",
                    "timestamp": self._last_frame_at,
                    "kind": "motion",
                    "area_pixels": first["area_pixels"],
                    "bounding_box": {
                        key: first[key] for key in ("x", "y", "width", "height")
                    },
                    "source": "authorized local browser camera",
                    "sample": False,
                }
                self._events.appendleft(event)
                self._last_event_at = monotonic_now

            return {
                "motion_detected": bool(detections),
                "objects": detections,
                "event": event,
                "processed_at": self._last_frame_at,
            }

    def set_paused(self, token: str | None, paused: bool) -> None:
        with self._lock:
            if not self._active or not self._token or not token:
                raise CameraSessionError("Start a camera session before changing its state.")
            if not secrets.compare_digest(token, self._token):
                raise CameraSessionError("The camera session token is invalid.")
            self._paused = paused

    def stop(self, token: str | None) -> None:
        with self._lock:
            if self._active and (
                not token or not self._token or not secrets.compare_digest(token, self._token)
            ):
                raise CameraSessionError("The camera session token is invalid.")
            self._active = False
            self._paused = False
            self._token = None
            self._detector = None

    def detections(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(event) for event in list(self._events)[:limit]]

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._active and self._paused:
                state = "paused"
            elif self._active and self._last_frame_at:
                state = "active"
            elif self._active:
                state = "awaiting_first_frame"
            elif self._has_started:
                state = "stopped"
            else:
                state = "waiting_for_user"
            return {
                "state": state,
                "capture_active": self._active,
                "paused": self._paused,
                "permission_granted": self._has_started,
                "last_frame_at": self._last_frame_at,
                "device_accessed_by_python": False,
            }
