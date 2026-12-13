from __future__ import annotations

import secrets
import sqlite3
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask

from motionai.storage import save_object_detection_event


COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

_GROUPS = {
    "person": {"person"},
    "vehicle": {
        "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    },
    "animal": {
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe",
    },
}


def _category_group(category: str) -> str:
    for group, categories in _GROUPS.items():
        if category in categories:
            return group
    return "other"


class OnnxYoloDetector:
    """Runs inference using a COCO ONNX model."""

    def __init__(
        self,
        model_path: Path,
        input_size: int = 640,
        model_format: str = "yolov8",
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError("The configured object detection model was not found.")
        if input_size < 32 or input_size > 2048:
            raise ValueError("The object detection model input size is invalid.")
        if model_format not in {"yolox", "yolov5", "yolov8"}:
            raise ValueError("The object detection model format is unsupported.")
        if model_format == "yolox" and input_size % 32:
            raise ValueError("YOLOX input size must be divisible by 32.")
        self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self._input_size = input_size
        self._model_format = model_format

    def detect(
        self,
        jpeg: bytes,
        confidence_threshold: float,
        enabled_groups: set[str],
    ) -> list[dict[str, Any]]:
        encoded = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("The object detection frame is not a valid JPEG image.")

        height, width = frame.shape[:2]
        if self._model_format == "yolox":
            scale = min(self._input_size / width, self._input_size / height)
            resized_width = max(1, int(width * scale))
            resized_height = max(1, int(height * scale))
            resized = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                (resized_width, resized_height),
                interpolation=cv2.INTER_LINEAR,
            )
            padded = np.full(
                (self._input_size, self._input_size, 3),
                114,
                dtype=np.uint8,
            )
            padded[:resized_height, :resized_width] = resized
            blob = cv2.dnn.blobFromImage(
                padded,
                scalefactor=1.0,
                size=(self._input_size, self._input_size),
                swapRB=False,
                crop=False,
            )
            predictions = self._decode_yolox_output(self._net, blob, self._input_size)
            scale_x = width / resized_width
            scale_y = height / resized_height
        else:
            blob = cv2.dnn.blobFromImage(
                frame,
                scalefactor=1 / 255.0,
                size=(self._input_size, self._input_size),
                swapRB=True,
                crop=False,
            )
            self._net.setInput(blob)
            predictions = self._decode_output(self._net.forward())
            scale_x = width / self._input_size
            scale_y = height / self._input_size

        boxes: list[list[int]] = []
        scores: list[float] = []
        labels: list[int] = []
        for prediction in predictions:
            values = np.asarray(prediction, dtype=np.float32)
            if not np.isfinite(values).all():
                continue
            has_objectness = values.size == len(COCO_CLASSES) + 5
            class_scores = values[5:] if has_objectness else values[4:]
            if has_objectness:
                class_scores = class_scores * values[4]
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])
            category = COCO_CLASSES[class_id]
            if (
                not 0 <= score <= 1
                or score < confidence_threshold
                or _category_group(category) not in enabled_groups
            ):
                continue

            center_x, center_y, box_width, box_height = values[:4]
            x = max(0, int((center_x - box_width / 2) * scale_x))
            y = max(0, int((center_y - box_height / 2) * scale_y))
            right = min(width, int((center_x + box_width / 2) * scale_x))
            bottom = min(height, int((center_y + box_height / 2) * scale_y))
            if right <= x or bottom <= y:
                continue
            boxes.append([x, y, right - x, bottom - y])
            scores.append(score)
            labels.append(class_id)

        if not boxes:
            return []
        indices: list[int] = []
        for label in set(labels):
            class_indices = [index for index, value in enumerate(labels) if value == label]
            kept = cv2.dnn.NMSBoxes(
                [boxes[index] for index in class_indices],
                [scores[index] for index in class_indices],
                confidence_threshold,
                0.45,
            )
            if kept is not None:
                indices.extend(
                    class_indices[index]
                    for index in np.asarray(kept).reshape(-1).tolist()
                )
        return [
            {
                "category": COCO_CLASSES[labels[index]],
                "confidence": round(scores[index], 4),
                "bounding_box": {
                    "x": boxes[index][0],
                    "y": boxes[index][1],
                    "width": boxes[index][2],
                    "height": boxes[index][3],
                },
            }
            for index in indices
        ]

    @staticmethod
    def _decode_yolox_output(
        net: cv2.dnn.Net,
        blob: np.ndarray,
        input_size: int,
    ) -> np.ndarray:
        net.setInput(blob)
        output = np.asarray(net.forward(), dtype=np.float32)
        if output.ndim == 3 and output.shape[0] == 1:
            output = output[0]
        if output.ndim != 2 or output.shape[1] != len(COCO_CLASSES) + 5:
            raise ValueError("The YOLOX model returned an unsupported output shape.")

        grids = []
        strides = []
        for stride in (8, 16, 32):
            grid_size = input_size // stride
            grid_y, grid_x = np.meshgrid(
                np.arange(grid_size),
                np.arange(grid_size),
                indexing="ij",
            )
            grids.append(
                np.stack((grid_x, grid_y), axis=-1).reshape(-1, 2)
            )
            strides.append(np.full((grid_size * grid_size, 1), stride))
        grid = np.concatenate(grids).astype(np.float32)
        stride_values = np.concatenate(strides).astype(np.float32)
        if len(output) != len(grid):
            raise ValueError("The YOLOX model output does not match its input size.")

        decoded = output.copy()
        decoded[:, :2] = (decoded[:, :2] + grid) * stride_values
        decoded[:, 2:4] = (
            np.exp(np.clip(decoded[:, 2:4], -16, 16)) * stride_values
        )
        return decoded

    @staticmethod
    def _decode_output(output: np.ndarray) -> np.ndarray:
        predictions = np.asarray(output, dtype=np.float32)
        if predictions.ndim == 3 and predictions.shape[0] == 1:
            predictions = predictions[0]
        if predictions.ndim != 2:
            raise ValueError("The ONNX model returned an unsupported output shape.")

        feature_count = len(COCO_CLASSES) + 4
        if predictions.shape[0] in {feature_count, feature_count + 1}:
            predictions = predictions.T
        if predictions.shape[1] not in {feature_count, feature_count + 1}:
            raise ValueError(
                "The ONNX model output must contain box coordinates and 80 COCO scores."
            )
        return predictions


class ObjectDetectionService:
    """Keeps model inference off request threads and stores only detection metadata."""

    _EVENT_COOLDOWN_SECONDS = 10.0
    _EVENT_IOU_THRESHOLD = 0.3

    def __init__(
        self,
        app: Flask,
        model_path: str,
        input_size: int = 640,
        model_format: str = "yolov8",
    ) -> None:
        self._app = app
        self._model_path = Path(model_path).expanduser() if model_path else None
        self._input_size = input_size
        self._model_format = model_format
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motionai-dnn")
        self._lock = threading.Lock()
        self._future: Future[list[dict[str, Any]]] | None = None
        self._detector: OnnxYoloDetector | None = None
        self._latest: list[dict[str, Any]] = []
        self._recent_events: list[tuple[str, dict[str, int], float]] = []
        if self._model_path is None:
            self._state = "unavailable"
            self._message = "The object recognition model path is not configured."
        elif self._model_path.is_file():
            self._state = "configured"
            self._message = f"{model_format.upper()} COCO ONNX model configured."
        else:
            self._state = "unavailable"
            self._message = "The configured object detection model file is unavailable."
        if model_format not in {"yolox", "yolov5", "yolov8"}:
            self._state = "unavailable"
            self._message = "The configured object detection model format is unsupported."

    def submit(
        self,
        jpeg: bytes,
        confidence_threshold: float,
        enabled_groups: set[str],
    ) -> None:
        with self._lock:
            if self._state == "unavailable" or self._future is not None:
                return
            self._state = "processing" if self._detector else "loading"
            self._message = "Object recognition is processing a camera frame."
            self._future = self._executor.submit(
                self._run,
                jpeg,
                confidence_threshold,
                enabled_groups,
            )
            future = self._future
        future.add_done_callback(self._complete)

    def _run(
        self,
        jpeg: bytes,
        confidence_threshold: float,
        enabled_groups: set[str],
    ) -> list[dict[str, Any]]:
        if self._detector is None:
            if self._model_path is None:
                raise FileNotFoundError("No object detection model is configured.")
            self._detector = OnnxYoloDetector(
                self._model_path,
                self._input_size,
                self._model_format,
            )
        return self._detector.detect(jpeg, confidence_threshold, enabled_groups)

    def _complete(self, future: Future[list[dict[str, Any]]]) -> None:
        try:
            detections = future.result()
        except (OSError, ValueError, cv2.error) as error:
            self._app.logger.error(
                "Object detection inference failed: %s",
                error,
                exc_info=True,
            )
            with self._lock:
                if self._future is not future:
                    return
                self._future = None
                self._state = "unavailable"
                self._message = "The configured object detection model could not run."
                self._latest = []
            return

        now = datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        )
        detections = [{**item, "timestamp": now} for item in detections]
        monotonic_now = time.monotonic()
        cutoff = monotonic_now - self._EVENT_COOLDOWN_SECONDS
        with self._lock:
            self._recent_events = [
                event for event in self._recent_events if event[2] >= cutoff
            ]
            to_store = [
                item
                for item in detections
                if not any(
                    category == item["category"]
                    and self._intersection_over_union(box, item["bounding_box"])
                    >= self._EVENT_IOU_THRESHOLD
                    for category, box, _ in self._recent_events
                )
            ]

        try:
            with self._app.app_context():
                for detection in to_store:
                    category = detection["category"]
                    box = detection["bounding_box"]
                    save_object_detection_event(
                        {
                            "id": (
                                f"OBJECT-{now.replace(':', '').replace('-', '')}-"
                                f"{secrets.token_hex(3)}"
                            ),
                            "timestamp": detection["timestamp"],
                            "kind": _category_group(category),
                            "event_type": "object_detected",
                            "object_category": category,
                            "confidence": detection["confidence"],
                            "area_pixels": box["width"] * box["height"],
                            "bounding_box": box,
                            "source": "authorized local browser camera",
                            "sample": False,
                        }
                    )
        except sqlite3.Error:
            self._app.logger.exception(
                "Could not save object detection metadata to SQLite"
            )
            with self._lock:
                if self._future is future:
                    self._future = None
                    self._state = "error"
                    self._message = (
                        "Object recognition ran, but its event could not be saved to SQLite."
                    )
                    self._latest = detections
            return

        with self._lock:
            if self._future is not future:
                return
            self._recent_events.extend(
                (item["category"], item["bounding_box"], monotonic_now)
                for item in to_store
            )
            self._future = None
            self._state = "ready"
            self._message = "Object recognition is ready."
            self._latest = detections

    @staticmethod
    def _intersection_over_union(
        first: dict[str, int],
        second: dict[str, int],
    ) -> float:
        left = max(first["x"], second["x"])
        top = max(first["y"], second["y"])
        right = min(first["x"] + first["width"], second["x"] + second["width"])
        bottom = min(first["y"] + first["height"], second["y"] + second["height"])
        intersection = max(0, right - left) * max(0, bottom - top)
        union = (
            first["width"] * first["height"]
            + second["width"] * second["height"]
            - intersection
        )
        return intersection / union if union > 0 else 0.0

    def latest(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._latest]

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "available": self._state in {"processing", "ready"},
                "message": self._message,
                "model": f"{self._model_format.upper()} COCO ONNX",
            }
