from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request
from werkzeug.exceptions import HTTPException

from motionai.routes import web
from motionai.services.motion import CameraSession
from motionai.storage import init_database


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
        static_url_path="/static",
    )
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=900_000,
        JSON_SORT_KEYS=False,
        MOTIONAI_DATABASE=os.environ.get(
            "MOTIONAI_DATABASE",
            str(PROJECT_ROOT / "instance" / "motionai.sqlite3"),
        ),
    )
    if test_config:
        app.config.update(test_config)

    app.logger.setLevel(logging.INFO)
    app.extensions["motionai.started_at"] = time.monotonic()
    app.extensions["motionai.camera_session"] = CameraSession()
    init_database(app)
    app.register_blueprint(web)

    @app.errorhandler(413)
    def request_too_large(_error: Exception) -> tuple[Any, int]:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": {"message": "Frame exceeds the 900 KB local processing limit."},
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def not_found(error: HTTPException) -> tuple[Any, int] | Response:
        if request.path.startswith("/api/"):
            return (
                jsonify({"ok": False, "error": {"message": "API endpoint not found."}}),
                404,
            )
        return error.get_response()

    @app.errorhandler(405)
    def method_not_allowed(error: HTTPException) -> tuple[Any, int] | Response:
        if request.path.startswith("/api/"):
            return (
                jsonify({"ok": False, "error": {"message": "HTTP method not allowed."}}),
                405,
            )
        return error.get_response()

    return app
