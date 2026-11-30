from __future__ import annotations

import errno
import logging
import os


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

try:
    from motionai import create_app
except ModuleNotFoundError as error:
    if error.name in {"flask", "cv2", "numpy"}:
        raise SystemExit(
            f"Missing dependency {error.name!r}. Activate the project virtual "
            "environment and run: python -m pip install -r requirements.txt"
        ) from error
    raise


app = create_app()


def main() -> None:
    host = os.environ.get("MOTIONAI_HOST", "127.0.0.1")
    try:
        port = int(os.environ.get("MOTIONAI_PORT", "5000"))
    except ValueError as error:
        raise SystemExit("MOTIONAI_PORT must be a valid integer.") from error

    try:
        app.run(host=host, port=port, debug=False, use_reloader=False)
    except OSError as error:
        app.logger.exception("Flask could not bind to %s:%s", host, port)
        if error.errno == errno.EADDRINUSE:
            raise SystemExit(
                f"Port {port} is already in use. Stop the other local server or set "
                "MOTIONAI_PORT to another port."
            ) from error
        raise SystemExit(f"Flask could not start on {host}:{port}: {error}") from error


if __name__ == "__main__":
    main()
