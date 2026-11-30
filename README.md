# MotionAI

MotionAI is a lightweight Flask application for motion detection and activity
monitoring. The six responsive pages share a Python API and persistent SQLite
store. Browser camera access is optional and is requested only when the user
starts a camera session. No object-classification AI is connected.

## Run locally

From the project directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open `http://127.0.0.1:5000`. The development entry point binds to loopback by
default. Set `MOTIONAI_HOST` and `MOTIONAI_PORT` to change the bind address.

The database is created automatically at `instance/motionai.sqlite3`. Set
`MOTIONAI_DATABASE` to select a different path. Copy `.env.example` as a
reference for supported environment variables; export them in the shell or
set them in your deployment environment.

## Pages

| Page | Route |
| --- | --- |
| Dashboard | `/` or `/dashboard` |
| Live monitoring | `/live` |
| Object detection settings | `/configuration` |
| Detection history | `/history` |
| Analytics | `/analytics` |
| Cybernetic telemetry | `/telemetry` |

The dashboard, history, analytics, settings, and telemetry read and write
through the local API. Charts and summaries use records stored in SQLite.
Fresh databases are seeded once with three clearly marked sample events to
make the demo immediately explorable. Demo events are not real detections.
Clearing history remains effective across restarts.

The settings page stores category preferences, motion sensitivity, and
detection interval. Category toggles are demonstration preferences only; they
do not classify objects. History supports text/date/category filters, sorting,
event details, individual and confirmed bulk deletion, and CSV export.
Analytics supports date ranges and CSV reports. Telemetry uses host CPU
counters and process resident memory when available; the decorative pulse is
not a sensor measurement.

## Live monitoring and privacy

On `/live`, **Start demo** creates labeled, simulated motion records without
requesting camera permission. **Start camera** requests browser permission
only after the user selects that mode and clicks the button. Camera mode
compares consecutive frames locally; frame data is sent to this Flask process
for motion-region processing in memory. Only event metadata is saved. No
images or video are retained, and stopping or leaving the page stops browser
camera tracks.

The browser camera requires a secure context: `localhost`/loopback for local
development or HTTPS when deployed. The application does not provide facial
recognition, person/vehicle/animal classification, AI confidence, threat
scoring, or external camera integrations.

## API

Successful responses use `{"ok": true, "data": ...}`; errors use
`{"ok": false, "error": {"message": ...}}`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/summary` | Event totals and today's hourly counts |
| `GET`, `POST` | `/api/detections` | List/filter records or add an event |
| `DELETE` | `/api/detections/<id>` | Delete one record |
| `DELETE` | `/api/detections` | Clear all motion records |
| `GET` | `/api/analytics` | Date-filtered activity aggregates |
| `GET`, `POST` | `/api/settings` | Read or persist settings (`PUT` is also supported) |
| `GET` | `/api/system-status` | Application, SQLite, event, CPU, and memory status |
| `GET` | `/healthz` | Deployment health check (`/api/health` also works) |

Camera sessions use `/api/camera/start`, `/api/camera/frame`,
`/api/camera/pause`, and `/api/camera/stop`.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
node --check static/motionai.js
```

Tests use temporary SQLite databases and generated image frames. They do not
access a physical camera.

## Deployment

Install the requirements in a Python environment, configure a persistent
`MOTIONAI_DATABASE` path, then run the production WSGI server:

```bash
.venv/bin/python -m pip install -r requirements.txt
MOTIONAI_DATABASE=/var/lib/motionai/motionai.sqlite3 .venv/bin/gunicorn \
  --bind 0.0.0.0:8000 --workers 1 --access-logfile - app:app
```

The database directory must be writable and mounted on persistent storage.
Use a reverse proxy with HTTPS for public deployments and do not expose the
development server. One Gunicorn worker is recommended because an active
browser camera session is held in worker memory; SQLite remains persistent
across application restarts. Configure a health check against `/healthz`.
For camera mode, serve the site over HTTPS (except loopback development).
