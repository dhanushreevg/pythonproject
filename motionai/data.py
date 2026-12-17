from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any


def sample_detections(now: datetime | None = None) -> list[dict[str, Any]]:
    current = now or datetime.now(timezone.utc)
    entries = [
        (6, 892, (112, 74, 58, 96)),
        (12, 1240, (203, 116, 84, 71)),
        (18, 736, (61, 42, 49, 63)),
    ]
    result = []
    for index, (hour, area, box) in enumerate(entries, start=1):
        timestamp = current.replace(
            hour=hour,
            minute=(18, 42, 6)[index - 1],
            second=0,
            microsecond=0,
        ).isoformat(timespec="seconds").replace("+00:00", "Z")
        x, y, width, height = box
        result.append(
            {
                "id": f"SAMPLE-{index:03d}",
                "timestamp": timestamp,
                "kind": "motion",
                "area_pixels": area,
                "bounding_box": {
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                },
                "source": "demo fixture",
                "sample": True,
            }
        )
    return result


def summarize_detections(items: list[dict[str, Any]]) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    today = now.date()
    todays_events = [
        item
        for item in items
        if datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00"))
        .astimezone(timezone.utc)
        .date()
        == today
    ]
    hourly_counts = Counter(
        datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00"))
        .astimezone(timezone.utc)
        .strftime("%H:00")
        for item in todays_events
    )
    average_area = (
        round(sum(item["area_pixels"] for item in items) / len(items))
        if items
        else 0
    )
    return {
        "total_motion_events": len(items),
        "events_today": len(todays_events),
        "active_cameras": 0,
        "average_motion_area_pixels": average_area,
        "events_by_hour": [
            {"hour": f"{hour:02d}:00", "count": hourly_counts.get(f"{hour:02d}:00", 0)}
            for hour in range(24)
        ],
    }
