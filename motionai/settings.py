from __future__ import annotations

from typing import Any

from motionai.storage import DEFAULT_SETTINGS


_CLASS_NAMES = {
    "Person Detection",
    "Vehicle Detection",
    "Animal Detection",
    "Other Object Detection",
}
_INTERVALS = {"250", "500", "1000", "2000", "5000"}


def normalize_settings(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Settings must be a JSON object.")

    sensitivity = payload.get("sensitivity", DEFAULT_SETTINGS["sensitivity"])
    if isinstance(sensitivity, bool):
        raise ValueError("sensitivity must be an integer from 10 to 100.")
    try:
        sensitivity_number = int(sensitivity)
    except (TypeError, ValueError) as error:
        raise ValueError("sensitivity must be an integer from 10 to 100.") from error
    if str(sensitivity) != str(sensitivity_number) or not 10 <= sensitivity_number <= 100:
        raise ValueError("sensitivity must be an integer from 10 to 100.")

    interval = str(payload.get("detection_interval", DEFAULT_SETTINGS["detection_interval"]))
    if interval not in _INTERVALS:
        raise ValueError("detection_interval must be 250, 500, 1000, 2000, or 5000 milliseconds.")

    classes = payload.get("classes", DEFAULT_SETTINGS["classes"])
    if not isinstance(classes, list) or len(classes) != len(_CLASS_NAMES):
        raise ValueError("classes must include each supported detection toggle exactly once.")
    normalized_classes = []
    seen: set[str] = set()
    for item in classes:
        if not isinstance(item, dict):
            raise ValueError("Each detection toggle must be an object.")
        name = item.get("name")
        enabled = item.get("enabled")
        if (
            not isinstance(name, str)
            or name not in _CLASS_NAMES
            or name in seen
            or not isinstance(enabled, bool)
        ):
            raise ValueError("Each detection toggle needs a unique supported name and boolean enabled value.")
        seen.add(name)
        normalized_classes.append({"name": name, "enabled": enabled})
    if seen != _CLASS_NAMES:
        raise ValueError("classes must include all supported detection toggles.")

    return {
        "sensitivity": str(sensitivity_number),
        "detection_interval": interval,
        "classes": normalized_classes,
    }
