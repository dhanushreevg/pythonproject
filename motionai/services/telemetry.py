from __future__ import annotations

import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:
    resource = None

_cpu_lock = threading.Lock()
_previous_cpu_totals: tuple[int, int] | None = None


def _cpu_usage_percent() -> float | None:
    global _previous_cpu_totals
    try:
        line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
        fields = [int(value) for value in line.split()[1:8]]
    except (OSError, IndexError, ValueError):
        return None
    if len(fields) < 4:
        return None
    total = sum(fields)
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
    with _cpu_lock:
        previous = _previous_cpu_totals
        _previous_cpu_totals = (total, idle)
    if previous is None:
        return None
    total_delta = total - previous[0]
    idle_delta = idle - previous[1]
    if total_delta <= 0:
        return None
    return round(max(0.0, min(100.0, 100 * (1 - idle_delta / total_delta))), 1)


def _process_memory_mb() -> float | None:
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8")
    except OSError:
        if resource is None:
            return None
        try:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except (AttributeError, OSError):
            return None
        if sys.platform == "darwin":
            return round(peak / (1024 * 1024), 1)
        return round(peak / 1024, 1)

    match = re.search(r"^VmRSS:\s+(\d+)\s+kB$", status, re.MULTILINE)
    return round(int(match.group(1)) / 1024, 1) if match else None


def system_metrics(started_at: float) -> dict[str, Any]:
    try:
        load_average = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        load_average = None
    memory_mb = _process_memory_mb()
    cpu_usage = _cpu_usage_percent()
    return {
        "cpu": {
            "available": load_average is not None or cpu_usage is not None,
            "usage_percent": cpu_usage,
            "load_average_1m": load_average,
            "cpu_count": os.cpu_count(),
        },
        "memory": {
            "available": memory_mb is not None,
            "process_rss_mb": memory_mb,
        },
        "uptime_seconds": max(0, int(time.monotonic() - started_at)),
    }
