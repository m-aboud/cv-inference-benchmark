from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any


def _safe_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _nvidia_smi() -> list[dict[str, Any]]:
    query = "name,driver_version,memory.total,temperature.gpu,power.limit"
    cmd = [
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=5)
    except Exception:
        return []

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "memory_total_mb": parts[2],
                    "temperature_c": parts[3],
                    "power_limit_w": parts[4],
                }
            )
    return gpus


def collect_system_info() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": {
            "numpy": _safe_version("numpy"),
            "pandas": _safe_version("pandas"),
            "opencv-python-headless": _safe_version("opencv-python-headless"),
            "torch": _safe_version("torch"),
            "tensorflow": _safe_version("tensorflow"),
            "tensorrt": _safe_version("tensorrt"),
        },
        "gpus": _nvidia_smi(),
    }


def system_info_json() -> str:
    return json.dumps(collect_system_info(), indent=2, sort_keys=True)
