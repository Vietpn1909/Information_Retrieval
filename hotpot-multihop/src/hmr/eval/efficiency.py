"""Đo hiệu năng [M5]: phân vị độ trễ, kích thước postings, thông tin máy."""

from __future__ import annotations

import os
import platform
import sys
from array import array
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Trung bình, p50, p95 (ms)."""
    if not latencies_ms:
        raise ValueError("Không có số đo độ trễ")
    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50, p95 = np.percentile(arr, [50, 95])
    return {"latency_ms_mean": float(arr.mean()), "latency_ms_p50": float(p50), "latency_ms_p95": float(p95)}


def payload_bytes(obj: Any) -> int:
    """Số byte DỮ LIỆU trong cấu trúc lồng nhau (array, bytes, ndarray), không tính overhead của Python.

    Dùng để so sánh codec: overhead đối tượng Python giống nhau giữa các codec và che mất
    phần tiết kiệm thật của việc nén.
    """
    if isinstance(obj, array):
        return len(obj) * obj.itemsize
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, Mapping):
        return sum(payload_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(payload_bytes(v) for v in obj)
    return 0


def machine_info() -> dict[str, Any]:
    """Cấu hình máy — độ trễ chỉ so sánh được khi đo trên cùng một máy."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    torch = sys.modules.get("torch")  # chỉ báo GPU nếu cấu hình vừa chạy có dùng torch
    if torch is not None and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info
