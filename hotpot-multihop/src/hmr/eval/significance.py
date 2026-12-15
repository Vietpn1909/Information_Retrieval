"""So sánh hai cấu hình trên cùng tập câu hỏi [M5]: hiệu trung bình, khoảng tin cậy, p-value."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_CHUNK = 500  # số lần lấy mẫu mỗi lô (giới hạn bộ nhớ)


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Kết quả so sánh cặp ``b - a``."""

    n: int
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float


def paired_compare(a: Sequence[float], b: Sequence[float], samples: int = 10000, seed: int = 42) -> PairedComparison:
    """Bootstrap cặp (KTC 95% của hiệu) + kiểm định hoán vị đổi dấu hai phía (p-value).

    Ghép cặp theo câu hỏi: ``a[i]`` và ``b[i]`` là điểm của cùng một câu.
    """
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or x.size == 0:
        raise ValueError("Hai dãy điểm phải cùng độ dài và không rỗng")
    d = y - x
    observed = float(d.mean())
    rng = np.random.default_rng(seed)
    means: list[np.ndarray] = []
    extreme = 0
    done = 0
    while done < samples:
        m = min(_CHUNK, samples - done)
        means.append(d[rng.integers(0, d.size, size=(m, d.size))].mean(axis=1))
        signs = rng.integers(0, 2, size=(m, d.size), dtype=np.int8) * 2 - 1
        # 1e-12: coi các hiệu bằng nhau về mặt số học là "ít nhất cũng cực đoan như quan sát"
        extreme += int((np.abs((signs * d).mean(axis=1)) >= abs(observed) - 1e-12).sum())
        done += m
    low, high = np.percentile(np.concatenate(means), [2.5, 97.5])
    return PairedComparison(
        n=int(d.size),
        mean_a=float(x.mean()),
        mean_b=float(y.mean()),
        diff=observed,
        ci_low=float(low),
        ci_high=float(high),
        p_value=(extreme + 1) / (samples + 1),
    )
