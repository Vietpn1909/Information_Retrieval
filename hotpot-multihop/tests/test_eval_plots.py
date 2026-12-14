"""Đường bao hiệu quả–độ trễ (bỏ qua nếu chưa cài extra ``plot``)."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")


def _script():  # noqa: ANN202 — module nạp động
    path = Path(__file__).resolve().parents[1] / "scripts" / "plot_results.py"
    spec = importlib.util.spec_from_file_location("plot_results", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pareto_keeps_only_undominated_points() -> None:
    points = [("nhanh", 1.0, 0.5), ("bi_lan_at", 2.0, 0.4), ("tot", 3.0, 0.9), ("bang_diem", 4.0, 0.9), ("cham", 9.0, 0.95)]
    assert [p[0] for p in _script().pareto(points)] == ["nhanh", "tot", "cham"]


def test_family_decides_colour() -> None:
    cfg = {"retrievers": {"a": {"type": "tfidf"}, "b": {"type": "hybrid"}, "c": {"type": "multihop_iter"}}}
    assert [_script().family(cfg, c) for c in "abc"] == ["sparse", "dense", "multihop"]
