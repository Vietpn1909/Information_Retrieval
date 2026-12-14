"""Chạy và tổng hợp ablation [M5]: mọi cấu hình đi qua cùng một harness.

Tách hai pha để chấm lại không phải truy xuất lại:
- ``run_system``: truy xuất một cấu hình, ghi run file TREC + trace JSONL (độ trễ, từng hop).
- ``summarize``: đọc run + trace, tính mọi độ đo thành một dòng bảng kết quả.

Cấu hình của thành viên khác chưa merge vào repo được giữ trong bảng với trạng thái
"chưa có" thay vì bị bỏ âm thầm.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

from hmr.common.config import Config
from hmr.common.interfaces import MultiHopRetriever, RetrievalResult
from hmr.common.io import Qrels, read_jsonl, read_trec_run, write_jsonl, write_trec_run
from hmr.eval.efficiency import latency_summary
from hmr.eval.hops import HopTargets, hop_recall_at_k
from hmr.eval.metrics import PerQuery, aggregate, all_gold_at_k, evaluate_per_query, merge_per_query

logger = logging.getLogger(__name__)

Question = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class SystemSpec:
    """Một dòng của ``ablation.systems``."""

    config: str
    label: str
    axes: tuple[int, ...]
    vs: str | None = None
    owner: str | None = None


def load_systems(cfg: Config) -> list[SystemSpec]:
    """Danh sách hệ thống theo thứ tự trong config; ``vs`` phải trỏ tới một hệ thống đã khai báo."""
    specs = [
        SystemSpec(s["config"], s["label"], tuple(s["axes"]), s.get("vs"), s.get("owner"))
        for s in cfg["ablation"]["systems"]
    ]
    names = [s.config for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("ablation.systems có cấu hình trùng tên")
    for s in specs:
        if s.vs is not None and s.vs not in names:
            raise ValueError(f"{s.config}: vs='{s.vs}' không có trong ablation.systems")
    return specs


def is_available(cfg: Config, name: str) -> bool:
    """Cấu hình đã khai báo và (nếu là truy xuất thưa) chỉ mục của nó đã được định nghĩa."""
    rcfg = cfg["retrievers"].get(name)
    return rcfg is not None and ("index" not in rcfg or rcfg["index"] in cfg["indexes"])


@dataclass(slots=True)
class RunPaths:
    """Nơi đặt kết quả của một cấu hình (``runs/``, ``traces/`` đều bị gitignore)."""

    root: Path
    name: str
    run: Path = field(init=False)
    trace: Path = field(init=False)

    def __post_init__(self) -> None:
        self.run = self.root / "runs" / f"{self.name}.txt"
        self.trace = self.root / "traces" / f"{self.name}.jsonl"

    def complete(self, n_questions: int) -> bool:
        """Đã chạy đủ số câu chưa (run dở dang phải chạy lại)."""
        return self.run.exists() and self.trace.exists() and sum(1 for _ in read_jsonl(self.trace)) == n_questions


def trace_record(qid: str, result: RetrievalResult, trace_depth: int) -> dict[str, Any]:
    """Phần của ``RetrievalResult`` cần cho phân tích lỗi và đo độ trễ."""
    return {
        "qid": qid,
        "latency_ms": round(result.latency_ms, 3),
        "hops": [
            {"query": h.query, "top": h.retrieved_ids[:trace_depth], "bridge_entities": h.bridge_entities}
            for h in result.hops
        ],
        "sent_ids": {str(p.doc_id): p.sent_ids for p in result.ranked_passages if p.sent_ids},
    }


def run_system(
    system: MultiHopRetriever,
    name: str,
    questions: Sequence[Question],
    paths: RunPaths,
    depth: int,
    warmup: int = 0,
    trace_depth: int = 10,
) -> None:
    """Truy xuất lần lượt từng câu (không theo lô, để độ trễ đúng nghĩa "một truy vấn")."""
    for q in questions[:warmup]:
        system.search(q["question"], depth)
    rankings: dict[str, list[tuple[int, float]]] = {}
    traces: list[dict[str, Any]] = []
    for q in tqdm(questions, desc=name, unit="q", mininterval=5):
        result = system.search(q["question"], depth)
        rankings[q["qid"]] = result.as_ranking()
        traces.append(trace_record(q["qid"], result, trace_depth))
    write_trec_run(paths.run, rankings, run_name=name)
    write_jsonl(paths.trace, traces)


@dataclass(slots=True)
class EvalContext:
    """Nhãn và tham số dùng chung khi chấm mọi cấu hình."""

    questions: Sequence[Question]
    qrels: Qrels
    targets: Mapping[str, HopTargets]
    measures: Mapping[str, str]
    all_gold_k: Sequence[int]
    hop_k: Sequence[int]

    @property
    def qids(self) -> list[str]:
        """qid của mọi câu được chấm."""
        return [q["qid"] for q in self.questions]


def score_run(ctx: EvalContext, run: Mapping[str, dict[str, float]]) -> tuple[PerQuery, PerQuery]:
    """Điểm từng câu: ``(độ đo trên mọi câu, độ đo hop trên câu bridge)``."""
    run = dict(run)
    per_query = merge_per_query(
        evaluate_per_query(run, ctx.qrels, ctx.qids, ctx.measures),
        all_gold_at_k(run, ctx.qrels, ctx.qids, ctx.all_gold_k),
    )
    return per_query, hop_recall_at_k(run, ctx.targets, ctx.hop_k)


def summarize(ctx: EvalContext, spec: SystemSpec, paths: RunPaths) -> tuple[list[dict[str, Any]], PerQuery]:
    """Các dòng kết quả (``all`` rồi từng ``type``) và điểm từng câu của một cấu hình."""
    per_query, per_hop = score_run(ctx, read_trec_run(paths.run))
    latency = {t["qid"]: float(t["latency_ms"]) for t in read_jsonl(paths.trace)}
    types = {q["qid"]: {"type": q["type"]} for q in ctx.questions}
    rows: list[dict[str, Any]] = []
    for group, n, values in aggregate(per_query, types, ["type"]):
        qids = ctx.qids if group == "all" else [q for q in ctx.qids if f"type={types[q]['type']}" == group]
        row: dict[str, Any] = {"config": spec.config, "label": spec.label, "group": group.removeprefix("type="), "n": n}
        row.update({m: round(v, 4) for m, v in values.items()})
        if per_hop and group != "type=comparison":
            row.update({m: round(v, 4) for m, v in aggregate(per_hop)[0][2].items()})
        row.update({m: round(v, 2) for m, v in latency_summary([latency[q] for q in qids]).items()})
        rows.append(row)
    return rows, per_query


# ------------------------------------------------------------------ bảng
def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Ghi CSV (LF, UTF-8); cột = hợp các khoá theo thứ tự xuất hiện."""
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Đã ghi %s (%d dòng)", path, len(rows))


def read_csv(path: Path) -> list[dict[str, str]]:
    """Đọc lại CSV do ``write_csv`` ghi."""
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def markdown_table(rows: Sequence[Mapping[str, Any]], columns: Mapping[str, str]) -> str:
    """Bảng Markdown; ``columns``: khoá trong dòng -> tiêu đề cột. Ô thiếu ghi ``–``."""
    lines = ["| " + " | ".join(columns.values()) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        lines.append("| " + " | ".join("–" if r.get(c) in (None, "") else str(r[c]) for c in columns) + " |")
    return "\n".join(lines)


def write_json(path: Path, data: Any) -> None:
    """Ghi JSON UTF-8 có thụt dòng."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    logger.info("Đã ghi %s", path)
