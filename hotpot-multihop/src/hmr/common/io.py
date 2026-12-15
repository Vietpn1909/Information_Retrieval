"""Đọc/ghi JSONL, TREC run file, vết từng hop và qrels.

TREC run: ``qid  Q0  doc_id  rank  score  run_name`` (rank bắt đầu từ 1).
Qrels:    ``qid  0  doc_id  rel``.
Vết hop:  ``<run>.hops.jsonl`` cạnh run file, mỗi câu hỏi một dòng (xem ``write_hop_traces``).
Khi đọc, doc_id được giữ dạng chuỗi vì pytrec_eval yêu cầu như vậy.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hmr.common.interfaces import HopTrace, RetrievalResult

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Duyệt từng dòng JSON."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Ghi các bản ghi ra JSONL, trả số dòng đã ghi."""
    path = Path(path)
    _ensure_parent(path)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_trec_run(
    path: str | Path,
    rankings: Mapping[str, Sequence[tuple[int, float]]],
    run_name: str,
) -> None:
    """Ghi run file; mỗi ranking phải đã sắp giảm dần theo score."""
    path = Path(path)
    _ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for qid, ranking in rankings.items():
            for rank, (doc_id, score) in enumerate(ranking, start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {run_name}\n")


def read_trec_run(path: str | Path) -> Run:
    """Đọc run file thành ``{qid: {doc_id: score}}``."""
    run: Run = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 6:
                raise ValueError(f"Dòng run sai định dạng: {line!r}")
            qid, _, doc_id, _, score, _ = parts
            run.setdefault(qid, {})[doc_id] = float(score)
    return run


def hops_path(run_path: str | Path) -> Path:
    """File vết hop đi kèm một run file: ``runs/x.txt`` -> ``runs/x.hops.jsonl``."""
    return Path(run_path).with_suffix(".hops.jsonl")


def write_hop_traces(path: str | Path, results: Iterable[RetrievalResult]) -> int:
    """Ghi vết từng hop: ``{qid, config, latency_ms, hops: [{query, retrieved_ids, bridge_entities}]}``.

    TREC run chỉ giữ xếp hạng cuối; file này giữ truy vấn, kết quả và thực thể cầu nối của từng hop.
    """
    return write_jsonl(
        path,
        (
            {
                "qid": r.qid,
                "config": r.config_name,
                "latency_ms": round(r.latency_ms, 3),
                "hops": [asdict(h) for h in r.hops],
            }
            for r in results
        ),
    )


def read_hop_traces(path: str | Path) -> dict[str, list[HopTrace]]:
    """Đọc vết hop thành ``{qid: [HopTrace, ...]}`` theo thứ tự hop."""
    return {rec["qid"]: [HopTrace(**h) for h in rec["hops"]] for rec in read_jsonl(path)}


def write_qrels(path: str | Path, qrels: Mapping[str, Iterable[int]]) -> None:
    """Ghi qrels nhị phân: mỗi doc vàng một dòng ``qid 0 doc_id 1``."""
    path = Path(path)
    _ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for qid, doc_ids in qrels.items():
            for doc_id in doc_ids:
                f.write(f"{qid} 0 {doc_id} 1\n")


def read_qrels(path: str | Path) -> Qrels:
    """Đọc qrels thành ``{qid: {doc_id: rel}}``."""
    qrels: Qrels = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 4:
                raise ValueError(f"Dòng qrels sai định dạng: {line!r}")
            qid, _, doc_id, rel = parts
            qrels.setdefault(qid, {})[doc_id] = int(rel)
    return qrels
