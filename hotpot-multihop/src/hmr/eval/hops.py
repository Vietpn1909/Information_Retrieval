"""Độ phủ từng hop của câu bridge [M5]: hop 1 / hop 2 có nằm trong top-k không.

Hop 2 suy ra bằng ``hmr.data.hops.identify_hop2`` (cùng quy ước với scripts/analyze_hop2.py);
câu không xác định được hop 2 bị loại khỏi mẫu số.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from hmr.common.io import Run
from hmr.data.hops import GoldPassage, _core_title, identify_hop2  # cùng quy tắc bỏ ngoặc phân biệt nghĩa
from hmr.eval.metrics import PerQuery, ranked_docs


class HopTargets(NamedTuple):
    """doc_id của đoạn hop 1 và hop 2."""

    hop1: int
    hop2: int


def hop_targets(questions: Iterable[Mapping[str, Any]], docs: Mapping[int, Mapping[str, Any]]) -> dict[str, HopTargets]:
    """``{qid: (hop1, hop2)}`` cho các câu bridge xác định được thứ tự hop."""
    targets: dict[str, HopTargets] = {}
    for q in questions:
        if q["type"] != "bridge":
            continue
        gold = [GoldPassage(d, docs[d]["title"], docs[d]["text"]) for d in q["gold_doc_ids"]]
        hop2, _ = identify_hop2(gold, q["answer"])
        if hop2 is not None:
            targets[q["qid"]] = HopTargets(next(g.doc_id for g in gold if g.doc_id != hop2), hop2)
    return targets


def hop_recall_at_k(run: Run, targets: Mapping[str, HopTargets], ks: Sequence[int]) -> PerQuery:
    """``Hop1@k`` / ``Hop2@k`` (0 hoặc 1) cho từng câu trong ``targets``."""
    out: PerQuery = {}
    for qid, t in targets.items():
        ranking = ranked_docs(run.get(qid, {}))
        row: dict[str, float] = {}
        for k in ks:
            top = set(ranking[:k])
            row[f"Hop1@{k}"] = float(str(t.hop1) in top)
            row[f"Hop2@{k}"] = float(str(t.hop2) in top)
        out[qid] = row
    return out


def bridge_headroom(
    run: Run, targets: Mapping[str, HopTargets], docs: Mapping[int, Mapping[str, Any]], k: int
) -> dict[str, float]:
    """Trần của bước hop 2 trên một hệ thống có sẵn, tính theo tỉ lệ câu trong ``targets``.

    - ``hop2_miss``: đoạn hop 2 nằm ngoài top-k;
    - ``recoverable``: trong số đó, đoạn hop 1 ĐÃ ở trong top-k và văn bản của nó nhắc đúng tên đoạn
      hop 2 — bước trích thực thể có sẵn thông tin cần thiết để tìm ra đoạn còn thiếu.
    """
    miss = recoverable = 0
    for qid, t in targets.items():
        top = set(ranked_docs(run.get(qid, {}))[:k])
        if str(t.hop2) in top:
            continue
        miss += 1
        name = _core_title(docs[t.hop2]["title"])
        recoverable += str(t.hop1) in top and bool(name) and name in docs[t.hop1]["text"].lower()
    n = len(targets)
    return {"hop2_miss": miss / n, "recoverable": recoverable / n, "share": recoverable / miss if miss else 0.0}
