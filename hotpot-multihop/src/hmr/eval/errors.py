"""Phân loại nguyên nhân lỗi [M5] cho câu hệ thống trả lời sai.

Nhãn tự động đi theo đúng thứ tự pipeline — lỗi sớm nhất là nguyên nhân gốc:
hop 1 trượt -> trích sai thực thể cầu nối -> hop 2 trượt -> đủ đoạn nhưng LLM trả lời sai.
Hai nhãn còn lại không suy ra tự động được, phải gán tay khi đọc từng câu: nhãn gốc sai / mơ hồ,
và câu trả lời thực ra đúng ý nhưng EM/F1 không nhận (vd. "Norwegian" so với "Norwegian language").
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hmr.eval.hops import HopTargets

HOP1_MISS = "hop1_truot"
BRIDGE_WRONG = "sai_thuc_the_cau_noi"
HOP2_MISS = "hop2_truot"
READER_WRONG = "llm_sai"
LABEL_AMBIGUOUS = "nhan_goc_mo_ho"
ACCEPTABLE = "dung_y_khac_cach_viet"

LABELS = {
    HOP1_MISS: "Hop 1 không lấy được đoạn đúng",
    BRIDGE_WRONG: "Hop 1 đúng, trích sai thực thể cầu nối",
    HOP2_MISS: "Hop 2 không lấy được đoạn đúng",
    READER_WRONG: "Đủ đoạn, LLM trả lời sai",
    LABEL_AMBIGUOUS: "Nhãn gốc sai hoặc mơ hồ",
    ACCEPTABLE: "Trả lời đúng ý, khác cách viết",
}


def classify(
    gold_doc_ids: Sequence[int],
    reader_doc_ids: Sequence[int],
    target: HopTargets | None,
    hops: Sequence[Mapping[str, Any]] = (),
    hop2_title: str | None = None,
) -> str:
    """Nguyên nhân của một câu trả lời sai.

    ``reader_doc_ids``: các đoạn LLM thực sự được đọc (top-5). ``target`` là ``None`` với câu
    comparison hoặc câu không xác định được thứ tự hop: khi đó thiếu đoạn vàng nào cũng tính là
    hop 1 trượt, vì cả hai thực thể đều phải lấy được ngay từ câu hỏi.
    Chỉ hệ thống nhiều hop mới có thể "trích sai thực thể": cần ``hops[0]["bridge_entities"]``.
    """
    seen = set(reader_doc_ids)
    if set(gold_doc_ids) <= seen:
        return READER_WRONG
    if target is None or target.hop1 not in seen:
        return HOP1_MISS
    if len(hops) > 1 and hop2_title:
        entities = [e.lower() for e in hops[0].get("bridge_entities", [])]
        title = hop2_title.lower()
        if not any(e in title or title in e for e in entities if e):
            return BRIDGE_WRONG
    return HOP2_MISS
