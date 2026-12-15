"""Chọn câu dẫn chứng (supporting facts) từ các đoạn đã truy xuất [M5].

Đơn vị truy xuất là đoạn văn, còn nhãn HotpotQA ở mức câu. Bộ chọn ở đây cố ý đơn giản và
không học: lấy ``top_passages`` đoạn đầu, trong mỗi đoạn chọn câu theo tổng idf của các term
trùng với câu hỏi. Tham số dò trên train (``scripts/evaluate_answers.py tune-evidence``).
Nếu hệ thống tự cung cấp ``sent_ids`` thì dùng luôn, không chọn lại.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from hmr.common.interfaces import Index
from hmr.common.tokenizer import Analyzer
from hmr.eval.answer import Fact

Idf = Callable[[str], float]


def make_idf(index: Index) -> Idf:
    """idf làm trơn lấy từ chỉ mục chung."""
    n = index.n_docs()
    return lambda term: math.log(1 + n / (1 + index.df(term)))


def select_sentences(
    question: str, sentences: Sequence[str], analyzer: Analyzer, idf: Idf, per_passage: int, lead: bool
) -> list[int]:
    """Chỉ số các câu được chọn trong một đoạn, tăng dần.

    ``lead=True``: luôn lấy câu đầu (câu định nghĩa của bài Wikipedia), ``per_passage`` là số câu
    chọn thêm theo điểm. Câu không trùng term nào không được chọn theo điểm.
    """
    q_terms = set(analyzer(question))
    scored = [(sum(idf(t) for t in q_terms & set(analyzer(s))), i) for i, s in enumerate(sentences) if s.strip()]
    chosen = {scored[0][1]} if lead and scored else set()
    ranked = sorted((x for x in scored if x[0] > 0 and x[1] not in chosen), key=lambda x: (-x[0], x[1]))
    return sorted(chosen | {i for _, i in ranked[:per_passage]})


def predict_facts(
    question: str,
    doc_ids: Sequence[int],
    docs: Mapping[int, Mapping[str, Any]],
    analyzer: Analyzer,
    idf: Idf,
    top_passages: int,
    per_passage: int,
    lead: bool,
    sent_ids: Mapping[int, Sequence[int]] | None = None,
) -> list[Fact]:
    """Tập (title, sent_id) dự đoán cho một câu hỏi."""
    facts: list[Fact] = []
    for d in doc_ids[:top_passages]:
        given = (sent_ids or {}).get(d)
        ids = given if given else select_sentences(question, docs[d]["sentences"], analyzer, idf, per_passage, lead)
        facts += [(docs[d]["title"], i) for i in ids]
    return facts
