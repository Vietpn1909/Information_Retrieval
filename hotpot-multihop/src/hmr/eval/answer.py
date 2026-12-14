"""Chấm câu trả lời và dẫn chứng [M5]: EM, F1, Supporting-Fact F1, Joint.

Cài lại đúng quy tắc của script chấm chính thức HotpotQA (``hotpot_evaluate_v1.py``):
chuẩn hoá = chữ thường -> bỏ dấu câu -> bỏ mạo từ a/an/the -> gộp khoảng trắng; nếu một trong
hai bên là yes/no/noanswer mà hai bên khác nhau thì F1 = 0.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable

Fact = tuple[str, int]  # (title, sent_id)

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)
_CLOSED = {"yes", "no", "noanswer"}


def normalize_answer(text: str) -> str:
    """Chuẩn hoá câu trả lời theo script chính thức."""
    text = "".join(ch for ch in text.lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES_RE.sub(" ", text).split())


def exact_match(prediction: str, gold: str) -> float:
    """1.0 nếu trùng khớp sau chuẩn hoá."""
    return float(normalize_answer(prediction) == normalize_answer(gold))


def answer_prf(prediction: str, gold: str) -> tuple[float, float, float]:
    """``(F1, precision, recall)`` mức token."""
    p, g = normalize_answer(prediction), normalize_answer(gold)
    if p != g and (p in _CLOSED or g in _CLOSED):
        return 0.0, 0.0, 0.0
    pt, gt = p.split(), g.split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0, 0.0, 0.0
    precision, recall = same / len(pt), same / len(gt)
    return 2 * precision * recall / (precision + recall), precision, recall


def supporting_fact_prf(predicted: Iterable[Fact], gold: Iterable[Fact]) -> tuple[float, float, float, float]:
    """``(EM, F1, precision, recall)`` trên tập cặp (title, sent_id)."""
    p, g = set(predicted), set(gold)
    tp = len(p & g)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(g) if g else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return float(p == g), f1, precision, recall


def score_question(
    prediction: str,
    gold_answer: str,
    predicted_facts: Iterable[Fact] | None = None,
    gold_facts: Iterable[Fact] = (),
) -> dict[str, float]:
    """Mọi độ đo của một câu. Không có dẫn chứng (``None``) thì bỏ các cột SP/Joint."""
    em = exact_match(prediction, gold_answer)
    f1, precision, recall = answer_prf(prediction, gold_answer)
    scores = {"EM": em, "F1": f1}
    if predicted_facts is not None:
        sp_em, sp_f1, sp_p, sp_r = supporting_fact_prf(predicted_facts, gold_facts)
        jp, jr = precision * sp_p, recall * sp_r
        scores |= {
            "SP-EM": sp_em, "SP-F1": sp_f1, "SP-P": sp_p, "SP-R": sp_r,
            "Joint-EM": em * sp_em, "Joint-F1": 2 * jp * jr / (jp + jr) if jp + jr else 0.0,
        }
    return scores
