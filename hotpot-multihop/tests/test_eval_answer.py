"""EM/F1/SP-F1 theo quy tắc script chấm chính thức HotpotQA, và bộ chọn câu dẫn chứng."""

import pytest

from hmr.eval.answer import answer_prf, exact_match, normalize_answer, score_question, supporting_fact_prf
from hmr.eval.evidence import predict_facts, select_sentences
from hmr.eval.reader import UNKNOWN, build_prompt, chat_answer


def test_normalize_matches_official_rules() -> None:
    assert normalize_answer("The  Chief, of Protocol!") == "chief of protocol"
    assert normalize_answer("a.b.c.") == "abc"  # bỏ dấu câu TRƯỚC khi bỏ mạo từ
    assert normalize_answer("Theatre") == "theatre"  # chỉ bỏ mạo từ nguyên từ


def test_exact_match_and_f1() -> None:
    assert exact_match("the Chief of Protocol", "Chief of Protocol") == 1.0
    f1, p, r = answer_prf("United States Chief of Protocol", "Chief of Protocol")
    assert (p, r) == (pytest.approx(3 / 5), 1.0)
    assert f1 == pytest.approx(0.75)
    assert answer_prf("", "Paris") == (0.0, 0.0, 0.0)


def test_f1_counts_repeated_tokens_once_each() -> None:
    f1, p, r = answer_prf("new york new york", "New York")
    assert (p, r) == (0.5, 1.0)
    assert f1 == pytest.approx(2 / 3)


@pytest.mark.parametrize(("pred", "gold"), [("yes", "no"), ("yes it is", "yes"), ("no", "no idea")])
def test_yes_no_gets_no_partial_credit(pred: str, gold: str) -> None:
    assert answer_prf(pred, gold) == (0.0, 0.0, 0.0)


def test_supporting_facts() -> None:
    gold = [("A", 0), ("B", 1)]
    assert supporting_fact_prf(gold, gold) == (1.0, 1.0, 1.0, 1.0)
    em, f1, p, r = supporting_fact_prf([("A", 0), ("A", 1), ("C", 0)], gold)
    assert (em, p, r) == (0.0, pytest.approx(1 / 3), 0.5)
    assert f1 == pytest.approx(0.4)
    assert supporting_fact_prf([], gold) == (0.0, 0.0, 0.0, 0.0)


def test_joint_is_product_of_precision_and_recall() -> None:
    s = score_question("x y", "x", [("A", 0)], [("A", 0), ("B", 1)])  # trả lời p=.5 r=1; dẫn chứng p=1 r=.5
    assert s["Joint-F1"] == pytest.approx(0.5)
    assert s["Joint-EM"] == 0.0
    assert set(score_question("x", "x")) == {"EM", "F1"}


# ------------------------------------------------------------------ dẫn chứng
DOCS = {
    0: {"title": "Film", "text": "Film is a drama. It stars Ann Lee. Rain fell.", "sentences": ["Film is a drama.", " It stars Ann Lee.", " Rain fell."]},
    1: {"title": "Ann Lee", "text": "Ann Lee is an actress.", "sentences": ["Ann Lee is an actress."]},
}


def _words(text: str) -> list[str]:
    return text.lower().replace(".", "").replace("?", "").split()


def test_select_sentences_lead_and_overlap() -> None:
    sents = DOCS[0]["sentences"]
    q = "who stars in rain"
    assert select_sentences(q, sents, _words, lambda t: 1.0, per_passage=0, lead=True) == [0]
    assert select_sentences(q, sents, _words, lambda t: 1.0, per_passage=2, lead=False) == [1, 2]
    # idf cao của "rain" đổi thứ tự ưu tiên
    assert select_sentences(q, sents, _words, lambda t: 5.0 if t == "rain" else 1.0, per_passage=1, lead=False) == [2]
    assert select_sentences("zzz", sents, _words, lambda t: 1.0, per_passage=2, lead=False) == []


def test_predict_facts_respects_system_sentences() -> None:
    args = dict(docs=DOCS, analyzer=_words, idf=lambda t: 1.0, top_passages=2, per_passage=0, lead=True)
    assert predict_facts("q", [0, 1], **args) == [("Film", 0), ("Ann Lee", 0)]
    assert predict_facts("q", [0, 1], sent_ids={0: [2]}, **args) == [("Film", 2), ("Ann Lee", 0)]


# ------------------------------------------------------------------ prompt / LLM
def test_prompt_has_passages_in_rank_order_and_is_fixed() -> None:
    prompt = build_prompt("Who?", [1, 0], DOCS)
    assert prompt.index("[1] Ann Lee:") < prompt.index("[2] Film:") < prompt.index("Question: Who?")
    assert UNKNOWN in prompt


def test_chat_answer_disabled_by_default() -> None:
    assert chat_answer("x", {"base_url": None}) is None
