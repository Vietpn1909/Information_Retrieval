"""Test bộ đọc FLAN-T5: cách ghép prompt và cắt độ dài. Không tải model.

Độ đo EM / F1 dùng ``hmr.eval.answer`` [M5], đã có test riêng trong ``tests/test_eval_answer.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hmr.answer.reader import Seq2SeqReader, build_prompt, build_reader
from hmr.common.config import load_config


def test_prompt_puts_passages_in_rank_order_then_question_last() -> None:
    prompt = build_prompt("Who?", [{"title": "A", "text": "first"}, {"title": "B", "text": "second"}])
    assert prompt.index("A: first") < prompt.index("B: second") < prompt.index("Who?")
    assert prompt.endswith("Who?")
    assert "yes or no" not in prompt.lower()  # gợi ý yes/no làm mô hình trả lời yes/no cho mọi câu


def test_fit_prompt_drops_lowest_ranked_passages_first() -> None:
    class CharTokenizer:  # 1 ký tự = 1 token
        def __call__(self, text: str) -> SimpleNamespace:
            return SimpleNamespace(input_ids=list(text))

    reader = object.__new__(Seq2SeqReader)
    reader.tokenizer = CharTokenizer()
    passages = [{"title": "A", "text": "x" * 50}, {"title": "B", "text": "y" * 50}]
    reader.max_input_tokens = len(build_prompt("Who?", passages))
    assert reader.fit_prompt("Who?", passages) == build_prompt("Who?", passages)
    reader.max_input_tokens -= 1
    assert reader.fit_prompt("Who?", passages) == build_prompt("Who?", passages[:1])


def test_default_reader_is_configured() -> None:
    cfg = load_config()
    assert cfg["answer"]["reader"] in cfg["answer"]["readers"]
    with pytest.raises(KeyError, match="answer.readers"):
        build_reader(cfg, "khong_co")
