"""Các bước dễ sai âm thầm trong script đánh giá: ghép câu trả lời với câu hỏi, nhãn lỗi cuối cùng."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _load(name: str) -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ANSWERS = _load("evaluate_answers")
ERRORS = _load("error_analysis")


def test_read_answers(tmp_path: Path) -> None:
    path = tmp_path / "a.answer.tsv"
    path.write_text("2\tNew York\n1\tyes \n\n3\t\n", encoding="utf-8")
    assert ANSWERS.read_answers(path, 3) == {1: "yes", 2: "New York", 3: ""}


@pytest.mark.parametrize("text", ["1\ta\n", "1\ta\n2\tb\n3\tc\n", "1\ta\n1\tb\n"])
def test_read_answers_rejects_misaligned_file(tmp_path: Path, text: str) -> None:
    path = tmp_path / "a.answer.tsv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        ANSWERS.read_answers(path, 2)


def test_manual_label_wins_and_typos_are_rejected() -> None:
    row = {"qid": "q", "nhan_tu_dong": "llm_sai", "nhan_tay": ""}
    assert ERRORS.final_label(row) == "llm_sai"
    assert ERRORS.final_label({**row, "nhan_tay": "nhan_goc_mo_ho"}) == "nhan_goc_mo_ho"
    with pytest.raises(ValueError):
        ERRORS.final_label({**row, "nhan_tay": "nhan_goc_mo"})
