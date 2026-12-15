"""Bộ đọc: (câu hỏi, các đoạn văn đã xếp hạng) -> câu trả lời ngắn.

Dùng mô hình seq2seq đã tinh chỉnh theo chỉ dẫn (FLAN-T5), không huấn luyện thêm.
Prompt theo mẫu FLAN "Read this and answer the question": các đoạn văn trước, câu hỏi ở cuối.
Đặt câu hỏi trước các đoạn, hoặc dặn "trả lời yes hoặc no", làm mô hình trả lời yes/no cho gần
như mọi câu (xem docs/ANSWER.md). Khi vượt ``max_input_tokens``, bỏ dần các đoạn xếp hạng thấp
nhất cho tới khi vừa, nên câu hỏi không bao giờ bị cắt.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from tqdm import tqdm

from hmr.common.config import Config

INSTRUCTION = "Read this and answer the question."


class Reader(Protocol):
    """Sinh câu trả lời cho nhiều câu hỏi cùng lúc."""

    def answer(self, questions: Sequence[str], passages: Sequence[Sequence[Mapping[str, Any]]]) -> list[str]:
        """``passages[i]``: các bản ghi corpus của câu i, đoạn tốt nhất đứng đầu."""
        ...


def build_prompt(question: str, passages: Sequence[Mapping[str, Any]]) -> str:
    """Chỉ dẫn, các đoạn ``title: text`` theo thứ tự xếp hạng, rồi câu hỏi ở cuối."""
    body = "\n".join(f"{p['title']}: {p['text']}" for p in passages)
    return f"{INSTRUCTION}\n\n{body}\n\n{question}"


class Seq2SeqReader:
    """Bộ đọc bằng mô hình encoder-decoder của ``transformers``, giải mã tham lam (tất định)."""

    def __init__(self, name: str, max_input_tokens: int, max_new_tokens: int, batch_size: int, device: str) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        # bf16 trên GPU: nhanh và đỡ bộ nhớ (fp32 + đầu vào dài làm GPU 16 GB tràn sang RAM, chậm hàng chục lần)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=dtype).to(device).eval()
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.device = device

    def answer(self, questions: Sequence[str], passages: Sequence[Sequence[Mapping[str, Any]]]) -> list[str]:
        import torch

        prompts = [self.fit_prompt(q, p) for q, p in zip(questions, passages, strict=True)]
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # gom câu dài gần nhau, đỡ padding
        answers = [""] * len(prompts)
        for start in tqdm(range(0, len(order), self.batch_size), desc="Trả lời", unit="lô", leave=False):
            ids = order[start : start + self.batch_size]
            batch = self.tokenizer(
                [prompts[i] for i in ids],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_input_tokens,
            ).to(self.device)
            with torch.inference_mode():
                out = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, num_beams=1, do_sample=False)
            for i, text in zip(ids, self.tokenizer.batch_decode(out, skip_special_tokens=True)):
                answers[i] = text.strip()
        return answers

    def fit_prompt(self, question: str, passages: Sequence[Mapping[str, Any]]) -> str:
        """Prompt dài nhất còn vừa ``max_input_tokens``: bỏ dần đoạn cuối bảng xếp hạng."""
        kept = list(passages)
        while True:
            prompt = build_prompt(question, kept)
            if len(kept) <= 1 or len(self.tokenizer(prompt).input_ids) <= self.max_input_tokens:
                return prompt
            kept.pop()


def build_reader(cfg: Config, name: str, device: str | None = None) -> Reader:
    """Tạo bộ đọc theo khoá trong ``answer.readers``; ``device`` ghi đè ``answer.device``."""
    acfg = cfg["answer"]
    if name not in acfg["readers"]:
        raise KeyError(f"Không có bộ đọc '{name}' trong answer.readers. Có: {sorted(acfg['readers'])}")
    rcfg = acfg["readers"][name]
    return Seq2SeqReader(
        rcfg["model"],
        int(acfg["max_input_tokens"]),
        int(acfg["max_new_tokens"]),
        int(acfg["batch_size"]),
        device or acfg["device"],
    )
