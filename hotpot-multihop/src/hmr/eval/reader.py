"""Tầng sinh câu trả lời [M5]: MỘT lời gọi LLM, prompt cố định, top-5 đoạn.

Cố ý giữ đơn giản — trọng tâm của project là truy xuất. Hai cách dùng:
- ngoại tuyến: ``scripts/evaluate_answers.py export`` ghi prompt ra file, LLM bất kỳ trả lời,
  rồi ``score`` chấm;
- trực tuyến (demo): ``chat_answer`` gọi một endpoint kiểu OpenAI nếu ``reader.base_url`` được đặt.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

UNKNOWN = "unknown"

INSTRUCTIONS = (
    "Answer the question using ONLY the passages given with it. "
    "Reply with the shortest exact answer span (a name, date, number, place...), with no explanation. "
    "For yes/no questions reply exactly yes or no. "
    f"If the passages do not contain the answer, reply exactly: {UNKNOWN}"
)


def format_passages(doc_ids: Sequence[int], docs: Mapping[int, Mapping[str, Any]]) -> str:
    """Các đoạn đánh số theo thứ hạng."""
    return "\n".join(f"[{i}] {docs[d]['title']}: {docs[d]['text']}" for i, d in enumerate(doc_ids, start=1))


def build_prompt(question: str, doc_ids: Sequence[int], docs: Mapping[int, Mapping[str, Any]]) -> str:
    """Prompt cố định cho một câu hỏi."""
    return f"{INSTRUCTIONS}\n\nPassages:\n{format_passages(doc_ids, docs)}\n\nQuestion: {question}\nAnswer:"


def chat_answer(prompt: str, rcfg: Mapping[str, Any]) -> str | None:
    """Gọi ``{base_url}/chat/completions``; trả ``None`` nếu chưa cấu hình LLM.

    Khoá API (nếu cần) đọc từ biến môi trường có tên ``api_key_env`` — không bao giờ ghi vào config.
    """
    if not rcfg.get("base_url"):
        return None
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(rcfg.get("api_key_env") or "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "model": rcfg["model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": int(rcfg["max_tokens"]),
    }
    request = urllib.request.Request(
        rcfg["base_url"].rstrip("/") + "/chat/completions", json.dumps(body).encode("utf-8"), headers
    )
    with urllib.request.urlopen(request, timeout=float(rcfg["timeout_s"])) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()
