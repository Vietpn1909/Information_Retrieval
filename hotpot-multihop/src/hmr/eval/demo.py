"""Phần lõi của giao diện demo [M5]: câu hỏi + cấu hình -> JSON kết quả (không phụ thuộc HTTP)."""

from __future__ import annotations

import logging
import random
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from hmr.common.config import Config
from hmr.common.interfaces import MultiHopRetriever, RetrievalResult
from hmr.common.io import read_jsonl
from hmr.common.tokenizer import Analyzer
from hmr.eval.ablation import is_available
from hmr.eval.evidence import Idf, make_idf, select_sentences
from hmr.eval.reader import build_prompt, chat_answer
from hmr.retrieval.factory import build_system, load_index

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\w+")
Segment = tuple[str, bool]  # (đoạn chữ, có khớp truy vấn không)


def highlight(text: str, terms: Iterable[str], analyzer: Analyzer) -> list[Segment]:
    """Tách ``text`` thành các đoạn khớp / không khớp; so khớp SAU stem nên "directed" khớp "directing".

    Trả về đoạn chữ thay vì HTML để trang tự chèn bằng ``textContent`` (không chèn mã lạ từ corpus).
    """
    wanted = set(terms)
    segments: list[Segment] = []
    pos = 0
    for m in _WORD_RE.finditer(text):
        if wanted.intersection(analyzer(m.group())):
            if m.start() > pos:
                segments.append((text[pos : m.start()], False))
            segments.append((m.group(), True))
            pos = m.end()
    if pos < len(text):
        segments.append((text[pos:], False))
    return segments


class DemoService:
    """Nạp cấu hình khi cần, giữ tối đa ``demo.max_loaded`` cấu hình trong bộ nhớ."""

    def __init__(self, cfg: Config, builder: Callable[[Config, str, list[str]], MultiHopRetriever] = build_system) -> None:
        self.cfg = cfg
        self._builder = builder
        self._lock = threading.Lock()
        self._systems: OrderedDict[str, MultiHopRetriever] = OrderedDict()
        self.docs: list[dict[str, Any]] = list(read_jsonl(cfg["paths"]["corpus"]))
        self.titles = [d["title"] for d in self.docs]
        self.dev = [q for q in read_jsonl(cfg["paths"]["questions"]) if q["split"] == cfg["ablation"]["split"]]
        self._by_text = {q["question"].strip().lower(): q for q in self.dev}
        index = load_index(cfg, "stem")
        self.analyzer: Analyzer = index.analyze
        self.idf: Idf = make_idf(index)

    # -------------------------------------------------------------- danh mục
    def configs(self) -> list[dict[str, Any]]:
        """Cấu hình chạy được, nhãn lấy từ ``ablation.systems`` nếu có."""
        labels = {s["config"]: s["label"] for s in self.cfg["ablation"]["systems"]}
        names = [n for n in self.cfg["retrievers"] if is_available(self.cfg, n)]
        names.sort(key=lambda n: (n not in labels, list(labels).index(n) if n in labels else 0))
        return [{"name": n, "label": labels.get(n, n), "main": n in labels} for n in names]

    def examples(self) -> list[dict[str, str]]:
        """Các câu chọn sẵn (``demo.featured``), rồi vài câu dev ngẫu nhiên cố định theo seed."""
        dcfg = self.cfg["demo"]
        featured = [q for qid in dcfg["featured"] for q in self.dev if q["qid"] == qid]
        rest = [q for q in self.dev if q["qid"] not in dcfg["featured"]]
        n = min(max(0, int(dcfg["n_examples"]) - len(featured)), len(rest))
        picked = featured + random.Random(dcfg["example_seed"]).sample(rest, n)
        return [{"question": q["question"], "type": q["type"]} for q in picked]

    # -------------------------------------------------------------- tìm kiếm
    def _system(self, name: str) -> MultiHopRetriever:
        if name not in {c["name"] for c in self.configs()}:
            raise KeyError(f"Không có cấu hình '{name}'")
        if name in self._systems:
            self._systems.move_to_end(name)
        else:
            while len(self._systems) >= int(self.cfg["demo"]["max_loaded"]):
                dropped, _ = self._systems.popitem(last=False)
                logger.info("Giải phóng cấu hình '%s'", dropped)
            self._systems[name] = self._builder(self.cfg, name, self.titles)
        return self._systems[name]

    def search(self, question: str, config: str, k: int) -> dict[str, Any]:
        """Kết quả theo định dạng output của hệ thống trong bản kế hoạch (+ dữ liệu để hiển thị)."""
        question = question.strip()
        if not question:
            raise ValueError("Câu hỏi rỗng")
        if not 1 <= k <= 100:
            raise ValueError("k phải trong khoảng 1..100")
        with self._lock:
            result = self._system(config).search(question, k)
        return self._render(question, config, result)

    def _render(self, question: str, config: str, result: RetrievalResult) -> dict[str, Any]:
        known = self._by_text.get(question.lower())
        gold = set(known["gold_doc_ids"]) if known else set()
        ecfg = self.cfg["evidence"]
        terms = {t for h in result.hops for t in self.analyzer(h.query)} | set(self.analyzer(question))
        passages = []
        for p in result.ranked_passages:
            sentences = self.docs[p.doc_id]["sentences"]
            sent_ids = list(p.sent_ids)
            if not sent_ids and p.rank <= int(ecfg["top_passages"]):
                sent_ids = select_sentences(
                    question, sentences, self.analyzer, self.idf, int(ecfg["per_passage"]), bool(ecfg["lead"])
                )
            passages.append({
                "doc_id": p.doc_id, "title": p.title, "rank": p.rank, "score": round(p.score, 4), "sent_ids": sent_ids,
                "gold": p.doc_id in gold, "sentences": [highlight(s, terms, self.analyzer) for s in sentences],
            })
        found = {p["doc_id"] for p in passages}
        return {
            "answer": self._answer(question, [p.doc_id for p in result.ranked_passages]),
            "ranked_passages": passages,
            "trace": {
                "n_hops": len(result.hops),
                "hops": [
                    {"query": h.query, "terms": self.analyzer(h.query), "top_k": [self.titles[d] for d in h.retrieved_ids[:5]],
                     "bridge_entities": h.bridge_entities}
                    for h in result.hops
                ],
                "latency_ms": round(result.latency_ms, 1),
                "config": config,
            },
            "known": known and {
                "answer": known["answer"], "type": known["type"],
                "missing_gold": [self.titles[d] for d in known["gold_doc_ids"] if d not in found],
            },
        }

    def _answer(self, question: str, doc_ids: list[int]) -> str | None:
        rcfg: Mapping[str, Any] = self.cfg["reader"]
        if not rcfg.get("base_url"):
            return None
        docs = {d: self.docs[d] for d in doc_ids[: int(rcfg["top_k"])]}
        try:
            return chat_answer(build_prompt(question, list(docs), docs), rcfg)
        except OSError as exc:  # LLM không phản hồi thì vẫn phải hiện được kết quả truy xuất
            logger.warning("Không gọi được LLM: %s", exc)
            return None
