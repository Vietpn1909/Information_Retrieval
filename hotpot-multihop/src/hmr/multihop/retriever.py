"""Truy xuất đa bước: hop 1 → sinh truy vấn hop sau → gộp bằng RRF [M4].

Ba chiến lược sinh truy vấn (``strategy``):
- ``expand``: câu hỏi + title + câu đầu của đoạn hop trước.
- ``entity``: câu hỏi + thực thể cầu nối.
- ``entity_only``: chỉ thực thể cầu nối.

Dừng khi: đạt ``max_hops``; không sinh được truy vấn mới; hoặc hop mới không thêm đoạn nào.
"""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter
from typing import Any

from hmr.common.interfaces import HopTrace, RankedPassage, RetrievalResult, Retriever
from hmr.multihop.entities import TitleLinker
from hmr.retrieval.hybrid import batch_search, rrf_fuse

STRATEGIES = ("expand", "entity", "entity_only")


class MultiHop:
    """Cài đặt ``MultiHopRetriever``."""

    def __init__(
        self,
        base: Retriever,
        docs: Sequence[dict[str, Any]],
        linker: TitleLinker,
        strategy: str,
        config_name: str,
        max_hops: int = 2,
        beam: int = 3,
        max_entities: int = 3,
        depth: int = 100,
        rrf_k: float = 20,
        hop_weight: float = 1.0,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"Chiến lược chưa hỗ trợ: {strategy}. Có: {STRATEGIES}")
        self.base, self.docs, self.linker = base, docs, linker
        self.strategy, self.config_name = strategy, config_name
        self.max_hops, self.beam, self.max_entities = max_hops, beam, max_entities
        self.depth, self.rrf_k, self.hop_weight = depth, rrf_k, hop_weight

    def queries(self, question: str, doc_id: int) -> list[tuple[str, list[str]]]:
        """``[(truy vấn, thực thể cầu nối)]`` sinh từ một đoạn của hop trước."""
        doc = self.docs[doc_id]
        if self.strategy == "expand":
            first = doc["sentences"][0] if doc["sentences"] else ""
            return [(f"{question} {doc['title']} {first}", [])]
        entities = self.linker.extract(doc["text"], question, self.max_entities, doc["title"])
        if self.strategy == "entity":
            return [(f"{question} {e}", [e]) for e in entities]
        return [(e, [e]) for e in entities]

    def search(self, question: str, k: int) -> RetrievalResult:
        """Top-k đoạn sau khi gộp mọi hop, kèm vết từng truy vấn."""
        t0 = perf_counter()
        depth = max(self.depth, k)
        first = self.base.search(question, depth)
        hops = [HopTrace(query=question, retrieved_ids=[d for d, _ in first])]
        rankings, weights = [first], [1.0]
        frontier = [d for d, _ in first[: self.beam]]
        expanded: set[int] = set()
        used = {question}
        seen = set(frontier)

        for _ in range(1, self.max_hops):
            todo: list[tuple[str, list[str]]] = []
            for doc_id in frontier:
                expanded.add(doc_id)
                for query, entities in self.queries(question, doc_id):
                    if query not in used:
                        used.add(query)
                        todo.append((query, entities))
            if not todo:
                break
            results = batch_search(self.base, [q for q, _ in todo], depth)
            for (query, entities), ranking in zip(todo, results):
                hops.append(HopTrace(query, [d for d, _ in ranking], entities))
                rankings.append(ranking)
                weights.append(self.hop_weight / len(todo))  # cả hop sau nặng bằng hop_weight
            top = [d for ranking in results for d, _ in ranking[: self.beam]]
            frontier = [d for d in dict.fromkeys(top) if d not in expanded]
            if not set(frontier) - seen:
                break
            seen.update(frontier)
            frontier = frontier[: self.beam]

        fused = rrf_fuse(rankings, self.rrf_k, weights, k) if len(rankings) > 1 else first[:k]
        passages = [
            RankedPassage(doc_id=d, title=self.docs[d]["title"], sent_ids=[], rank=r, score=s)
            for r, (d, s) in enumerate(fused, start=1)
        ]
        return RetrievalResult("", passages, hops, (perf_counter() - t0) * 1000, self.config_name)
