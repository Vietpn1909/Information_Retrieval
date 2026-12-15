"""Builder cho ``type: multihop_*`` [M4].

Khoá riêng của từng cấu hình (``base``, ``beam``...) ghi đè mục chung ``multihop``. Có ``rerank_model`` thì
chấm lại danh sách cuối bằng cross-encoder trong ``dense.rerankers`` (dùng lại code rerank của M3).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hmr.common.config import Config
from hmr.data.corpus import Corpus
from hmr.multihop.entities import TitleLinker
from hmr.multihop.retriever import MultiHop, Reranker
from hmr.retrieval.factory import build_retriever


def build_reranker(cfg: Config, model: str, depth: int) -> Reranker:
    """Cross-encoder chấm lại ``depth`` đoạn đầu (``hmr.retrieval.rerank`` của M3)."""
    from hmr.retrieval.rerank import load_passage_texts, make_scorer, rerank_ranking

    scorer, texts = make_scorer(cfg, model), load_passage_texts(cfg)
    return lambda question, ranking, k: rerank_ranking(question, ranking, texts, scorer, depth, k)


def build(cfg: Config, rcfg: Mapping[str, Any]) -> MultiHop:
    """Tham số chung lấy từ mục ``multihop``, cấu hình riêng ghi đè."""
    params = {**cfg["multihop"], **rcfg}
    strategy = params["type"].removeprefix("multihop_")
    docs = Corpus.load(cfg["paths"]["corpus"]).docs
    return MultiHop(
        base=build_retriever(cfg, params["base"]),
        docs=docs,
        linker=TitleLinker(d["title"] for d in docs),
        strategy=strategy,
        config_name=f"multihop_{strategy}",
        max_hops=int(params["max_hops"]),
        beam=int(params["beam"]),
        max_entities=int(params["max_entities"]),
        depth=int(params["depth"]),
        rrf_k=float(params["rrf_k"]),
        hop_weight=float(params["hop_weight"]),
        stop_titles=int(params.get("stop_titles", 0)),
        reranker=build_reranker(cfg, params["rerank_model"], int(params["rerank_depth"])) if params.get("rerank_model") else None,
        rerank_depth=int(params.get("rerank_depth", 0)),
    )
