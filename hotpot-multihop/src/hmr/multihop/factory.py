"""Builder cho ``type: multihop_*`` [M4]."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hmr.common.config import Config
from hmr.data.corpus import Corpus
from hmr.multihop.entities import TitleLinker
from hmr.multihop.retriever import MultiHop
from hmr.retrieval.factory import build_retriever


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
    )
