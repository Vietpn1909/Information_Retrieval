"""Thí nghiệm đa bước [M4].

  tune   dò beam / max_entities / hop_weight cho từng chiến lược trên train
  eval   bảng chính trên dev: bộ một bước và ba chiến lược (dùng tham số đã dò nếu có)

Ví dụ: uv run python scripts/multihop_experiments.py tune
       uv run python scripts/multihop_experiments.py eval --base bm25_tuned
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tqdm import tqdm

from hmr.common.config import load_config
from hmr.common.io import read_jsonl, read_qrels
from hmr.common.log import setup_logging
from hmr.data.corpus import Corpus
from hmr.data.hops import GoldPassage, identify_hop2
from hmr.eval.metrics import aggregate, evaluate_per_query
from hmr.multihop.entities import TitleLinker
from hmr.multihop.retriever import STRATEGIES, MultiHop
from hmr.retrieval.factory import build_retriever
from hmr.retrieval.hybrid import batch_search

logger = logging.getLogger("multihop_experiments")


class Cached:
    """Nhớ kết quả bộ truy xuất cơ sở: dò lưới lặp lại rất nhiều truy vấn giống nhau."""

    def __init__(self, base: Any) -> None:
        self.base = base
        self.cache: dict[tuple[str, int], list[tuple[int, float]]] = {}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.search_batch([query], k)[0]

    def search_batch(self, queries: Sequence[str], k: int) -> list[list[tuple[int, float]]]:
        missing = list(dict.fromkeys(q for q in queries if (q, k) not in self.cache))
        if missing:
            for q, r in zip(missing, batch_search(self.base, missing, k)):
                self.cache[q, k] = r
        return [self.cache[q, k] for q in queries]


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Đã ghi %s (%d dòng)", path, len(rows))


def evaluate(system: Any, questions: Sequence[Mapping[str, Any]], qrels: Any, docs: Sequence[Mapping[str, Any]],
             cfg: Mapping[str, Any], label: str) -> dict[str, float]:
    """Độ đo chung, "cả 2 đoạn vàng trong top-k" và tỉ lệ trượt hop 2."""
    depth = int(cfg["multihop"]["depth"])
    run, lat = {}, []
    for q in tqdm(questions, desc=label, unit="q"):
        if isinstance(system, MultiHop):
            res = system.search(q["question"], depth)
            run[q["qid"]] = {str(d): float(v) for d, v in res.as_ranking()}
            lat.append(res.latency_ms)
        else:
            run[q["qid"]] = {str(d): float(v) for d, v in system.search(q["question"], depth)}
    per_query = evaluate_per_query(run, qrels, [q["qid"] for q in questions], cfg["eval"]["measures"])
    table = aggregate(per_query, {q["qid"]: {"type": q["type"]} for q in questions}, ["type"])
    row = {m: round(v, 4) for m, v in table[0][2].items()}
    for label, _, vals in table[1:]:  # tách theo loại câu: hop thừa làm hại câu comparison
        kind = label.split("=")[1]
        row[f"{kind}_R@100"], row[f"{kind}_nDCG@10"] = round(vals["R@100"], 4), round(vals["nDCG@10"], 4)
    ranked = {qid: [int(d) for d in scores] for qid, scores in run.items()}  # dict giữ đúng thứ hạng
    for k in cfg["multihop"]["experiments"]["both_gold_k"]:
        row[f"both_gold@{k}"] = round(statistics.fmean(set(q["gold_doc_ids"]) <= set(ranked[q["qid"]][:k]) for q in questions), 4)
    n = miss = 0
    for q in questions:
        if q["type"] != "bridge":
            continue
        gold = [GoldPassage(d, docs[d]["title"], docs[d]["text"]) for d in q["gold_doc_ids"]]
        hop2, _ = identify_hop2(gold, q["answer"])
        if hop2 is not None:
            n += 1
            miss += hop2 not in ranked[q["qid"]][:depth]
    row[f"hop2_miss@{depth}_pct"] = round(100 * miss / n, 2) if n else None
    if lat:  # latency chỉ có nghĩa khi chạy eval (không dùng cache)
        row["latency_ms_mean"] = round(statistics.fmean(lat), 1)
    return row


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["tune", "eval"])
    parser.add_argument("--base", default=None, help="Bộ truy xuất mỗi hop (mặc định multihop.base)")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ chạy N câu (thử nhanh)")
    args = parser.parse_args()

    cfg = load_config()
    mcfg, ecfg = cfg["multihop"], cfg["multihop"]["experiments"]
    base_name = args.base or mcfg["base"]
    out = Path(cfg["paths"]["runs_dir"]) / "multihop"
    best_path = out / f"tune_best_{base_name}.json"

    split = ecfg["tune_split"] if args.command == "tune" else "dev"
    questions = [q for q in read_jsonl(cfg["paths"]["questions"]) if q["split"] == split]
    if args.command == "tune":
        questions = questions[: int(ecfg["tune_questions"])]
    questions = questions[: args.limit]
    qrels = read_qrels(cfg["paths"]["qrels"])
    docs = Corpus.load(cfg["paths"]["corpus"]).docs
    linker = TitleLinker(d["title"] for d in docs)
    base = build_retriever(cfg, base_name)

    def make(strategy: str, searcher: Any, **over: Any) -> MultiHop:
        p = {**mcfg, **over}
        return MultiHop(searcher, docs, linker, strategy, f"multihop_{strategy}", int(p["max_hops"]), int(p["beam"]),
                        int(p["max_entities"]), int(p["depth"]), float(p["rrf_k"]), float(p["hop_weight"]),
                        stop_titles=int(p.get("stop_titles", 0)))

    rows: list[dict[str, Any]] = []
    if args.command == "tune":
        cached = Cached(base)
        best: dict[str, dict[str, Any]] = {}
        score: dict[str, tuple[float, float]] = {}
        for strategy in STRATEGIES:
            grid = dict(ecfg["grid"])
            if strategy == "expand":
                grid["max_entities"] = [mcfg["max_entities"]]  # expand không dùng thực thể
            for values in itertools.product(*grid.values()):
                params = dict(zip(grid, values))
                row = evaluate(make(strategy, cached, **params), questions, qrels, docs, cfg, strategy)
                row.pop("latency_ms_mean", None)
                rows.append({"strategy": strategy, **params, **row})
                key = (row[ecfg["objective"]], row[ecfg["tiebreak"]])
                if key > score.get(strategy, (-1.0, -1.0)):
                    score[strategy], best[strategy] = key, params
        write_csv(out / f"tune_{base_name}.csv", rows)
        best_path.write_text(json.dumps(best, indent=2), encoding="utf-8")
    else:
        best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else {}
        if not best:
            logger.warning("Chưa dò tham số (%s) — dùng giá trị khởi điểm", best_path.name)
        rows.append({"config": base_name, **evaluate(base, questions, qrels, docs, cfg, base_name)})
        for strategy in STRATEGIES:
            system = make(strategy, base, **best.get(strategy, {}))
            rows.append({"config": f"multihop_{strategy}", **evaluate(system, questions, qrels, docs, cfg, strategy)})
        for row in rows:  # dòng một bước không đo latency ở đây
            row.setdefault("latency_ms_mean", "")
        write_csv(out / f"dev_{base_name}.csv", rows)


if __name__ == "__main__":
    main()
