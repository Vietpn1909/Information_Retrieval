"""Phân tích đoạn hop 2 của câu bridge trên dev: đa bước cứu / làm mất câu nào so với một bước [M4].

Ví dụ: uv run python scripts/analyze_multihop.py
Ghi: runs/multihop/hop2_summary.csv và hop2_cases.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

from tqdm import tqdm

from hmr.common.config import load_config
from hmr.common.io import read_jsonl
from hmr.common.log import setup_logging
from hmr.data.corpus import Corpus
from hmr.data.hops import GoldPassage, identify_hop2
from hmr.multihop.entities import normalize
from hmr.retrieval.factory import build_retriever

logger = logging.getLogger("analyze_multihop")


def rank_of(doc_id: int, ids: list[int]) -> int | None:
    return ids.index(doc_id) + 1 if doc_id in ids else None


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=["multihop_entity", "multihop_entity_only"])
    parser.add_argument("--limit", type=int, default=None, help="Chỉ chạy N câu (thử nhanh)")
    args = parser.parse_args()

    cfg = load_config()
    depth = int(cfg["multihop"]["depth"])
    docs = Corpus.load(cfg["paths"]["corpus"]).docs
    base = build_retriever(cfg, cfg["multihop"]["base"])
    systems = {name: build_retriever(cfg, name) for name in args.configs}
    questions = [q for q in read_jsonl(cfg["paths"]["questions"]) if q["split"] == "dev" and q["type"] == "bridge"]

    cases = []
    for q in tqdm(questions[: args.limit], unit="q"):
        gold = [GoldPassage(d, docs[d]["title"], docs[d]["text"]) for d in q["gold_doc_ids"]]
        hop2, _ = identify_hop2(gold, q["answer"])
        if hop2 is None:
            continue
        before = rank_of(hop2, [d for d, _ in base.search(q["question"], depth)])
        target = normalize(docs[hop2]["title"].split(" (")[0])
        for name, system in systems.items():
            res = system.search(q["question"], depth)
            cases.append({
                "config": name, "qid": q["qid"], "question": q["question"], "hop2_title": docs[hop2]["title"],
                "rank_one_step": before, "rank_multihop": rank_of(hop2, [p.doc_id for p in res.ranked_passages]),
                # entity linking có tìm ra đúng title hop 2 không
                "bridge_found": any(normalize(e) == target for h in res.hops for e in h.bridge_entities),
            })

    summary = []
    for name in args.configs:
        rows = [c for c in cases if c["config"] == name]
        for k in (10, depth):
            hit = [(c["rank_one_step"] is not None and c["rank_one_step"] <= k,
                    c["rank_multihop"] is not None and c["rank_multihop"] <= k) for c in rows]
            summary.append({
                "config": name, "k": k, "questions": len(rows),
                "kept": sum(a and b for a, b in hit), "rescued": sum(b and not a for a, b in hit),
                "lost": sum(a and not b for a, b in hit), "still_missed": sum(not a and not b for a, b in hit),
                "bridge_found_pct": round(100 * sum(c["bridge_found"] for c in rows) / len(rows), 2),
            })

    out = Path(cfg["paths"]["runs_dir"]) / "multihop"
    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("hop2_summary.csv", summary), ("hop2_cases.csv", cases)):
        with (out / filename).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Đã ghi %s (%d dòng)", out / filename, len(rows))


if __name__ == "__main__":
    main()
