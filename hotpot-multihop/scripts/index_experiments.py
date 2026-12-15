"""Thí nghiệm chỉ mục ngược & nén postings [M1 – Nguyên]. Bảng kết quả ghi vào ``paths.index_runs``.

Lệnh con:
  normalize  stemming × stopword: số term, số posting, dung lượng chỉ mục, chất lượng BM25 trên dev
  size       dung lượng postings: không nén / VByte / delta + VByte, theo thành phần và theo df;
             kèm kiểm tra MỌI term giải mã ra giống hệt chỉ mục gốc
  cost       file trên đĩa, RAM, thời gian mã hoá / lưu / nạp / giải mã
  query      chạy câu hỏi dev trên hai chỉ mục: chất lượng, latency, run file có trùng từng byte
  skip       skip pointer theo khối trên postings nén: số khối phải giải mã, thời gian, RAM
  all        chạy lần lượt tất cả

Yêu cầu: đã chạy build_corpus.py và build_index.py --index stem stem_vbyte.
Ví dụ: uv run python scripts/index_experiments.py query   (--limit 200 để chạy thử nhanh)
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import logging
import random
import statistics
import tempfile
import time
import tracemalloc
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from hmr.common.config import Config, index_path, load_config, retriever_config
from hmr.common.interfaces import Retriever
from hmr.common.io import Qrels, read_jsonl, read_qrels, write_trec_run
from hmr.common.log import setup_logging
from hmr.eval.metrics import aggregate, evaluate_per_query
from hmr.index.compression import BlockSkipPostings, Decoded, IdentityCodec, IntSeq, PostingsCodec, delta_encode, vbyte_encode
from hmr.index.inverted import InvertedIndex
from hmr.index.skip import IntersectStats, build_skip_table, intersect, sample_term_pairs
from hmr.retrieval.bm25_grid import evaluate_grid, grid_search
from hmr.retrieval.champion import ChampionLists, ChampionRetriever
from hmr.retrieval.factory import build_retriever, build_weighting, load_index

logger = logging.getLogger("index_experiments")

Ranking = list[tuple[int, float]]
MB = 1e6


# ------------------------------------------------------------------ tiện ích chung
class Context:
    """Dữ liệu dùng chung giữa các lệnh con (nạp lười)."""

    def __init__(self, cfg: Config, limit: int | None) -> None:
        self.cfg = cfg
        self.limit = limit
        self.ccfg: dict[str, Any] = cfg["compression"]
        self.base: str = self.ccfg["base"]
        self.compressed: str = self.ccfg["compressed"]
        self.out_dir = Path(cfg["paths"]["index_runs"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._indexes: dict[str, InvertedIndex] = {}

    def index(self, name: str) -> InvertedIndex:
        """Nạp chỉ mục theo tên, có cache."""
        if name not in self._indexes:
            self._indexes[name] = load_index(self.cfg, name)
        return self._indexes[name]

    def dev_questions(self) -> list[dict[str, Any]]:
        """Câu hỏi dev (đã cắt theo ``--limit``)."""
        qs = [q for q in read_jsonl(self.cfg["paths"]["questions"]) if q["split"] == "dev"]
        return qs[: self.limit] if self.limit else qs


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Ghi CSV; cột = hợp các khoá theo thứ tự xuất hiện."""
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Đã ghi %s (%d dòng)", path, len(rows))


def timed(fn: Callable[[], Any], repeats: int = 1) -> tuple[Any, float]:
    """(kết quả lần cuối, trung vị số giây của ``repeats`` lần chạy)."""
    out, times = None, []
    for _ in range(repeats):
        out = None  # giải phóng kết quả lần trước ngoài vùng đo
        gc.collect()
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times)


def ram_mb(make: Callable[[], Any]) -> float:
    """RAM (MB) do đối tượng ``make()`` giữ lại, đo bằng tracemalloc."""
    gc.collect()
    tracemalloc.start()
    obj = make()
    gc.collect()
    held, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del obj
    return held / MB


def p95(values: Sequence[float]) -> float:
    """Phân vị 95."""
    return statistics.quantiles(values, n=20)[-1] if len(values) > 1 else values[0]


# ------------------------------------------------------------------ normalize
class CachedPostings:
    """Bọc chỉ mục, giữ lại postings đã giải mã: khi không bỏ stopword, gần như câu nào cũng gọi lại 'the', 'of'..."""

    def __init__(self, index: InvertedIndex) -> None:
        self._index = index
        self._cache: dict[str, np.ndarray] = {}

    def postings(self, term: str) -> np.ndarray:
        """Mảng [(doc_id, tf)] của term."""
        if term not in self._cache:
            self._cache[term] = np.array(self._index.postings(term), dtype=np.int64)
        return self._cache[term]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._index, name)


def bm25_quality(ctx: Context, index: InvertedIndex) -> dict[str, Any]:
    """Số posting phải chấm mỗi câu và điểm BM25 trên dev; chấm bằng lưới numpy [M2], top-k trùng ``BM25Retriever``."""
    rcfg = retriever_config(ctx.cfg, ctx.ccfg["normalize_retriever"])
    queries = [(q["qid"], q["question"]) for q in ctx.dev_questions()]
    cost = [sum(index.df(t) for t in set(index.analyze(text))) for _, text in queries]
    grid = grid_search(CachedPostings(index), index.analyze, queries, [rcfg["k1"]], [rcfg["b"]], int(ctx.ccfg["depth"]))
    scores = evaluate_grid(grid, read_qrels(ctx.cfg["paths"]["qrels"]), ctx.cfg["eval"]["measures"], show_progress=False)[0]
    return {"n": scores["n"], "postings_per_query": round(statistics.fmean(cost)), **{m: round(scores[m], 4) for m in ctx.cfg["eval"]["measures"]}}


def cmd_normalize(ctx: Context) -> None:
    """Ảnh hưởng của stemming và bỏ stopword tới kích thước chỉ mục và chất lượng BM25, ghi normalization.csv."""
    docs = list(read_jsonl(ctx.cfg["paths"]["corpus"]))
    icfg = ctx.cfg["indexes"][ctx.compressed]
    rows: list[dict[str, Any]] = []
    for stem, remove_stopwords in ((False, False), (False, True), (True, False), (True, True)):
        index = InvertedIndex.from_corpus(
            docs, stem=stem, remove_stopwords=remove_stopwords, include_title=icfg["include_title"], codec=icfg["codec"], total=len(docs)
        )
        dfs = [index.df(t) for t in index.vocabulary()]
        n_tokens = sum(index.doc_len(d) for d in range(index.n_docs()))
        raw, packed = 4 * (2 * sum(dfs) + n_tokens), sum(index.postings_bytes())
        rows.append({
            "stem": stem, "remove_stopwords": remove_stopwords, "terms": len(dfs), "tokens": n_tokens, "postings": sum(dfs),
            "avg_doc_len": round(index.avg_doc_len(), 1), "max_df": max(dfs),
            "raw_mb": round(raw / MB, 2), "delta_vbyte_mb": round(packed / MB, 2), "ratio": round(raw / packed, 2),
            **bm25_quality(ctx, index),
        })
        logger.info("%s", rows[-1])
    write_csv(ctx.out_dir / "normalization.csv", rows)


# ------------------------------------------------------------------ size
def cmd_size(ctx: Context) -> None:
    """Dung lượng postings theo thành phần (size.csv) và theo df (size_by_df.csv); kiểm tra giải mã đúng."""
    base, packed = ctx.index(ctx.base), ctx.index(ctx.compressed)
    terms = list(base.vocabulary())
    if terms != list(packed.vocabulary()):
        raise ValueError(f"Từ vựng của '{ctx.base}' và '{ctx.compressed}' khác nhau — dựng lại cả hai chỉ mục")
    edges = [int(x) for x in ctx.ccfg["df_bins"]]
    bins = [{"terms": 0, "postings": 0, "vbyte": 0, "delta_vbyte": 0} for _ in range(len(edges) + 1)]
    delta_positions = mismatches = 0
    for term in tqdm(terms, desc="Từng term", unit="term"):
        postings = base.positional_postings(term)
        mismatches += postings != packed.positional_postings(term) or base.postings(term) != packed.postings(term)
        doc_ids = [d for d, _ in postings]
        row = bins[bisect_left(edges, len(doc_ids))]
        row["terms"] += 1
        row["postings"] += len(doc_ids)
        row["vbyte"] += len(vbyte_encode(doc_ids))
        row["delta_vbyte"] += len(vbyte_encode(delta_encode(doc_ids)))
        delta_positions += sum(len(vbyte_encode(delta_encode(p))) for _, p in postings)
    logger.info("Giải mã %d term: %d term sai khác so với '%s'", len(terms), mismatches, ctx.base)

    raw, comp = base.postings_bytes(), packed.postings_bytes()
    vbyte_docs = sum(b["vbyte"] for b in bins)
    if comp[0] != sum(b["delta_vbyte"] for b in bins):
        raise AssertionError("Dung lượng doc_id tính lại khác dung lượng đang lưu trong chỉ mục nén")
    parts = [  # (thành phần, byte không nén, byte nếu chỉ VByte, byte đang dùng)
        ("doc_id", raw[0], vbyte_docs, comp[0]),
        ("tf", raw[1], comp[1], comp[1]),
        ("positions", raw[2], comp[2], comp[2]),
        ("total", sum(raw), vbyte_docs + comp[1] + comp[2], sum(comp)),
        ("positions (thử delta trong từng đoạn)", raw[2], comp[2], delta_positions),
    ]
    write_csv(ctx.out_dir / "size.csv", [
        {
            "component": name, "values": r // 4, "raw_mb": round(r / MB, 2), "vbyte_mb": round(v / MB, 2),
            "delta_vbyte_mb": round(c / MB, 2), "bytes_per_value": round(c / (r // 4), 3), "ratio": round(r / c, 2),
            "terms_checked": len(terms), "terms_mismatched": mismatches,
        }
        for name, r, v, c in parts
    ])
    total = sum(b["postings"] for b in bins)
    write_csv(ctx.out_dir / "size_by_df.csv", [
        {
            "df_min": lo + 1, "df_max": hi, "terms": b["terms"], "postings": b["postings"],
            "postings_pct": round(100 * b["postings"] / total, 1), "raw_bytes_per_doc_id": 4,
            "vbyte_bytes_per_doc_id": round(b["vbyte"] / b["postings"], 2),
            "delta_vbyte_bytes_per_doc_id": round(b["delta_vbyte"] / b["postings"], 2),
        }
        for lo, hi, b in zip([0, *edges], [*edges, max(base.df(t) for t in terms)], bins)
        if b["postings"]
    ])


# ------------------------------------------------------------------ cost
class RawBytesCodec(IdentityCodec):
    """Đối chứng: vẫn 4 byte/số, KHÔNG nén, nhưng giữ trong ``bytes`` như codec nén thay vì ``array``.

    ``bytes`` có vỏ object nhẹ hơn và pickle nạp nhanh hơn ``array``; nhờ đối chứng này mới tách được
    phần lợi do nén khỏi phần lợi chỉ do đổi kiểu dữ liệu.
    """

    name = "raw_bytes"

    def encode(self, doc_ids: IntSeq, tfs: IntSeq, positions: IntSeq) -> Any:
        return tuple(a.tobytes() for a in super().encode(doc_ids, tfs, positions))

    def decode(self, blob: Any, with_positions: bool = False) -> Decoded:
        return super().decode(tuple(memoryview(b).cast("I") for b in blob), with_positions)


def measure_index(ctx: Context, name: str, tokens: Sequence[list[str]], tmp: Path, control: PostingsCodec | None = None) -> dict[str, Any]:
    """Dựng chỉ mục ``name`` từ token có sẵn rồi đo từng khâu: thêm tài liệu, mã hoá, lưu, nạp, đọc lại.

    ``control``: codec đối chứng thay cho codec trong config (chỉ dùng ở đây nên không đăng ký vào ``get_codec``).
    """
    repeats = int(ctx.ccfg["repeats"])
    built = InvertedIndex(**ctx.cfg["indexes"][name])
    codec = ctx.cfg["indexes"][name]["codec"]
    if control is not None:
        built._codec, codec = control, control.name

    def add_all() -> None:
        for doc_id, toks in enumerate(tokens):
            built.add_document(doc_id, toks)

    _, add_s = timed(add_all)
    _, encode_s = timed(built.finalize)
    path = tmp / f"{name}.pkl"
    _, save_s = timed(lambda: built.save(path), repeats)
    if control is None and path.read_bytes() != index_path(ctx.cfg, name).read_bytes():
        logger.warning("Chỉ mục '%s' vừa dựng khác file trong data/index — chạy lại build_index.py", name)
    loaded, load_s = timed(lambda: InvertedIndex.load(path), repeats)
    terms = list(loaded.vocabulary())

    def read_all() -> None:
        for t in terms:
            loaded.postings(t)

    _, read_s = timed(read_all, repeats)
    return {
        "index": name if control is None else f"{name} (đối chứng)", "codec": codec, "file_mb": round(path.stat().st_size / MB, 1),
        "ram_mb": round(ram_mb(lambda: InvertedIndex.load(path)), 1), "add_s": round(add_s, 1), "encode_s": round(encode_s, 2),
        "save_s": round(save_s, 2), "load_s": round(load_s, 2), "read_all_postings_s": round(read_s, 2),
        "mpostings_per_s": round(sum(loaded.df(t) for t in terms) / read_s / 1e6, 1),
    }


def cmd_cost(ctx: Context) -> None:
    """File, RAM, thời gian mã hoá / lưu / nạp / giải mã của hai chỉ mục và bản đối chứng, ghi cost.csv."""
    icfg = ctx.cfg["indexes"][ctx.base]
    analyze = InvertedIndex(**icfg).analyze
    texts = [f"{d['title']} {d['text']}" if icfg["include_title"] else d["text"] for d in read_jsonl(ctx.cfg["paths"]["corpus"])]
    tokens, tokenize_s = timed(lambda: [analyze(t) for t in tqdm(texts, desc="Tokenize", unit="doc")])
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, control in ((ctx.base, None), (ctx.base, RawBytesCodec()), (ctx.compressed, None)):
            rows.append({**measure_index(ctx, name, tokens, Path(tmp), control), "tokenize_s": round(tokenize_s, 1)})
            logger.info("%s", rows[-1])
    write_csv(ctx.out_dir / "cost.csv", rows)


# ------------------------------------------------------------------ query
def run_pair(
    a: Retriever, b: Retriever, questions: Sequence[Mapping[str, Any]], k: int, desc: str
) -> tuple[list[dict[str, Ranking]], list[list[float]]]:
    """Chạy cùng câu hỏi trên hai bộ truy xuất, xen kẽ thứ tự để nhiễu của máy chia đều cho hai bên."""
    rankings: list[dict[str, Ranking]] = [{}, {}]
    latency: list[list[float]] = [[], []]
    for i, q in enumerate(tqdm(questions, desc=desc, unit="q")):
        for side in (0, 1) if i % 2 == 0 else (1, 0):
            t0 = time.perf_counter()
            rankings[side][q["qid"]] = (a, b)[side].search(q["question"], k)
            latency[side].append((time.perf_counter() - t0) * 1000)
    return rankings, latency


def cmd_query(ctx: Context) -> None:
    """Mỗi cấu hình chạy trên chỉ mục gốc và chỉ mục nén; so từng byte run file, ghi query.csv."""
    cfg, depth = ctx.cfg, int(ctx.ccfg["depth"])
    expected = {**retriever_config(cfg, "bm25_tuned"), "index": ctx.compressed}
    if retriever_config(cfg, "bm25_tuned_vbyte") != expected:
        raise ValueError("bm25_tuned_vbyte (parts/index.yaml) lệch tham số với bm25_tuned (parts/sparse.yaml)")
    questions = ctx.dev_questions()
    qids = [q["qid"] for q in questions]
    qrels: Qrels = read_qrels(cfg["paths"]["qrels"])
    rows: list[dict[str, Any]] = []
    for name in ctx.ccfg["retrievers"]:
        rcfg = retriever_config(cfg, name)
        names = (ctx.base, ctx.compressed)
        pair = [
            build_retriever({**cfg, "retrievers": {name: {**rcfg, "index": index_name}}}, name)  # chỉ đổi khoá index
            for index_name in names
        ]
        rankings, latency = run_pair(*pair, questions, depth, name)
        mismatches = sum(rankings[0][q] != rankings[1][q] for q in qids)
        with tempfile.TemporaryDirectory() as tmp:
            digests = []
            for side, index_name in enumerate(names):
                path = Path(tmp) / f"{index_name}.txt"
                write_trec_run(path, rankings[side], run_name=name)
                digests.append(hashlib.md5(path.read_bytes()).hexdigest())
        for side, index_name in enumerate(names):
            run = {qid: {str(d): s for d, s in r} for qid, r in rankings[side].items()}
            _, n, means = aggregate(evaluate_per_query(run, qrels, qids, cfg["eval"]["measures"]))[0]
            rows.append({
                "config": name, "index": index_name, "n": n, **{m: round(v, 4) for m, v in means.items()},
                "latency_ms_mean": round(statistics.fmean(latency[side]), 2), "latency_ms_p50": round(statistics.median(latency[side]), 2),
                "latency_ms_p95": round(p95(latency[side]), 2), "queries_different": mismatches if side else 0,
                "run_md5": digests[side], "same_bytes": digests[side] == digests[0],
            })
            logger.info("%s", rows[-1])
        del pair
    write_csv(ctx.out_dir / "query.csv", rows)


# ------------------------------------------------------------------ skip
def and_queries(
    index: InvertedIndex, pairs: Sequence[Sequence[str]], longs: Mapping[str, BlockSkipPostings], stats: IntersectStats | None = None
) -> list[list[int]]:
    """Giao từng cặp (term ngắn, term dài): giải mã hết term ngắn, tra từng doc_id của nó trong term dài."""
    out = []
    for a, b in pairs:
        short = [d for d, _ in index.postings(a)]
        out.append([d for d, tf in zip(short, longs[b].lookup(short, stats)) if tf])
    return out


def measure_and(index: InvertedIndex, pairs: Sequence[Sequence[str]], truth: Sequence[list[int]], block: int, repeats: int) -> dict[str, Any]:
    """Chi phí giao các cặp term với khối ``block`` posting; thời gian đo gồm cả giải mã."""
    table = index.block_skip_table(block)
    longs = {b: table[b] for _, b in pairs}
    stats = IntersectStats()
    result = and_queries(index, pairs, longs, stats)
    _, seconds = timed(partial(and_queries, index, pairs, longs), repeats)
    n_blocks = sum(longs[b].n_blocks for _, b in pairs)
    return {
        "pairs": len(pairs), "blocks": n_blocks, "blocks_decoded_pct": round(100 * (1 - stats.skips / n_blocks), 1),
        "comparisons": stats.comparisons, "time_ms": round(seconds * 1000, 1),
        "skip_mb": round(sum(sp.skip_bytes for sp in table.values()) / MB, 2), "mismatches": sum(x != y for x, y in zip(result, truth)),
    }


def cmd_skip(ctx: Context) -> None:
    """Skip pointer theo khối trên postings nén: AND hai term (skip_and.csv, skip_by_ratio.csv), champion list (skip_champion.csv)."""
    scfg, m2 = ctx.ccfg["skip"], ctx.cfg["sparse"]["skip"]
    packed = ctx.index(ctx.compressed)
    questions = ctx.dev_questions()

    # Kịch bản 1: AND hai term, đúng bộ cặp term của thí nghiệm skip [M2]. Thời gian đo gồm cả giải mã.
    # Mốc so sánh chạy cùng đoạn code nhưng cả danh sách là MỘT khối, nên chênh lệch chỉ do skip pointer.
    pairs = sample_term_pairs(packed, packed.analyze, [q["question"] for q in questions], int(m2["n_pairs"]), random.Random(int(m2["seed"])))
    ordered = sorted(sorted(p, key=lambda t: (packed.df(t), t)) for p in pairs)  # (term ngắn, term dài)
    plain = IntersectStats()
    truth = [intersect(*([d for d, _ in packed.postings(t)] for t in pair), plain) for pair in ordered]
    logger.info("Giao không skip bằng intersect [M2]: %d cặp, %d phép so sánh (đối chiếu runs/sparse/skip.csv)", len(ordered), plain.comparisons)
    repeats, champion_block = int(ctx.ccfg["repeats"]), int(scfg["champion_block"])
    no_skip = max(packed.df(t) for t in packed.vocabulary())  # một khối chứa được danh sách dài nhất
    rows: list[dict[str, Any]] = []
    for block in [no_skip, *map(int, scfg["blocks"])]:
        row = measure_and(packed, ordered, truth, block, repeats)
        row["time_vs_no_skip"] = round(row["time_ms"] / (rows[0] if rows else row)["time_ms"], 3)
        row["skip_pct_of_postings"] = round(100 * row["skip_mb"] * MB / sum(packed.postings_bytes()), 1)
        rows.append({"block": "không skip" if block == no_skip else block, **row})
        logger.info("%s", rows[-1])
    write_csv(ctx.out_dir / "skip_and.csv", rows)

    # Skip có lợi khi nào: gom cặp term theo tỉ lệ df(term dài) / df(term ngắn)
    edges = [1, *map(int, scfg["df_ratio_bins"]), None]
    rows = []
    for lo, hi in zip(edges, edges[1:]):
        chosen = [i for i, (a, b) in enumerate(ordered) if packed.df(b) >= lo * packed.df(a) and (hi is None or packed.df(b) < hi * packed.df(a))]
        sub_pairs, sub_truth = [ordered[i] for i in chosen], [truth[i] for i in chosen]
        full, skip = (measure_and(packed, sub_pairs, sub_truth, block, repeats) for block in (no_skip, champion_block))
        rows.append({
            "df_ratio_min": lo, "df_ratio_max": hi, "block": champion_block, "pairs": len(chosen), "blocks_decoded_pct": skip["blocks_decoded_pct"],
            "time_ms_no_skip": full["time_ms"], "time_ms": skip["time_ms"], "time_vs_no_skip": round(skip["time_ms"] / full["time_ms"], 3),
            "mismatches": full["mismatches"] + skip["mismatches"],
        })
        logger.info("%s", rows[-1])
    write_csv(ctx.out_dir / "skip_by_ratio.csv", rows)

    # Kịch bản 2: bước chấm lại của bm25_champion [M2], bảng skip đã giải mã sẵn so với bảng skip trên postings nén
    rcfg = retriever_config(ctx.cfg, "bm25_champion")
    r = int(rcfg["pruning"]["r"])
    weighting = build_weighting(packed, rcfg)
    lists = ChampionLists(packed, weighting, r_max=r)
    makers: list[tuple[str, Callable[[], Any]]] = [
        ("skip.py [M2]: doc_id đã giải mã", lambda: build_skip_table(packed)),
        (f"khối {champion_block} trên postings nén", lambda: packed.block_skip_table(champion_block)),
    ]
    tables = [timed(make) for _, make in makers]
    retrievers = [ChampionRetriever(packed, packed.analyze, weighting, lists, r, table) for table, _ in tables]
    rankings, latency = run_pair(*retrievers, questions, int(ctx.ccfg["depth"]), "bm25_champion")
    mismatches = sum(rankings[0][q["qid"]] != rankings[1][q["qid"]] for q in questions)
    del retrievers
    write_csv(ctx.out_dir / "skip_champion.csv", [
        {
            "skip_table": label, "r": r, "n": len(questions), "table_ram_mb": round(ram_mb(make), 1), "build_s": round(tables[side][1], 2),
            "latency_ms_mean": round(statistics.fmean(latency[side]), 2), "latency_ms_p95": round(p95(latency[side]), 2),
            "queries_different": mismatches if side else 0,
        }
        for side, (label, make) in enumerate(makers)
    ])


COMMANDS: dict[str, Callable[[Context], None]] = {
    "normalize": cmd_normalize, "size": cmd_size, "cost": cmd_cost, "query": cmd_query, "skip": cmd_skip,
}


def main() -> None:
    """Phân tích tham số rồi chạy lệnh con."""
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*COMMANDS, "all"])
    parser.add_argument("--limit", type=int, default=None, help="Chỉ chạy N câu dev đầu (thử nhanh)")
    parser.add_argument("--config-file", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config_file)
    for name in COMMANDS if args.command == "all" else [args.command]:
        t0 = time.perf_counter()
        logger.info("=== %s ===", name)
        COMMANDS[name](Context(cfg, args.limit))  # Context mới cho mỗi lệnh: không giữ chỉ mục cũ trong RAM
        logger.info("=== %s xong sau %.1f phút ===", name, (time.perf_counter() - t0) / 60)


if __name__ == "__main__":
    main()
