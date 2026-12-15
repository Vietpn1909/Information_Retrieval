"""[M5 – Vinh] Chạy toàn bộ ablation bằng một harness duy nhất. Bảng ghi vào ``paths.eval_dir``.

Lệnh con:
  run         truy xuất mọi cấu hình trong ablation.systems (bỏ qua cấu hình đã chạy đủ)
  index-cost  kích thước và thời gian dựng chỉ mục của các cấu hình trục 3
  report      chấm điểm mọi run đã có, ghi ket_qua.csv, so_sanh.csv, do_phu_theo_k.csv,
              tran_da_buoc.csv, moi_truong.json và bang_ket_qua.md

Cấu hình của thành viên khác chưa merge được ghi "chưa có" trong bảng; merge xong chỉ cần chạy lại.

Ví dụ: uv run python scripts/run_ablation.py run --device cuda && uv run python scripts/run_ablation.py report
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from hmr.common.config import Config, index_path, load_config, retriever_config
from hmr.common.io import read_jsonl, read_qrels, read_trec_run
from hmr.common.log import setup_logging
from hmr.eval.ablation import (
    EvalContext,
    RunPaths,
    SystemSpec,
    is_available,
    load_systems,
    markdown_table,
    read_csv,
    run_system,
    summarize,
    write_csv,
    write_json,
)
from hmr.eval.efficiency import machine_info, payload_bytes
from hmr.eval.hops import bridge_headroom, hop_recall_at_k, hop_targets
from hmr.eval.metrics import aggregate, all_gold_at_k
from hmr.eval.significance import paired_compare
from hmr.index.inverted import InvertedIndex
from hmr.retrieval.factory import build_retriever, build_system, load_index

logger = logging.getLogger("run_ablation")

MB = 1024 * 1024


def load_questions(cfg: Config, limit: int | None) -> list[dict[str, Any]]:
    """Câu hỏi của split đánh giá."""
    split = cfg["ablation"]["split"]
    questions = [q for q in read_jsonl(cfg["paths"]["questions"]) if q["split"] == split]
    return questions[:limit] if limit else questions


def split_available(cfg: Config, specs: list[SystemSpec]) -> tuple[list[SystemSpec], list[SystemSpec]]:
    """``(chạy được, chưa có)``."""
    ready = [s for s in specs if is_available(cfg, s.config)]
    return ready, [s for s in specs if s not in ready]


# ------------------------------------------------------------------ lệnh con
def cmd_run(cfg: Config, args: argparse.Namespace) -> None:
    """Truy xuất từng cấu hình; mỗi cấu hình ghi run + trace ngay khi xong."""
    acfg = cfg["ablation"]
    if args.device and "dense" in cfg:
        cfg["dense"]["device"] = args.device  # không sửa dense.yaml của M3
    ready, pending = split_available(cfg, load_systems(cfg))
    if args.only:
        unknown = set(args.only) - {s.config for s in ready}
        if unknown:
            raise SystemExit(f"Không chạy được: {sorted(unknown)}. Có: {[s.config for s in ready]}")
        ready = [s for s in ready if s.config in args.only]
    for s in pending:
        logger.warning("Bỏ qua '%s': chưa có trong repo (%s)", s.config, s.owner or "?")
    questions = load_questions(cfg, args.limit)
    titles = [d["title"] for d in read_jsonl(cfg["paths"]["corpus"])]
    out_dir = Path(args.out_dir or cfg["paths"]["eval_dir"])
    for s in ready:
        paths = RunPaths(out_dir, s.config)
        if not args.force and paths.complete(len(questions)):
            logger.info("%s: đã có đủ %d câu — bỏ qua (--force để chạy lại)", s.config, len(questions))
            continue
        t0 = time.perf_counter()
        system = build_system(cfg, s.config, titles)
        setup_s = time.perf_counter() - t0
        run_system(system, s.config, questions, paths, int(acfg["depth"]), int(acfg["warmup"]), int(acfg["trace_depth"]))
        meta = {"config": s.config, "n": len(questions), "depth": acfg["depth"], "setup_s": round(setup_s, 1),
                "params": retriever_config(cfg, s.config), "machine": machine_info()}
        if "dense" in cfg and "index" not in retriever_config(cfg, s.config):
            meta["dense_device"] = cfg["dense"]["device"]
        write_json(out_dir / "meta" / f"{s.config}.json", meta)


def cmd_index_cost(cfg: Config, args: argparse.Namespace) -> None:
    """Kích thước postings (không tính overhead Python) và thời gian dựng, cho các cấu hình trục 3."""
    ready, _ = split_available(cfg, load_systems(cfg))
    n_docs = sum(1 for _ in read_jsonl(cfg["paths"]["corpus"]))
    built: dict[str, dict[str, float]] = {}
    rows = []
    for s in (s for s in ready if 3 in s.axes):
        iname = retriever_config(cfg, s.config)["index"]
        if iname not in built:
            t0 = time.perf_counter()
            InvertedIndex.from_corpus(read_jsonl(cfg["paths"]["corpus"]), total=n_docs, **cfg["indexes"][iname])
            build_s = time.perf_counter() - t0
            blobs = load_index(cfg, iname)._postings  # chỉ đọc; mỗi blob = (doc_ids, tfs, positions) đã mã hoá
            built[iname] = {
                "index_build_s": build_s,
                "docid_tf_mb": sum(payload_bytes(b[:2]) for b in blobs.values()) / MB,
                "positions_mb": sum(payload_bytes(b[2]) for b in blobs.values()) / MB,
                "file_mb": index_path(cfg, iname).stat().st_size / MB,
            }
        t0 = time.perf_counter()
        load_index(cfg, iname)
        load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        retriever = build_retriever(cfg, s.config)
        extra_s = max(0.0, time.perf_counter() - t0 - load_s)
        extra = getattr(retriever, "lists", None) or getattr(retriever, "tiers", None)
        extra_mb = payload_bytes(vars(extra)) / MB if extra is not None else 0.0
        row = {"config": s.config, "label": s.label, "index": iname, **built[iname]}
        row.update({"extra_mb": extra_mb, "extra_build_s": extra_s, "total_mb": row["docid_tf_mb"] + extra_mb})
        rows.append({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})
        logger.info("%s: %s", s.config, rows[-1])
    write_csv(Path(args.out_dir or cfg["paths"]["eval_dir"]) / "chi_phi_chi_muc.csv", rows)


def cmd_report(cfg: Config, args: argparse.Namespace) -> None:
    """Chấm mọi run đã có và ghi các bảng."""
    acfg = cfg["ablation"]
    out_dir = Path(args.out_dir or cfg["paths"]["eval_dir"])
    questions = load_questions(cfg, args.limit)
    docs = {d["doc_id"]: d for d in read_jsonl(cfg["paths"]["corpus"])}
    ctx = EvalContext(
        questions, read_qrels(cfg["paths"]["qrels"]), hop_targets(questions, docs),
        cfg["eval"]["measures"], acfg["all_gold_k"], acfg["hop_k"],
    )
    specs = load_systems(cfg)
    rows: list[dict[str, Any]] = []
    per_query = {}
    missing: list[SystemSpec] = []
    for s in specs:
        paths = RunPaths(out_dir, s.config)
        if not paths.complete(len(questions)):
            missing.append(s)
            rows.append({"config": s.config, "label": s.label, "group": "all", "status": f"chưa có ({s.owner})" if s.owner else "chưa chạy"})
            continue
        new_rows, per_query[s.config] = summarize(ctx, s, paths)
        rows += [{**r, "status": "ok"} for r in new_rows]
        logger.info("%s: %s", s.config, new_rows[0])
    # Dòng đầy đủ trước để cột CSV đúng thứ tự, sau đó trả về thứ tự trong config
    columns = list(dict.fromkeys(k for r in sorted(rows, key=lambda r: r["status"] != "ok") for k in r))
    write_csv(out_dir / "ket_qua.csv", [{k: r.get(k, "") for k in columns} for r in rows])

    curve = []
    for s in (s for s in specs if s.config in per_query):
        run = read_trec_run(RunPaths(out_dir, s.config).run)
        hops = aggregate(hop_recall_at_k(run, ctx.targets, acfg["curve_k"]))[0][2] if ctx.targets else {}
        gold = aggregate(all_gold_at_k(run, ctx.qrels, ctx.qids, acfg["curve_k"]))[0][2]
        curve += [
            {"config": s.config, "label": s.label, "k": k,
             **{m: round(v[f"{m}@{k}"], 4) for m, v in (("Hop1", hops), ("Hop2", hops), ("AllGold", gold)) if v}}
            for k in acfg["curve_k"]
        ]
    write_csv(out_dir / "do_phu_theo_k.csv", curve)
    headroom = [
        {"config": s.config, "label": s.label, "k": k,
         **{m: round(v, 4) for m, v in bridge_headroom(read_trec_run(RunPaths(out_dir, s.config).run), ctx.targets, docs, k).items()}}
        for s in specs if s.config in per_query and 1 in s.axes for k in acfg["hop_k"]
    ]
    write_csv(out_dir / "tran_da_buoc.csv", headroom)

    boot = acfg["bootstrap"]
    types = {q["qid"]: q["type"] for q in questions}
    comparisons = []
    # Cặp (trước, sau): cấu hình đứng trước theo ``vs``, cộng các cặp ngoài chuỗi trong ``extra_pairs``
    pairs = [(s.vs, s.config) for s in specs if s.vs] + [(a, b) for a, b in acfg.get("extra_pairs") or []]
    for vs, config in pairs:
        if vs not in per_query or config not in per_query:
            continue
        for group in ("all", "bridge", "comparison"):
            qids = [q for q in ctx.qids if group in ("all", types[q])]
            for m in boot["measures"]:
                c = paired_compare(
                    [per_query[vs][q][m] for q in qids], [per_query[config][q][m] for q in qids],
                    int(boot["samples"]), int(boot["seed"]),
                )
                comparisons.append({
                    "config": config, "vs": vs, "group": group, "measure": m, "n": c.n,
                    "vs_mean": round(c.mean_a, 4), "mean": round(c.mean_b, 4), "diff": round(c.diff, 4),
                    "ci_low": round(c.ci_low, 4), "ci_high": round(c.ci_high, 4), "p": round(c.p_value, 4),
                })
    write_csv(out_dir / "so_sanh.csv", comparisons)
    metas = [json.loads(p.read_text(encoding="utf-8")) for s in specs if (p := out_dir / "meta" / f"{s.config}.json").exists()]
    write_json(out_dir / "moi_truong.json", metas)
    cost_path = out_dir / "chi_phi_chi_muc.csv"
    cost = {r["config"]: r for r in read_csv(cost_path)} if cost_path.exists() else {}
    (out_dir / "bang_ket_qua.md").write_text(render_markdown(specs, rows, comparisons, cost, headroom), encoding="utf-8", newline="\n")
    logger.info("Đã ghi %s", out_dir / "bang_ket_qua.md")
    for s in missing:
        logger.warning("Thiếu '%s' (%s)", s.config, s.owner or "chưa chạy")


def fmt(row: dict[str, Any]) -> dict[str, Any]:
    """Độ đo 4 chữ số, độ trễ 1 chữ số — cột số thẳng hàng trong báo cáo."""
    return {k: (f"{v:.1f}" if k.startswith("latency") else f"{v:.4f}") if isinstance(v, float) else v for k, v in row.items()}


def render_markdown(
    specs: list[SystemSpec],
    rows: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    cost: dict[str, dict[str, str]],
    headroom: list[dict[str, Any]],
) -> str:
    """Các bảng dán thẳng vào báo cáo (sinh tự động, không sửa tay)."""
    by_axis = {a: {s.config for s in specs if a in s.axes} for a in (1, 3)}
    labels = {s.config: s.label for s in specs}
    rows = [{**fmt(r), **{k: cost.get(r["config"], {}).get(k) for k in ("total_mb", "index_build_s", "extra_build_s")}} for r in rows]
    overall = [r for r in rows if r["group"] == "all"]
    latency = {"latency_ms_p50": "p50 (ms)", "latency_ms_p95": "p95 (ms)", "status": "Trạng thái"}
    main_cols = {"label": "Cấu hình", "P@5": "P@5", "R@10": "R@10", "R@100": "R@100", "MAP": "MAP", "nDCG@10": "nDCG@10", "MRR": "MRR",
                 "AllGold@10": "Đủ 2 đoạn vàng @10", **latency}
    type_cols = {"label": "Cấu hình", "group": "Loại câu", "n": "n", "R@10": "R@10", "R@100": "R@100", "nDCG@10": "nDCG@10",
                 "AllGold@10": "Đủ 2 đoạn vàng @10"}
    hop_cols = {"label": "Cấu hình", "Hop1@10": "Hop 1 @10", "Hop2@10": "Hop 2 @10", "Hop1@100": "Hop 1 @100", "Hop2@100": "Hop 2 @100"}
    index_cols = {"label": "Cấu hình", "total_mb": "Postings (MB)", "index_build_s": "Dựng chỉ mục (s)", "extra_build_s": "Dựng thêm (s)",
                  "R@100": "R@100", "nDCG@10": "nDCG@10", **latency}
    cmp_cols = {"label": "Cấu hình", "vs_label": "So với", "group": "Nhóm", "measure": "Độ đo", "vs_mean": "Trước", "mean": "Sau",
                "diff": "Hiệu", "ci": "KTC 95%", "p": "p"}

    def compare_table(axis: int, groups: tuple[str, ...]) -> str:
        return markdown_table([
            {**fmt(c), "label": labels[c["config"]], "vs_label": labels[c["vs"]], "diff": f"{c['diff']:+.4f}",
             "ci": f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]", "p": "< 0.001" if c["p"] < 0.001 else f"{c['p']:.3f}"}
            for c in comparisons
            if c["config"] in by_axis[axis] and c["vs"] in by_axis[axis] and c["group"] in groups
            and (c["ci_low"], c["ci_high"]) != (0, 0)  # hai cấu hình cho kết quả trùng hệt: không có gì để so
        ], cmp_cols)

    return "\n\n".join([
        "<!-- Sinh tự động bởi scripts/run_ablation.py report — không sửa tay -->\n# Bảng kết quả ablation (dev)",
        "## Trục 1 — Theo phương pháp truy xuất",
        markdown_table([r for r in overall if r["config"] in by_axis[1]], main_cols),
        "So sánh cặp với cấu hình đứng trước (bootstrap theo câu hỏi, p từ kiểm định hoán vị; bỏ các cặp trùng hệt):",
        compare_table(1, ("all",)),
        "## Trục 2 — Theo loại câu hỏi",
        markdown_table([r for r in rows if r["config"] in by_axis[1] and r["group"] != "all"], type_cols),
        "Độ phủ từng hop, chỉ tính câu bridge xác định được hop 2:",
        markdown_table([r for r in rows if r["config"] in by_axis[1] and r["group"] == "bridge"], hop_cols),
        compare_table(1, ("bridge", "comparison")),
        "Trần của bước hop 2: trong các câu bridge bị trượt hop 2, bao nhiêu câu đã có đoạn hop 1 trong top-k và đoạn đó nhắc "
        "đúng tên đoạn hop 2 (tỉ lệ tính trên mọi câu bridge xác định được hop 2, trừ cột cuối).",
        markdown_table([fmt(h) for h in headroom], {"label": "Cấu hình", "k": "k", "hop2_miss": "Trượt hop 2", "recoverable": "Có thể cứu",
                                                    "share": "Phần cứu được / trượt"}),
        "## Trục 3 — Hiệu quả và hiệu năng của chỉ mục thưa",
        "Postings = doc_id + tf (+ champion list / tầng), không tính vị trí từ và overhead của Python.",
        markdown_table([r for r in overall if r["config"] in by_axis[3]], index_cols),
        compare_table(3, ("all",)),
    ]) + "\n"


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "index-cost", "report"])
    parser.add_argument("--only", nargs="+", default=None, help="Chỉ chạy các cấu hình này (lệnh run)")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ dùng N câu đầu (thử nhanh, nên kèm --out-dir)")
    parser.add_argument("--force", action="store_true", help="Chạy lại dù đã có kết quả")
    parser.add_argument("--device", default=None, help="Thiết bị cho dense/rerank: cpu | cuda (mặc định theo dense.yaml)")
    parser.add_argument("--out-dir", default=None, help="Mặc định paths.eval_dir")
    parser.add_argument("--config-file", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config_file)
    {"run": cmd_run, "index-cost": cmd_index_cost, "report": cmd_report}[args.command](cfg, args)


if __name__ == "__main__":
    main()
