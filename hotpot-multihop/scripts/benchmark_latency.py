"""Đo thời gian truy xuất mỗi câu của nhiều cấu hình trên CÙNG một máy, cùng bộ câu hỏi dev.

Mỗi cấu hình đi qua ``build_system`` như ``run_retrieval.py`` (kể cả đa bước), từng câu một,
gồm cả bước mã hoá truy vấn. Bỏ vài câu đầu (khởi động) trước khi đo.

Ví dụ: python scripts/benchmark_latency.py --config tfidf bm25_tuned hybrid_rrf --device cuda
"""

from __future__ import annotations

import argparse
import csv
import gc
import logging
import os
import platform
import statistics
from pathlib import Path
from typing import Any

from tqdm import tqdm

from hmr.common.config import load_config
from hmr.common.io import read_jsonl
from hmr.common.log import setup_logging
from hmr.retrieval.factory import build_system

logger = logging.getLogger("benchmark_latency")


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", required=True, help="Tên cấu hình trong retrievers")
    parser.add_argument("--n", type=int, default=500, help="Số câu dev được đo")
    parser.add_argument("--warmup", type=int, default=20, help="Số câu chạy trước, không tính")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--device", default=None, help="Ghi đè dense.device: cpu | cuda")
    parser.add_argument("--out", default=None, help="Mặc định runs/latency/latency.csv")
    parser.add_argument("--config-file", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config_file)
    if args.device:
        cfg["dense"]["device"] = args.device
    device = cfg["dense"]["device"]
    dev = [q["question"] for q in read_jsonl(cfg["paths"]["questions"]) if q["split"] == "dev"]
    warmup, measured = dev[: args.warmup], dev[args.warmup : args.warmup + args.n]
    titles = [d["title"] for d in read_jsonl(cfg["paths"]["corpus"])]

    rows: list[dict[str, Any]] = []
    for name in args.config:
        system = build_system(cfg, name, titles)
        for q in warmup:
            system.search(q, args.k)
        lat = [system.search(q, args.k).latency_ms for q in tqdm(measured, desc=name, unit="q", leave=False)]
        row = {
            "config": name,
            "n": len(lat),
            "k": args.k,
            "mean_ms": round(statistics.fmean(lat), 1),
            "median_ms": round(statistics.median(lat), 1),
            "p95_ms": round(statistics.quantiles(lat, n=20)[-1], 1),
            "model_device": device,
        }
        rows.append(row)
        logger.info("%s", row)
        del system
        gc.collect()

    out = Path(args.out) if args.out else Path(cfg["paths"]["runs_dir"]) / "latency" / "latency.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Máy: %s, %s luồng | đã ghi %s", platform.processor(), os.cpu_count(), out)


if __name__ == "__main__":
    main()
