"""Bước 5: sinh câu trả lời bằng FLAN-T5 từ một hoặc nhiều TREC run, chấm EM / F1 theo HotpotQA.

Chấm bằng ``hmr.eval.answer`` [M5] (cùng quy tắc script chính thức). Khác ``evaluate_answers.py`` [M5]
ở chỗ bộ đọc chạy ngay trong máy, tất định, nên chấm được toàn bộ 7405 câu dev.

Nhận run của MỌI cấu hình (thưa, dày, lai, đa bước). ``gold`` thay cho đường dẫn run nghĩa là
đưa thẳng 2 đoạn vàng vào bộ đọc: mức trần khi truy xuất hoàn hảo.

Ví dụ: python scripts/answer_questions.py --run runs/hybrid_rrf.txt gold --csv-out runs/answer/dev.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hmr.answer.reader import build_reader
from hmr.common.config import load_config
from hmr.common.io import read_jsonl, read_trec_run, write_jsonl
from hmr.common.log import setup_logging
from hmr.eval.answer import answer_prf, exact_match

logger = logging.getLogger("answer_questions")

GOLD = "gold"


def ranked_doc_ids(scores: Mapping[str, float], n: int) -> list[int]:
    """n đoạn điểm cao nhất (hoà điểm thì giữ thứ tự trong run file)."""
    return [int(d) for d, _ in sorted(scores.items(), key=lambda p: -p[1])[:n]]


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """EM / F1 chung và theo loại câu, kèm tỉ lệ câu có đủ 2 đoạn vàng trong ngữ cảnh."""

    def mean(key: str, rows: Sequence[Mapping[str, Any]]) -> float | None:
        return round(statistics.fmean(r[key] for r in rows), 4) if rows else None

    full = [r for r in records if r["both_gold"]]
    part = [r for r in records if not r["both_gold"]]
    row: dict[str, Any] = {"n": len(records), "EM": mean("em", records), "F1": mean("f1", records)}
    for kind in ("bridge", "comparison"):
        rows = [r for r in records if r["type"] == kind]
        row[f"{kind}_EM"], row[f"{kind}_F1"] = mean("em", rows), mean("f1", rows)
    row["both_gold_in_context"] = mean("both_gold", records)
    row["F1_if_both_gold"], row["F1_if_missing_gold"] = mean("f1", full), mean("f1", part)
    return row


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs="+", required=True, help=f"Một hoặc nhiều run file, hoặc '{GOLD}'")
    parser.add_argument("--split", choices=["dev", "train"], default="dev")
    parser.add_argument("--reader", nargs="+", default=None, help="Khoá trong answer.readers (mặc định answer.reader)")
    parser.add_argument("--top-n", nargs="+", type=int, default=None, help="Số đoạn đưa vào bộ đọc (mặc định answer.top_n)")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ chạy N câu đầu")
    parser.add_argument("--device", default=None, help="cpu | cuda (mặc định answer.device)")
    parser.add_argument("--csv-out", default=None, help="Ghi bảng tổng hợp ra CSV")
    parser.add_argument("--config-file", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config_file)
    acfg = cfg["answer"]
    questions = [q for q in read_jsonl(cfg["paths"]["questions"]) if q["split"] == args.split]
    if args.limit:
        questions = questions[: args.limit]
    corpus = list(read_jsonl(cfg["paths"]["corpus"]))
    runs = {r: None if r == GOLD else read_trec_run(r) for r in args.run}

    rows: list[dict[str, Any]] = []
    for reader_name in args.reader or [acfg["reader"]]:
        reader = build_reader(cfg, reader_name, args.device)
        for run_arg, run in runs.items():
            for top_n in [2] if run is None else (args.top_n or [int(acfg["top_n"])]):
                name = GOLD if run is None else Path(run_arg).stem
                doc_ids = [
                    q["gold_doc_ids"] if run is None else ranked_doc_ids(run.get(q["qid"], {}), top_n) for q in questions
                ]
                empty = sum(not ids for ids in doc_ids)
                if empty:
                    logger.warning("%s: %d/%d câu không có trong run -> tính 0 điểm", name, empty, len(questions))
                t0 = time.perf_counter()
                todo = [i for i, ids in enumerate(doc_ids) if ids]
                answered = reader.answer(
                    [questions[i]["question"] for i in todo], [[corpus[d] for d in doc_ids[i]] for i in todo]
                )
                ms = (time.perf_counter() - t0) * 1000 / max(len(todo), 1)
                predictions = dict(zip(todo, answered))
                records = [
                    {
                        "qid": q["qid"],
                        "type": q["type"],
                        "question": q["question"],
                        "gold": q["answer"],
                        "prediction": predictions.get(i, ""),
                        "em": exact_match(predictions.get(i, ""), q["answer"]),
                        "f1": answer_prf(predictions.get(i, ""), q["answer"])[0],
                        "both_gold": set(q["gold_doc_ids"]) <= set(doc_ids[i]),
                        "doc_ids": doc_ids[i],
                    }
                    for i, q in enumerate(questions)
                ]
                out = Path(cfg["paths"]["answer_dir"]) / f"{name}.{args.split}.{reader_name}.top{top_n}.jsonl"
                write_jsonl(out, records)
                row = {"run": name, "split": args.split, "reader": reader_name, "top_n": top_n, **summarize(records)}
                row["ms_per_question"] = round(ms, 1)
                rows.append(row)
                logger.info("%s -> %s", row, out)

    if args.csv_out:
        path = Path(args.csv_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Đã ghi %s", path)


if __name__ == "__main__":
    main()
