"""[M5 – Vinh] Phân tích lỗi: lấy mẫu câu mà hệ thống tốt nhất trả lời sai, phân loại nguyên nhân.

Lệnh con:
  sample     lấy ``errors.n`` câu sai (F1 < ``errors.max_f1``) từ cau_tra_loi.csv, gán nhãn tự động, ghi loi_50.csv
             + hồ sơ từng câu (loi_50_ho_so.md) để đọc tay
  summarize  gộp nhãn cuối cùng (cột nhan_tay nếu có, không thì nhan_tu_dong) thành loi_tong_hop.csv

Cột ``nhan_tay`` và ``ghi_chu`` điền bằng tay sau khi đọc hồ sơ; chạy lại ``sample`` giữ nguyên hai cột này.
"""

from __future__ import annotations

import argparse
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

from hmr.common.config import Config, load_config
from hmr.common.io import read_jsonl, read_trec_run
from hmr.common.log import setup_logging
from hmr.eval.ablation import RunPaths, read_csv, write_csv
from hmr.eval.errors import LABELS, classify
from hmr.eval.hops import hop_targets
from hmr.eval.metrics import ranked_docs

logger = logging.getLogger("error_analysis")


def final_label(row: dict[str, str]) -> str:
    """Nhãn đọc tay được ưu tiên hơn nhãn tự động."""
    label = row["nhan_tay"] or row["nhan_tu_dong"]
    if label not in LABELS:
        raise ValueError(f"{row['qid']}: nhãn '{label}' không hợp lệ. Có: {sorted(LABELS)}")
    return label


def cmd_sample(cfg: Config, out_dir: Path) -> None:
    """Chọn mẫu câu sai và ghi hồ sơ."""
    ecfg = cfg["errors"]
    config, top_k = ecfg["config"], int(cfg["reader"]["top_k"])
    answers = [a for a in read_csv(out_dir / "cau_tra_loi.csv") if a["config"] == config]
    wrong = [a for a in answers if float(a["F1"]) < float(ecfg["max_f1"])]
    picked = random.Random(ecfg["seed"]).sample(wrong, min(int(ecfg["n"]), len(wrong)))
    logger.info("%s: %d/%d câu sai (F1 < %s), lấy %d câu", config, len(wrong), len(answers), ecfg["max_f1"], len(picked))

    docs = {d["doc_id"]: d for d in read_jsonl(cfg["paths"]["corpus"])}
    questions = {q["qid"]: q for q in read_jsonl(cfg["paths"]["questions"])}
    targets = hop_targets([questions[a["qid"]] for a in picked], docs)
    paths = RunPaths(out_dir, config)
    run = read_trec_run(paths.run)
    traces = {t["qid"]: t for t in read_jsonl(paths.trace)}
    csv_path = out_dir / "loi_50.csv"
    manual = {r["qid"]: r for r in read_csv(csv_path)} if csv_path.exists() else {}

    rows: list[dict[str, Any]] = []
    sheets: list[str] = []
    for i, a in enumerate(picked, start=1):
        q = questions[a["qid"]]
        ranking = [int(d) for d in ranked_docs(run[a["qid"]])]
        target = targets.get(a["qid"])
        ranks = {d: ranking.index(d) + 1 if d in ranking else None for d in q["gold_doc_ids"]}
        label = classify(
            q["gold_doc_ids"], ranking[:top_k], target, traces[a["qid"]]["hops"], docs[target.hop2]["title"] if target else None
        )
        kept = manual.get(a["qid"], {})
        rows.append({
            "stt": i, "qid": a["qid"], "type": q["type"], "question": q["question"], "gold": q["answer"], "answer": a["answer"],
            "F1": a["F1"], "hang_doan_vang": "; ".join(f"{docs[d]['title']}: {r or '>100'}" for d, r in ranks.items()),
            "nhan_tu_dong": label, "nhan_tay": kept.get("nhan_tay", ""), "ghi_chu": kept.get("ghi_chu", ""),
        })
        hop_of = {target.hop1: "hop 1", target.hop2: "hop 2"} if target else {}
        facts = {(f["doc_id"], f["sent_id"]) for f in q["supporting_facts"]}
        lines = [f"## {i}. {q['question']}", f"- qid `{a['qid']}`, {q['type']}; đáp án gốc: **{q['answer']}**; hệ thống: **{a['answer']}** (F1 {a['F1']})",
                 f"- Nhãn tự động: {LABELS[label]}"]
        for d in q["gold_doc_ids"]:
            sents = " ".join(f"**{s.strip()}**" if (d, j) in facts else s.strip() for j, s in enumerate(docs[d]["sentences"]))
            lines.append(f"- Vàng [{hop_of.get(d, '?')}], hạng {ranks[d] or '>100'} — *{docs[d]['title']}*: {sents}")
        lines.append("- LLM được đọc: " + "; ".join(docs[d]["title"] for d in ranking[:top_k]))
        sheets.append("\n".join(lines))
    write_csv(csv_path, rows)
    sheet_path = out_dir / "loi_50_ho_so.md"
    sheet_path.write_text("# Hồ sơ các câu trả lời sai (câu dẫn chứng in đậm)\n\n" + "\n\n".join(sheets) + "\n", encoding="utf-8", newline="\n")
    logger.info("Đã ghi %s | nhãn tự động: %s", sheet_path, dict(Counter(r["nhan_tu_dong"] for r in rows)))


def cmd_summarize(cfg: Config, out_dir: Path) -> None:
    """Đếm nhãn cuối cùng, tách theo loại câu."""
    rows = read_csv(out_dir / "loi_50.csv")
    counts = Counter((final_label(r), r["type"]) for r in rows)
    table = []
    for label, name in LABELS.items():
        bridge, comparison = counts[label, "bridge"], counts[label, "comparison"]
        table.append({"nhan": label, "nguyen_nhan": name, "so_cau": bridge + comparison,
                      "ti_le_pct": round(100 * (bridge + comparison) / len(rows), 1), "bridge": bridge, "comparison": comparison})
    write_csv(out_dir / "loi_tong_hop.csv", table)
    changed = sum(bool(r["nhan_tay"]) and r["nhan_tay"] != r["nhan_tu_dong"] for r in rows)
    logger.info("%d câu, %d câu đổi nhãn sau khi đọc tay: %s", len(rows), changed, {t["nhan"]: t["so_cau"] for t in table})


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sample", "summarize"])
    parser.add_argument("--config-file", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config_file)
    {"sample": cmd_sample, "summarize": cmd_summarize}[args.command](cfg, Path(cfg["paths"]["eval_dir"]))


if __name__ == "__main__":
    main()
