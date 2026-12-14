"""[M5 – Vinh] Chấm câu trả lời (EM, F1) và dẫn chứng (Supporting-Fact F1).

Lệnh con:
  tune-evidence  dò tham số chọn câu dẫn chứng trên train, ghi dan_chung_tune.csv
  evidence       Supporting-Fact F1 của mọi run dev đã có (không cần LLM), ghi dan_chung.csv
  export         lấy mẫu câu dev, ghi prompt theo lô cho LLM (KHÔNG chứa đáp án) vào --work-dir
  score          đọc câu trả lời trong --work-dir, ghi cau_tra_loi.csv và tra_loi.csv

Mỗi lô là ``<lô>.prompt.txt``; LLM trả về ``<lô>.answer.tsv`` gồm các dòng ``số thứ tự<TAB>câu trả lời``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tqdm import tqdm

from hmr.common.config import Config, load_config
from hmr.common.io import read_jsonl, read_trec_run
from hmr.common.log import setup_logging
from hmr.eval.ablation import RunPaths, load_systems, write_csv, write_json
from hmr.eval.answer import Fact, score_question, supporting_fact_prf
from hmr.eval.evidence import Idf, make_idf, predict_facts
from hmr.eval.metrics import ranked_docs
from hmr.eval.reader import INSTRUCTIONS, format_passages
from hmr.eval.significance import paired_compare
from hmr.retrieval.factory import build_system, load_index

logger = logging.getLogger("evaluate_answers")

ORACLE = "gold"
Docs = dict[int, dict[str, Any]]


class Context:
    """Dữ liệu dùng chung giữa các lệnh con."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.out_dir = Path(cfg["paths"]["eval_dir"])
        self.docs: Docs = {d["doc_id"]: d for d in read_jsonl(cfg["paths"]["corpus"])}
        self.questions = list(read_jsonl(cfg["paths"]["questions"]))
        index = load_index(cfg, "stem")
        self.analyzer = index.analyze
        self.idf: Idf = make_idf(index)

    def split(self, name: str) -> list[dict[str, Any]]:
        """Câu hỏi của một split."""
        return [q for q in self.questions if q["split"] == name]

    def run(self, config: str) -> tuple[dict[str, list[int]], dict[str, dict[int, list[int]]]]:
        """``(thứ hạng, sent_ids hệ thống tự chọn)`` của một cấu hình đã chạy."""
        paths = RunPaths(self.out_dir, config)
        rankings = {q: [int(d) for d in ranked_docs(s)] for q, s in read_trec_run(paths.run).items()}
        sents = {t["qid"]: {int(d): s for d, s in t["sent_ids"].items()} for t in read_jsonl(paths.trace)}
        return rankings, sents

    def facts(self, question: Mapping[str, Any], ranking: Sequence[int], params: Mapping[str, Any],
              sent_ids: Mapping[int, Sequence[int]] | None = None) -> list[Fact]:
        """Dẫn chứng dự đoán với bộ tham số ``params``."""
        return predict_facts(
            question["question"], ranking, self.docs, self.analyzer, self.idf,
            int(params["top_passages"]), int(params["per_passage"]), bool(params["lead"]), sent_ids,
        )


def gold_facts(question: Mapping[str, Any]) -> list[Fact]:
    """Nhãn vàng (title, sent_id)."""
    return [(f["title"], f["sent_id"]) for f in question["supporting_facts"]]


def cmd_tune_evidence(ctx: Context, args: argparse.Namespace) -> None:
    """Dò lưới trên train theo SP-F1."""
    tcfg = ctx.cfg["evidence"]["tune"]
    if args.device and "dense" in ctx.cfg:
        ctx.cfg["dense"]["device"] = args.device
    questions = random.Random(tcfg["seed"]).sample(ctx.split(tcfg["split"]), int(tcfg["questions"]))
    system = build_system(ctx.cfg, tcfg["config"], [ctx.docs[i]["title"] for i in range(len(ctx.docs))])
    depth = max(tcfg["top_passages"])
    rankings = [
        [p.doc_id for p in system.search(q["question"], depth).ranked_passages]
        for q in tqdm(questions, desc=f"{tcfg['config']} ({tcfg['split']})", unit="q", mininterval=5)
    ]
    rows = []
    for top, per, lead in itertools.product(tcfg["top_passages"], tcfg["per_passage"], tcfg["lead"]):
        if per == 0 and not lead:
            continue  # không chọn câu nào
        params = {"top_passages": top, "per_passage": per, "lead": lead}
        scores = [supporting_fact_prf(ctx.facts(q, r, params), gold_facts(q)) for q, r in zip(questions, rankings)]
        em, f1, p, r = (statistics.fmean(c) for c in zip(*scores))
        rows.append({**params, "SP-F1": round(f1, 4), "SP-P": round(p, 4), "SP-R": round(r, 4), "SP-EM": round(em, 4)})
    rows.sort(key=lambda r: -r["SP-F1"])
    write_csv(ctx.out_dir / "dan_chung_tune.csv", rows)
    logger.info("Tốt nhất trên %s: %s", tcfg["split"], rows[0])


def cmd_evidence(ctx: Context, args: argparse.Namespace) -> None:
    """SP-F1 trên toàn bộ dev cho mọi cấu hình đã chạy."""
    params = ctx.cfg["evidence"]
    questions = ctx.split(ctx.cfg["ablation"]["split"])
    rows = []
    for s in load_systems(ctx.cfg):
        if 1 not in s.axes or not RunPaths(ctx.out_dir, s.config).complete(len(questions)):
            continue
        rankings, sents = ctx.run(s.config)
        scored = [
            (q["type"], supporting_fact_prf(ctx.facts(q, rankings.get(q["qid"], []), params, sents.get(q["qid"])), gold_facts(q)))
            for q in questions
        ]
        for group in ("all", "bridge", "comparison"):
            values = [v for t, v in scored if group in ("all", t)]
            em, f1, p, r = (statistics.fmean(c) for c in zip(*values))
            rows.append({"config": s.config, "label": s.label, "group": group, "n": len(values), "SP-F1": round(f1, 4),
                         "SP-P": round(p, 4), "SP-R": round(r, 4), "SP-EM": round(em, 4)})
    write_csv(ctx.out_dir / "dan_chung.csv", rows)


def sample_questions(ctx: Context) -> list[dict[str, Any]]:
    """Mẫu cố định theo seed, dùng chung cho mọi cấu hình (so sánh cặp)."""
    s = ctx.cfg["reader"]["sample"]
    return random.Random(s["seed"]).sample(ctx.split(ctx.cfg["ablation"]["split"]), int(s["n"]))


def reader_conditions(ctx: Context) -> dict[str, dict[str, list[int]]]:
    """``{điều kiện: {qid: các doc_id LLM được đọc}}``."""
    rcfg = ctx.cfg["reader"]
    questions = sample_questions(ctx)
    conditions: dict[str, dict[str, list[int]]] = {}
    for config in rcfg["configs"]:
        if not RunPaths(ctx.out_dir, config).run.exists():
            logger.warning("Bỏ qua '%s': chưa có run", config)
            continue
        rankings, _ = ctx.run(config)
        conditions[config] = {q["qid"]: rankings[q["qid"]][: int(rcfg["top_k"])] for q in questions}
    if rcfg["oracle"]:
        conditions[ORACLE] = {q["qid"]: list(q["gold_doc_ids"]) for q in questions}
    return conditions


def cmd_export(ctx: Context, args: argparse.Namespace) -> None:
    """Ghi các lô prompt. Tên lô không lộ cấu hình; bảng ánh xạ nằm riêng trong manifest.json.

    Chữ cái của lô theo vị trí cấu hình trong ``reader.configs``, nên xuất lại sau khi có thêm run
    không làm đổi tên các lô cũ.
    """
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    by_qid = {q["qid"]: q for q in sample_questions(ctx)}
    size = int(ctx.cfg["reader"]["batch_size"])
    manifest: dict[str, Any] = {}
    order = [*ctx.cfg["reader"]["configs"], ORACLE]
    for config, reads in reader_conditions(ctx).items():
        c, qids = order.index(config), list(reads)
        for b in range(0, len(qids), size):
            name = f"lo_{chr(ord('a') + c)}{b // size + 1}"
            blocks = [
                f"=== {i} ===\nPassages:\n{format_passages(reads[q], ctx.docs)}\nQuestion: {by_qid[q]['question']}"
                for i, q in enumerate(qids[b : b + size], start=1)
            ]
            (work / f"{name}.prompt.txt").write_text(INSTRUCTIONS + "\n\n" + "\n\n".join(blocks) + "\n", encoding="utf-8")
            manifest[name] = {"config": config, "qids": qids[b : b + size]}
    write_json(Path(args.manifest), manifest)


def read_answers(path: Path, n: int) -> dict[int, str]:
    """Đọc ``số<TAB>câu trả lời``; thiếu / thừa / trùng số thứ tự thì báo lỗi."""
    answers: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        number, _, answer = line.partition("\t")
        if int(number) in answers:
            raise ValueError(f"{path.name}: trùng câu {number}")
        answers[int(number)] = answer.strip()
    if set(answers) != set(range(1, n + 1)):
        raise ValueError(f"{path.name}: cần đúng các câu 1..{n}, lệch {sorted(set(answers) ^ set(range(1, n + 1)))}")
    return answers


def cmd_score(ctx: Context, args: argparse.Namespace) -> None:
    """Chấm EM/F1/SP/Joint cho các câu trong mẫu."""
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    by_qid = {q["qid"]: q for q in sample_questions(ctx)}
    reads = reader_conditions(ctx)
    runs = {c: ctx.run(c) for c in reads if c != ORACLE}
    details: list[dict[str, Any]] = []
    for name, batch in manifest.items():
        answers = read_answers(Path(args.work_dir) / f"{name}.answer.tsv", len(batch["qids"]))
        config = batch["config"]
        for i, qid in enumerate(batch["qids"], start=1):
            q = by_qid[qid]
            facts = None
            if config != ORACLE:
                facts = ctx.facts(q, runs[config][0][qid], ctx.cfg["evidence"], runs[config][1].get(qid))
            scores = score_question(answers[i], q["answer"], facts, gold_facts(q))
            has_gold = set(q["gold_doc_ids"]) <= set(reads[config][qid])
            details.append({"config": config, "qid": qid, "type": q["type"], "gold": q["answer"], "answer": answers[i],
                            "du_2_doan_vang": int(has_gold), **{k: round(v, 4) for k, v in scores.items()}})
    write_csv(ctx.out_dir / "cau_tra_loi.csv", details)

    configs = list(dict.fromkeys(d["config"] for d in details))
    rows = []
    for config in configs:
        for group in ("all", "bridge", "comparison"):
            sel = [d for d in details if d["config"] == config and group in ("all", d["type"])]
            row: dict[str, Any] = {"config": config, "group": group, "n": len(sel)}
            for m in ("EM", "F1", "SP-F1", "Joint-F1"):
                if m in sel[0]:
                    row[m] = round(statistics.fmean(d[m] for d in sel), 4)
            row["unknown"] = round(statistics.fmean(d["answer"].lower().rstrip(".") == "unknown" for d in sel), 4)
            row["du_2_doan_vang"] = round(statistics.fmean(d["du_2_doan_vang"] for d in sel), 4)
            rows.append(row)
    write_csv(ctx.out_dir / "tra_loi.csv", rows)
    boot = ctx.cfg["ablation"]["bootstrap"]
    for a, b in itertools.pairwise(configs):
        x, y = ([d["F1"] for d in details if d["config"] == c] for c in (a, b))
        logger.info("F1 %s -> %s: %s", a, b, paired_compare(x, y, int(boot["samples"]), int(boot["seed"])))


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["tune-evidence", "evidence", "export", "score"])
    parser.add_argument("--work-dir", default=None, help="Thư mục chứa lô prompt / câu trả lời (export, score)")
    parser.add_argument("--manifest", default=None, help="File ánh xạ lô -> cấu hình, qid (export, score)")
    parser.add_argument("--device", default=None, help="cpu | cuda cho dense (tune-evidence)")
    parser.add_argument("--config-file", default=None)
    args = parser.parse_args()
    if args.command in ("export", "score") and not (args.work_dir and args.manifest):
        parser.error(f"{args.command} cần --work-dir và --manifest")
    ctx = Context(load_config(args.config_file))
    commands = {"tune-evidence": cmd_tune_evidence, "evidence": cmd_evidence, "export": cmd_export, "score": cmd_score}
    commands[args.command](ctx, args)


if __name__ == "__main__":
    main()
