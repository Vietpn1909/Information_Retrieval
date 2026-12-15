"""Độ đo đa bước, kiểm định cặp, hiệu năng, phân loại lỗi và harness ablation (dữ liệu giả)."""

from array import array
from pathlib import Path

import pytest

from hmr.common.config import load_config
from hmr.common.interfaces import HopTrace, RankedPassage, RetrievalResult
from hmr.common.io import read_jsonl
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
)
from hmr.eval.efficiency import latency_summary, payload_bytes
from hmr.eval.errors import BRIDGE_WRONG, HOP1_MISS, HOP2_MISS, LABELS, READER_WRONG, classify
from hmr.eval.hops import HopTargets, bridge_headroom, hop_recall_at_k, hop_targets
from hmr.eval.metrics import all_gold_at_k, merge_per_query, ranked_docs
from hmr.eval.significance import paired_compare

CFG = load_config()


# ------------------------------------------------------------------ độ đo
def test_all_gold_requires_every_gold_passage() -> None:
    qrels = {"q1": {"1": 1, "2": 1}, "q2": {"5": 1, "6": 1}}
    run = {"q1": {"1": 3.0, "9": 2.0, "2": 1.0}}
    pq = all_gold_at_k(run, qrels, ["q1", "q2"], [2, 3])
    assert pq["q1"] == {"AllGold@2": 0.0, "AllGold@3": 1.0}
    assert pq["q2"] == {"AllGold@2": 0.0, "AllGold@3": 0.0}, "câu không có trong run phải tính 0"


def test_ranked_docs_keeps_file_order_on_ties() -> None:
    assert ranked_docs({"7": 1.0, "3": 2.0, "5": 1.0}) == ["3", "7", "5"]


def test_merge_per_query_joins_columns() -> None:
    assert merge_per_query({"a": {"x": 1.0}, "b": {"x": 0.0}}, {"a": {"y": 2.0}}) == {"a": {"x": 1.0, "y": 2.0}}


def test_hop_targets_and_recall() -> None:
    docs = {
        0: {"title": "Film Alpha", "text": "Film Alpha is directed by Jean Dupont."},
        1: {"title": "Jean Dupont", "text": "Jean Dupont was born in France."},
    }
    questions = [
        {"qid": "q1", "type": "bridge", "gold_doc_ids": [0, 1], "answer": "France"},
        {"qid": "q2", "type": "comparison", "gold_doc_ids": [0, 1], "answer": "yes"},
    ]
    targets = hop_targets(questions, docs)
    assert targets == {"q1": HopTargets(hop1=0, hop2=1)}
    row = hop_recall_at_k({"q1": {"0": 2.0, "1": 1.0}}, targets, [1, 2])["q1"]
    assert row == {"Hop1@1": 1.0, "Hop2@1": 0.0, "Hop1@2": 1.0, "Hop2@2": 1.0}


def test_bridge_headroom_counts_only_fixable_misses() -> None:
    docs = {
        0: {"title": "Film Alpha", "text": "Directed by Jean Dupont."},
        1: {"title": "Jean Dupont (director)", "text": "Born in France."},
        2: {"title": "Film Beta", "text": "A drama."},  # không nhắc tên đoạn hop 2
    }
    targets = {"co_the_cuu": HopTargets(0, 1), "khong_nhac_ten": HopTargets(2, 1), "truot_ca_hop1": HopTargets(0, 1), "da_co": HopTargets(0, 1)}
    run = {"co_the_cuu": {"0": 2.0}, "khong_nhac_ten": {"2": 2.0}, "truot_ca_hop1": {"9": 1.0}, "da_co": {"0": 2.0, "1": 1.0}}
    assert bridge_headroom(run, targets, docs, 10) == {"hop2_miss": 0.75, "recoverable": 0.25, "share": pytest.approx(1 / 3)}


# ------------------------------------------------------------------ kiểm định cặp
def test_paired_compare_detects_consistent_gain_and_ignores_noise() -> None:
    a = [0.0, 0.5] * 100
    better = paired_compare(a, [x + 0.1 for x in a], samples=500)
    assert better.diff == pytest.approx(0.1)
    assert better.ci_low == pytest.approx(0.1) and better.p_value < 0.01
    noise = paired_compare(a, [x + (0.1 if i % 4 < 2 else -0.1) for i, x in enumerate(a)], samples=500)
    assert noise.ci_low < 0 < noise.ci_high and noise.p_value > 0.05
    same = paired_compare(a, a, samples=100)
    assert (same.diff, same.p_value) == (0.0, 1.0)


def test_paired_compare_rejects_unpaired_input() -> None:
    with pytest.raises(ValueError):
        paired_compare([1.0], [1.0, 2.0])


# ------------------------------------------------------------------ hiệu năng
def test_latency_and_payload() -> None:
    s = latency_summary([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["latency_ms_p50"] == 3.0 and s["latency_ms_p95"] > 4.0
    blob = (array("I", [1, 2, 3]), b"abcd", {"x": [array("I", [1])]}, "bỏ qua", 7)
    assert payload_bytes(blob) == 3 * 4 + 4 + 4


# ------------------------------------------------------------------ phân loại lỗi
TARGET = HopTargets(hop1=1, hop2=2)


def test_classify_follows_pipeline_order() -> None:
    assert classify([1, 2], [2, 1, 9], TARGET) == READER_WRONG
    assert classify([1, 2], [2, 9], TARGET) == HOP1_MISS
    assert classify([1, 2], [1, 9], TARGET) == HOP2_MISS
    assert classify([1, 2], [1, 9], None) == HOP1_MISS  # comparison thiếu một thực thể
    hops = [{"bridge_entities": ["Shirley Temple"]}, {"bridge_entities": []}]
    assert classify([1, 2], [1, 9], TARGET, hops, "Shirley Temple") == HOP2_MISS
    assert classify([1, 2], [1, 9], TARGET, hops, "John Agar") == BRIDGE_WRONG
    assert classify([1, 2], [1, 9], TARGET, hops[:1], "John Agar") == HOP2_MISS  # một hop: không có bước trích
    assert {READER_WRONG, HOP1_MISS, HOP2_MISS, BRIDGE_WRONG} < set(LABELS)


# ------------------------------------------------------------------ harness
class FakeTwoHop:
    """Hệ thống hai hop giả: kiểm tra harness nhận được cấu hình của M4 mà không cần sửa."""

    def __init__(self) -> None:
        self.calls = 0

    def search(self, question: str, k: int) -> RetrievalResult:
        self.calls += 1
        passages = [RankedPassage(d, str(d), [0] if d == 1 else [], r, 10.0 - r) for r, d in enumerate([1, 9, 2][:k], 1)]
        hops = [HopTrace(question, [1, 9], ["E"]), HopTrace("E", [2])]
        return RetrievalResult("", passages, hops, 5.0, "fake")


def test_run_then_summarize(tmp_path: Path) -> None:
    questions = [
        {"qid": "q1", "question": "?", "type": "bridge"},
        {"qid": "q2", "question": "??", "type": "comparison"},
    ]
    paths = RunPaths(tmp_path, "fake")
    assert not paths.complete(2)
    system = FakeTwoHop()
    run_system(system, "fake", questions, paths, depth=3, warmup=1)
    assert system.calls == 3, "truy vấn chạy nháp không được lẫn vào kết quả"
    assert paths.complete(2) and not paths.complete(3)
    trace = next(read_jsonl(paths.trace))
    assert trace["hops"][0]["bridge_entities"] == ["E"] and trace["sent_ids"] == {"1": [0]}

    ctx = EvalContext(questions, {"q1": {"1": 1, "2": 1}, "q2": {"1": 1, "7": 1}}, {"q1": HopTargets(1, 2)},
                      {"R@10": "recall_10"}, [2, 3], [1, 3])
    rows, per_query = summarize(ctx, SystemSpec("fake", "Giả", (1,)), paths)
    assert [r["group"] for r in rows] == ["all", "bridge", "comparison"]
    assert rows[0]["R@10"] == pytest.approx(0.75) and rows[0]["AllGold@3"] == 0.5
    assert rows[1]["Hop2@1"] == 0.0 and rows[1]["Hop2@3"] == 1.0
    assert "Hop2@3" not in rows[2], "comparison không có khái niệm hop 2"
    assert rows[0]["latency_ms_p50"] == 5.0
    assert per_query["q1"]["AllGold@3"] == 1.0

    write_csv(tmp_path / "t.csv", rows)
    assert read_csv(tmp_path / "t.csv")[2]["group"] == "comparison"


def test_markdown_table_marks_missing_cells() -> None:
    assert markdown_table([{"a": 1}], {"a": "A", "b": "B"}).splitlines()[-1] == "| 1 | – |"


# ------------------------------------------------------------------ cấu hình thật
def test_configured_systems_are_consistent() -> None:
    specs = load_systems(CFG)
    assert {1, 3} <= {a for s in specs for a in s.axes}
    for s in specs:
        assert is_available(CFG, s.config) or s.owner, f"{s.config}: thiếu cấu hình thì phải ghi rõ chờ ai (owner)"
    names = {s.config for s in specs}
    for pair in CFG["ablation"].get("extra_pairs") or []:
        assert len(pair) == 2 and set(pair) <= names, f"extra_pairs {pair}: phải là [trước, sau] trong ablation.systems"


def test_efficiency_variants_differ_only_in_pruning() -> None:
    base = CFG["retrievers"]["bm25_tuned"]
    for name in ("bm25_champion_r100", "bm25_champion_noskip", "bm25_champion_skip8", "bm25_tuned_vbyte"):
        rcfg = CFG["retrievers"][name]
        assert (rcfg["type"], rcfg["k1"], rcfg["b"]) == (base["type"], base["k1"], base["b"]), name


def test_unknown_vs_is_rejected() -> None:
    bad = {"ablation": {"systems": [{"config": "a", "label": "A", "axes": [1], "vs": "khong_co"}]}}
    with pytest.raises(ValueError, match="khong_co"):
        load_systems(bad)
