"""Trang demo: JSON đúng định dạng trong bản kế hoạch, highlight an toàn, server trả lỗi rõ ràng."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from hmr.common.interfaces import HopTrace, RankedPassage, RetrievalResult
from hmr.common.io import write_jsonl
from hmr.common.tokenizer import tokenize
from hmr.eval.demo import DemoService, highlight
from hmr.index.inverted import InvertedIndex

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Where was the director of Film Alpha born?"
DOCS = [
    {"doc_id": 0, "title": "Film Alpha", "text": "Film Alpha was directed by Jean Dupont.", "sentences": ["Film Alpha was directed by Jean Dupont."]},
    {"doc_id": 1, "title": "Jean Dupont", "text": "Jean Dupont was born in France. <b>He</b> acts.", "sentences": ["Jean Dupont was born in France.", " <b>He</b> acts."]},
    {"doc_id": 2, "title": "Banana", "text": "Banana is a fruit.", "sentences": ["Banana is a fruit."]},
]


class FakeTwoHop:
    def search(self, question: str, k: int) -> RetrievalResult:
        ranked = [RankedPassage(d, DOCS[d]["title"], [], r, 3.0 - r) for r, d in enumerate([0, 2, 1][:k], 1)]
        hops = [HopTrace(question, [0, 2], ["Jean Dupont"]), HopTrace("Jean Dupont born", [1, 0])]
        return RetrievalResult("", ranked, hops, 12.34, "fake")


@pytest.fixture
def cfg(tmp_path: Path) -> dict[str, Any]:
    write_jsonl(tmp_path / "corpus.jsonl", DOCS)
    write_jsonl(tmp_path / "questions.jsonl", [
        {"qid": "q1", "split": "dev", "question": QUESTION, "answer": "France", "type": "bridge", "gold_doc_ids": [0, 1]},
        {"qid": "q2", "split": "train", "question": "train?", "answer": "x", "type": "bridge", "gold_doc_ids": [0, 1]},
        {"qid": "q3", "split": "dev", "question": "Câu chọn sẵn?", "answer": "x", "type": "comparison", "gold_doc_ids": [0, 2]},
    ])
    InvertedIndex.from_corpus(DOCS).save(tmp_path / "index" / "stem.pkl")
    return {
        "paths": {"corpus": str(tmp_path / "corpus.jsonl"), "questions": str(tmp_path / "questions.jsonl"), "index_dir": str(tmp_path / "index")},
        "indexes": {"stem": {}},
        "retrievers": {"a": {"type": "bm25", "index": "stem"}, "b": {"type": "multihop_x"}, "c": {"type": "bm25", "index": "chua_dung"}},
        "ablation": {"split": "dev", "systems": [{"config": "b", "label": "Hai hop", "axes": [1]}]},
        "evidence": {"top_passages": 2, "per_passage": 1, "lead": True},
        "reader": {"base_url": None, "top_k": 5},
        "demo": {"max_loaded": 1, "featured": ["q3"], "n_examples": 5, "example_seed": 1},
    }


@pytest.fixture
def service(cfg: dict[str, Any]) -> DemoService:
    svc = DemoService(cfg, builder=lambda c, name, titles: FakeTwoHop())
    return svc


def test_highlight_matches_after_stemming_and_keeps_text_intact() -> None:
    text = "He directed <b>films</b>, twice."
    segments = highlight(text, tokenize("directing a film"), tokenize)
    assert "".join(s for s, _ in segments) == text, "không được làm mất hay đổi ký tự nào"
    assert [s for s, hit in segments if hit] == ["directed", "films"]


def test_configs_skip_unavailable_and_put_ablation_first(service: DemoService) -> None:
    assert service.configs() == [{"name": "b", "label": "Hai hop", "main": True}, {"name": "a", "label": "a", "main": False}]
    assert [e["question"] for e in service.examples()] == ["Câu chọn sẵn?", QUESTION], "câu chọn sẵn đứng đầu, chỉ gợi ý câu dev"


def test_search_output_follows_project_format(service: DemoService) -> None:
    out = service.search(f"  {QUESTION} ", "b", 2)
    assert set(out) == {"answer", "ranked_passages", "trace", "known"}
    assert out["answer"] is None  # chưa cấu hình LLM
    first, second = out["ranked_passages"]
    assert (first["title"], first["rank"], first["gold"], first["sent_ids"]) == ("Film Alpha", 1, True, [0])
    assert second["gold"] is False
    trace = out["trace"]
    assert (trace["n_hops"], trace["latency_ms"], trace["config"]) == (2, 12.3, "b")
    assert trace["hops"][0]["bridge_entities"] == ["Jean Dupont"] and trace["hops"][1]["top_k"] == ["Jean Dupont", "Film Alpha"]
    assert out["known"] == {"answer": "France", "type": "bridge", "missing_gold": ["Jean Dupont"]}
    json.dumps(out)


def test_unknown_question_has_no_gold_labels(service: DemoService) -> None:
    out = service.search("banana?", "b", 3)
    assert out["known"] is None and not any(p["gold"] for p in out["ranked_passages"])


def test_only_max_loaded_systems_stay_in_memory(service: DemoService) -> None:
    service.search("x", "a", 1)
    service.search("x", "b", 1)
    assert list(service._systems) == ["b"]


@pytest.mark.parametrize(("question", "config", "k"), [("", "b", 5), ("x", "khong_co", 5), ("x", "c", 5), ("x", "b", 0), ("x", "b", 1000)])
def test_bad_input_is_rejected(service: DemoService, question: str, config: str, k: int) -> None:
    with pytest.raises((ValueError, KeyError)):
        service.search(question, config, k)


# ------------------------------------------------------------------ HTTP
@pytest.fixture
def base_url(service: DemoService) -> Iterator[str]:
    spec = importlib.util.spec_from_file_location("demo_script", ROOT / "scripts" / "demo.py")
    assert spec and spec.loader
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    page = (ROOT / "src" / "hmr" / "eval" / "demo.html").read_bytes()
    server = ThreadingHTTPServer(("127.0.0.1", 0), script.make_handler(service, page, 3))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _post(url: str, body: bytes) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body), timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_http_roundtrip(base_url: str) -> None:
    with urllib.request.urlopen(base_url, timeout=10) as r:
        assert "Truy xuất đa bước" in r.read().decode("utf-8")
    with urllib.request.urlopen(base_url + "/api/meta", timeout=10) as r:
        assert json.load(r)["k"] == 3
    status, data = _post(base_url + "/api/search", json.dumps({"question": QUESTION, "config": "b"}).encode())
    assert status == 200 and len(data["ranked_passages"]) == 3


@pytest.mark.parametrize("body", [b"khong phai json", b"{}", b"[1]", b'{"question": "x", "config": "khong_co"}'])
def test_http_bad_request_returns_400_with_message(base_url: str, body: bytes) -> None:
    status, data = _post(base_url + "/api/search", body)
    assert status == 400 and data["error"]
