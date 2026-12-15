from hmr.multihop.entities import TitleLinker
from hmr.multihop.retriever import STRATEGIES, MultiHop

DOCS = [
    {"title": "Film Alpha", "sentences": ["Film Alpha was directed by Jean Dupont."], "text": "Film Alpha was directed by Jean Dupont."},
    {"title": "Jean Dupont", "sentences": ["Jean Dupont was born in France."], "text": "Jean Dupont was born in France."},
]


class Fake:
    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return [(1, 1.0)] if "Dupont" in query else [(0, 1.0)]


def make(strategy: str, **kw) -> MultiHop:
    return MultiHop(Fake(), DOCS, TitleLinker(d["title"] for d in DOCS), strategy, strategy, **kw)


def test_bridge_entity() -> None:
    linker = TitleLinker(d["title"] for d in DOCS)
    assert linker.extract(DOCS[0]["text"], "Where was the director of Film Alpha born?", 3) == ["Jean Dupont"]


def test_all_strategies_reach_hop2() -> None:
    for strategy in STRATEGIES:
        res = make(strategy).search("Where was the director of Film Alpha born?", 5)
        assert {p.doc_id for p in res.ranked_passages} == {0, 1}


def test_stops_at_max_hops() -> None:
    assert len(make("entity", max_hops=1).search("Film Alpha", 5).hops) == 1


def test_skips_common_words_and_own_title() -> None:
    linker = TitleLinker(["Film Alpha", "Jean Dupont", "They", "After"])
    text = "Film Alpha is by Jean Dupont. They met. After that it ended."
    assert linker.extract(text, "Who directed it?", 5, "Film Alpha") == ["Jean Dupont"]


def test_stop_when_question_names_top_titles() -> None:
    # Câu hỏi nêu tên đoạn đứng đầu hop 1 -> stop_titles=1 bỏ hop 2; stop_titles=0 thì vẫn đi tiếp
    question = "Is Film Alpha a drama?"
    assert len(make("entity", stop_titles=1).search(question, 5).hops) == 1
    assert len(make("entity", stop_titles=0).search(question, 5).hops) == 2


def test_no_stop_when_title_missing_from_question() -> None:
    # Bridge: title đoạn hop 1 không có trong câu hỏi -> không dừng
    mh = make("entity", stop_titles=1)
    assert not mh.answered_by_question("Where was the director born?", [(0, 1.0)])
    assert mh.answered_by_question("Who directed Film Alpha?", [(0, 1.0)])


def test_reranker_applied_after_fusion() -> None:
    calls = []

    def reverse(question, ranking, k):
        calls.append(len(ranking))
        return list(reversed(ranking))[:k]

    res = make("entity", reranker=reverse, rerank_depth=50).search("Where was the director of Film Alpha born?", 5)
    # gộp RRF: hai đoạn hoà điểm -> [0, 1] (doc_id nhỏ trước); bộ chấm lại đảo thứ tự
    assert calls == [2]
    assert [p.doc_id for p in res.ranked_passages] == [1, 0]
    assert [p.rank for p in res.ranked_passages] == [1, 2]
