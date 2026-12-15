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
