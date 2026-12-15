"""Test nén postings (delta + VByte) và skip pointer theo khối [M1 – Nguyên].

Hai test gốc của khung chung nằm ở ``tests/test_compression_skip.py`` (xfail -> XPASS).
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from hmr.common.config import index_path, load_config
from hmr.index.compression import (
    BlockSkipPostings,
    DeltaVByteCodec,
    IdentityCodec,
    delta_decode,
    delta_encode,
    vbyte_decode,
    vbyte_encode,
)
from hmr.index.inverted import InvertedIndex
from hmr.index.skip import IntersectStats, SkipPostings, build_skip_table
from hmr.retrieval.bm25 import BM25Retriever
from hmr.retrieval.champion import ChampionLists, ChampionRetriever
from hmr.retrieval.tfidf import TfIdfRetriever
from hmr.retrieval.tiered import TieredIndex, TieredRetriever
from hmr.retrieval.weighting import BM25Weighting

CFG = load_config()


def _bits(data: bytes) -> str:
    return " ".join(f"{b:08b}" for b in data)


def _random_sorted(rng: random.Random, n: int, universe: int) -> list[int]:
    return sorted(rng.sample(range(universe), n))


# ------------------------------------------------------------------ delta + VByte
def test_worked_example_by_hand() -> None:
    """824 = 6·128 + 56; 214577 = 13·128² + 12·128 + 49. Bit cao = 1 chỉ ở byte cuối mỗi số."""
    doc_ids = [824, 829, 215406]
    gaps = delta_encode(doc_ids)
    assert gaps == [824, 5, 214577]
    data = vbyte_encode(gaps)
    assert _bits(data) == "00000110 10111000 10000101 00001101 00001100 10110001"
    assert delta_decode(vbyte_decode(data)) == doc_ids


@pytest.mark.parametrize(
    "value,n_bytes",
    [(0, 1), (127, 1), (128, 2), (2**14 - 1, 2), (2**14, 3), (2**21 - 1, 3), (2**21, 4), (2**32 - 1, 5)],
)
def test_vbyte_length_at_7_bit_boundaries(value: int, n_bytes: int) -> None:
    data = vbyte_encode([value])
    assert len(data) == n_bytes and vbyte_decode(data) == [value]


def test_roundtrip_random_lists() -> None:
    rng = random.Random(0)
    for universe in (200, 20_000, 2**32):  # gap toàn 1 byte / lẫn 1–2 byte / tới 5 byte
        for _ in range(100):
            n = rng.randint(0, 150)
            values = _random_sorted(rng, n, universe)
            assert delta_decode(vbyte_decode(vbyte_encode(delta_encode(values)))) == values
            shuffled = rng.sample(values, n)  # VByte không cần dãy tăng (tf, vị trí)
            assert vbyte_decode(vbyte_encode(shuffled)) == shuffled


def test_one_byte_shortcut_agrees_with_general_path() -> None:
    small = list(range(128))  # mọi số vừa 1 byte -> đi đường tắt
    assert vbyte_decode(vbyte_encode(small)) == small
    assert vbyte_decode(vbyte_encode([*small, 300])) == [*small, 300]  # thêm một số 2 byte -> đường chung


def test_empty_lists() -> None:
    assert delta_encode([]) == delta_decode([]) == vbyte_decode(b"") == []
    assert vbyte_encode([]) == b""


def test_bad_input_raises_instead_of_corrupting() -> None:
    with pytest.raises(ValueError, match="tăng ngặt"):
        delta_encode([5, 3])
    with pytest.raises(ValueError, match="tăng ngặt"):
        delta_encode([5, 5])  # doc_id lặp: postings hỏng
    with pytest.raises(ValueError, match="không âm"):
        vbyte_encode([3, -1])
    with pytest.raises(ValueError, match="cắt cụt"):
        vbyte_decode(vbyte_encode([300])[:-1])


def test_delta_shrinks_long_lists() -> None:
    """Term phổ biến: doc_id lớn tốn 3 byte/số, gap nhỏ chỉ tốn 1 byte."""
    doc_ids = list(range(50_000, 60_000, 3))
    assert len(vbyte_encode(doc_ids)) == 3 * len(doc_ids)
    assert len(vbyte_encode(delta_encode(doc_ids))) == len(doc_ids) + 2  # riêng số đầu vẫn 3 byte


# ------------------------------------------------------------------ chỉ mục nén = chỉ mục gốc
VOCAB = [f"w{i}" for i in range(40)]


def _random_index(codec: str) -> InvertedIndex:
    """400 tài liệu, phân bố term lệch; vài tài liệu dài để có vị trí ≥ 128 và tf ≥ 128."""
    rng = random.Random(7)
    weights = [1 / (i + 1) for i in range(len(VOCAB))]
    index = InvertedIndex(stem=False, remove_stopwords=False, include_title=False, codec=codec)
    for d in range(400):
        index.add_document(d, rng.choices(VOCAB, weights, k=700 if d % 50 == 0 else rng.randint(3, 40)))
    index.finalize()
    return index


@pytest.fixture(scope="module")
def plain() -> InvertedIndex:
    return _random_index(IdentityCodec.name)


@pytest.fixture(scope="module")
def packed() -> InvertedIndex:
    return _random_index(DeltaVByteCodec.name)


@pytest.fixture(scope="module")
def queries() -> list[str]:
    rng = random.Random(8)
    return [" ".join(rng.sample(VOCAB, rng.randint(1, 6))) for _ in range(40)]


def _assert_same_index(a: InvertedIndex, b: InvertedIndex, terms: list[str]) -> None:
    for t in terms:
        assert a.postings(t) == b.postings(t), t
        assert a.positional_postings(t) == b.positional_postings(t), t
        assert a.df(t) == b.df(t)


def test_compressed_index_is_identical(plain: InvertedIndex, packed: InvertedIndex) -> None:
    assert list(plain.vocabulary()) == list(packed.vocabulary())
    assert max(tf for t in VOCAB for _, tf in plain.postings(t)) >= 128  # có số cần 2 byte
    _assert_same_index(plain, packed, VOCAB)
    for d in range(0, 400, 7):
        assert plain.positions("w0", d) == packed.positions("w0", d)
    assert packed.postings("không có") == packed.positions("không có", 0) == []


def test_postings_bytes(plain: InvertedIndex, packed: InvertedIndex) -> None:
    n_postings = sum(plain.df(t) for t in VOCAB)
    n_tokens = sum(plain.doc_len(d) for d in range(plain.n_docs()))
    assert plain.postings_bytes() == (4 * n_postings, 4 * n_postings, 4 * n_tokens)
    assert all(b < a / 2 for a, b in zip(plain.postings_bytes(), packed.postings_bytes()))


def test_save_load_compressed(tmp_path: Path, plain: InvertedIndex, packed: InvertedIndex) -> None:
    packed.save(tmp_path / "packed.pkl")
    _assert_same_index(plain, InvertedIndex.load(tmp_path / "packed.pkl"), VOCAB)


def test_retrieval_is_bit_identical(plain: InvertedIndex, packed: InvertedIndex, queries: list[str]) -> None:
    """Cùng doc_id, cùng thứ tự, cùng điểm đến từng bit với mọi bộ truy xuất thưa."""

    def champion(index: InvertedIndex) -> ChampionRetriever:
        w = BM25Weighting(index, 0.9, 1.0)
        lists = ChampionLists(index, w, r_max=30, show_progress=False)
        return ChampionRetriever(index, str.split, w, lists, 30, build_skip_table(index, show_progress=False))

    for make in (lambda ix: BM25Retriever(ix, str.split, 0.9, 1.0), lambda ix: TfIdfRetriever(ix, str.split), champion):
        a, b = make(plain), make(packed)
        for q in queries:
            assert a.search(q, 50) == b.search(q, 50)


def test_config_stem_vbyte_only_changes_codec() -> None:
    assert CFG["indexes"]["stem_vbyte"] == {**CFG["indexes"]["stem"], "codec": DeltaVByteCodec.name}
    assert CFG["indexes"]["stem"]["codec"] == IdentityCodec.name
    assert CFG["retrievers"]["bm25_tuned_vbyte"]["index"] == "stem_vbyte"


# ------------------------------------------------------------------ skip pointer theo khối
@pytest.mark.parametrize("block", [1, 2, 7, 64, 10_000])
def test_block_lookup_matches_skip_postings(block: int) -> None:
    """Cùng kết quả với ``SkipPostings.lookup`` của M2 (chạy trên doc_id đã giải mã)."""
    rng = random.Random(1)
    for _ in range(60):
        ids = _random_sorted(rng, rng.randint(1, 400), 60_000)
        tfs = [rng.choice([1, 1, 1, 2, 127, 128, 20_000]) for _ in ids]  # tf nhiều byte: offset của tf phải đúng
        cands = sorted({*_random_sorted(rng, rng.randint(0, 40), 60_000), *rng.sample(ids, min(len(ids), 10))})
        sp = BlockSkipPostings(DeltaVByteCodec().encode(ids, tfs, []), block)
        assert sp.n_blocks == -(-len(ids) // block)
        assert sp.lookup(cands) == SkipPostings(ids, tfs).lookup(cands)


def test_block_lookup_decodes_only_needed_blocks() -> None:
    ids = list(range(0, 20_000, 2))
    sp = BlockSkipPostings(DeltaVByteCodec().encode(ids, [1] * len(ids), []), 100)
    stats = IntersectStats()
    assert sp.lookup([10_000, 10_001, 10_002, 19_998, 99_999], stats) == [1, 0, 1, 1, 0]
    assert sp.n_blocks == 100 and stats.skips == 98  # chỉ giải mã 2 trên 100 khối
    assert sp.skip_bytes < 0.15 * len(ids)  # phụ phí ~ 12 byte / 100 posting


def test_block_table_replaces_m2_skip_table(packed: InvertedIndex, queries: list[str]) -> None:
    """Lắp thẳng vào champion list / phân tầng của M2: kết quả trùng từng bit."""
    w = BM25Weighting(packed, 0.9, 1.0)
    block = sorted(packed.df(t) for t in VOCAB)[len(VOCAB) // 2]  # df trung vị: có cả term ngắn lẫn dài hơn khối
    decoded, blocks = build_skip_table(packed, show_progress=False), packed.block_skip_table(block)
    assert 0 < len(blocks) < len(VOCAB)  # term ngắn không chiếm chỗ trong bảng, chỉ tạo khi cần
    lists = ChampionLists(packed, w, r_max=10, show_progress=False)
    tiers = TieredIndex(packed, w, [0.3, 0.7], show_progress=False)
    champ = [ChampionRetriever(packed, str.split, w, lists, 10, table) for table in (decoded, blocks)]
    tiered = [TieredRetriever(packed, str.split, w, tiers, table) for table in (decoded, blocks)]
    for a, b in (champ, tiered):
        for q in queries:
            assert a.search(q, 20) == b.search(q, 20)


def test_block_table_validation(plain: InvertedIndex, packed: InvertedIndex) -> None:
    with pytest.raises(ValueError, match="delta_vbyte"):
        plain.block_skip_table(64)
    with pytest.raises(ValueError):
        packed.block_skip_table(0)
    with pytest.raises(KeyError):
        packed.block_skip_table(64)["không có"]


# ------------------------------------------------------------------ dữ liệu thật
@pytest.mark.data
@pytest.mark.skipif(
    not (index_path(CFG, "stem").exists() and index_path(CFG, "stem_vbyte").exists()),
    reason="Chưa chạy build_index.py --index stem stem_vbyte",
)
def test_real_compressed_index_matches_original() -> None:
    """2000 term ngẫu nhiên + 20 term dài nhất (bản đủ 192 823 term: ``index_experiments.py size``)."""
    plain, packed = (InvertedIndex.load(index_path(CFG, name)) for name in ("stem", "stem_vbyte"))
    terms = list(plain.vocabulary())
    assert terms == list(packed.vocabulary()) and plain.n_docs() == packed.n_docs()
    sample = random.Random(0).sample(terms, 2000) + sorted(terms, key=plain.df, reverse=True)[:20]
    _assert_same_index(plain, packed, sample)
    assert sum(packed.postings_bytes()) < sum(plain.postings_bytes()) / 3
