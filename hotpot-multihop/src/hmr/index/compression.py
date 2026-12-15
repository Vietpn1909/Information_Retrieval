"""Nén postings list [M1 – Nguyên] (IIR mục 5.3).

``InvertedIndex`` luôn lưu postings qua một ``PostingsCodec``, chọn bằng khoá ``codec`` của biến
thể chỉ mục trong config:
- ``identity``: không nén, mỗi số chiếm 4 byte trong ``array('I')`` (biến thể ``stem``);
- ``delta_vbyte``: doc_id đổi thành khoảng cách (gap), rồi cả ba dãy số mã hoá variable-byte
  (biến thể ``stem_vbyte`` trong ``config/parts/index.yaml``).

``BlockSkipPostings`` đặt skip pointer ngay trên dãy byte đã nén: muốn biết tf của vài doc_id thì
chỉ giải mã những khối có thể chứa chúng, không phải cả postings list.
"""

from __future__ import annotations

from array import array
from collections.abc import Mapping, Sequence
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from hmr.index.skip import IntersectStats

IntSeq = Sequence[int]
Decoded = tuple[IntSeq, IntSeq, IntSeq]  # (doc_ids, tfs, positions phẳng)


class PostingsCodec(Protocol):
    """Mã hoá/giải mã postings của một term."""

    name: str

    def encode(self, doc_ids: IntSeq, tfs: IntSeq, positions: IntSeq) -> Any:
        """Mã hoá; ``positions`` là vị trí phẳng, mỗi doc chiếm ``tf`` phần tử liên tiếp."""
        ...

    def decode(self, blob: Any, with_positions: bool = False) -> Decoded:
        """Giải mã; ``with_positions=False`` cho phép trả positions rỗng để nhanh hơn."""
        ...


class IdentityCodec:
    """Không nén: giữ nguyên ba mảng ``array('I')``."""

    name = "identity"

    def encode(self, doc_ids: IntSeq, tfs: IntSeq, positions: IntSeq) -> Any:
        return (array("I", doc_ids), array("I", tfs), array("I", positions))

    def decode(self, blob: Any, with_positions: bool = False) -> Decoded:
        doc_ids, tfs, positions = blob
        return doc_ids, tfs, positions if with_positions else array("I")


# ------------------------------------------------------------------ delta
def delta_encode(values: IntSeq) -> list[int]:
    """Dãy tăng ngặt -> khoảng cách (gap), số đầu giữ nguyên: [3, 7, 12] -> [3, 4, 5]."""
    gaps = [b - a for a, b in pairwise(values)]
    if gaps and min(gaps) < 1:
        raise ValueError("delta_encode cần dãy tăng ngặt")
    return [*values[:1], *gaps]


def delta_decode(gaps: IntSeq) -> list[int]:
    """Khoảng cách -> dãy gốc (cộng dồn): [3, 4, 5] -> [3, 7, 12]."""
    return list(accumulate(gaps))


# ------------------------------------------------------------------ variable-byte
_END = 0x80  # bit cao = 1: byte này là byte cuối của một số
_LOW7 = bytes(b & 0x7F for b in range(256))  # bảng tra: bỏ bit cao của từng byte
_END_BYTES = bytes(range(_END, 256))  # mọi byte có bit cao = 1


def vbyte_encode(values: IntSeq) -> bytes:
    """Variable-byte (IIR hình 5.8): mỗi byte chứa 7 bit dữ liệu, bit cao = 1 ở byte cuối của số.

    Ví dụ: 5 -> 10000101; 824 = 6·128 + 56 -> 00000110 10111000.
    """
    out = bytearray()
    for n in values:
        if n < 0:
            raise ValueError(f"VByte chỉ mã hoá số không âm, nhận {n}")
        shift = (n.bit_length() - 1) // 7 * 7  # vị trí nhóm 7 bit cao nhất
        while shift > 0:
            out.append((n >> shift) & 0x7F)
            shift -= 7
        out.append((n & 0x7F) | _END)
    return bytes(out)


def vbyte_decode(data: bytes) -> list[int]:
    """Giải mã VByte; báo lỗi nếu dãy byte bị cắt giữa một số."""
    if not data:
        return []
    if data[-1] < _END:
        raise ValueError("Dãy VByte bị cắt cụt: byte cuối không có bit kết thúc")
    if not data.translate(None, _END_BYTES):  # đường tắt: mọi số đều vừa 1 byte (vd. dãy tf)
        return list(data.translate(_LOW7))
    out: list[int] = []
    n = 0
    for byte in data:
        if byte < _END:
            n = (n << 7) | byte
        else:
            out.append((n << 7) | (byte & 0x7F))
            n = 0
    return out


class DeltaVByteCodec:
    """Delta cho doc_ids + VByte cho cả ba mảng.

    Không delta cho positions: đoạn văn ngắn nên hầu hết vị trí đã vừa 1 byte (xem docs/INDEX.md).
    """

    name = "delta_vbyte"

    def encode(self, doc_ids: IntSeq, tfs: IntSeq, positions: IntSeq) -> Any:
        return (vbyte_encode(delta_encode(doc_ids)), vbyte_encode(tfs), vbyte_encode(positions))

    def decode(self, blob: Any, with_positions: bool = False) -> Decoded:
        d, t, p = blob
        return delta_decode(vbyte_decode(d)), vbyte_decode(t), vbyte_decode(p) if with_positions else []


_CODECS: dict[str, type[IdentityCodec] | type[DeltaVByteCodec]] = {
    IdentityCodec.name: IdentityCodec,
    DeltaVByteCodec.name: DeltaVByteCodec,
}


def get_codec(name: str) -> PostingsCodec:
    """Tạo codec theo tên trong config."""
    if name not in _CODECS:
        raise KeyError(f"Codec '{name}' không tồn tại. Có: {sorted(_CODECS)}")
    return _CODECS[name]()


# ------------------------------------------------------------------ skip pointer trên postings nén
def _block_offsets(data: bytes, block: int) -> array:
    """Byte bắt đầu của số thứ 0, block, 2·block, ... trong dãy VByte, kèm độ dài cả dãy ở cuối."""
    starts = [0, *(i for i, byte in enumerate(data, start=1) if byte >= _END)]
    return array("I", [*starts[:-1:block], len(data)])


class BlockSkipPostings:
    """Postings nén của một term, kèm skip pointer theo khối (IIR mục 2.3, áp lên dãy byte).

    Dùng lại NGUYÊN dãy byte của ``DeltaVByteCodec``, chỉ thêm cho mỗi khối ``block`` posting một
    mục: (doc_id đầu khối, byte offset của khối trong dãy doc_id, trong dãy tf). ``lookup`` cùng
    chữ ký với ``hmr.index.skip.SkipPostings.lookup`` [M2] nên thay được vào ``skip_table`` của
    champion list / chỉ mục phân tầng mà không sửa các file đó.
    """

    __slots__ = ("_docs", "_tfs", "_heads", "_doc_offs", "_tf_offs")

    def __init__(self, blob: tuple[bytes, bytes, bytes], block: int) -> None:
        if block < 1:
            raise ValueError("Khối phải có ít nhất 1 posting")
        self._docs, self._tfs, _ = blob
        self._heads = array("I", delta_decode(vbyte_decode(self._docs))[::block])
        self._doc_offs = _block_offsets(self._docs, block)
        self._tf_offs = _block_offsets(self._tfs, block)

    @property
    def n_blocks(self) -> int:
        """Số khối."""
        return len(self._heads)

    @property
    def skip_bytes(self) -> int:
        """Dung lượng phần skip pointer thêm vào (byte)."""
        return sum(memoryview(a).nbytes for a in (self._heads, self._doc_offs, self._tf_offs))

    def _decode_block(self, b: int) -> tuple[list[int], list[int]]:
        """Giải mã riêng khối b; gap đầu khối được thay bằng doc_id lưu trong skip pointer."""
        gaps = vbyte_decode(self._docs[self._doc_offs[b] : self._doc_offs[b + 1]])
        gaps[0] = self._heads[b]
        return delta_decode(gaps), vbyte_decode(self._tfs[self._tf_offs[b] : self._tf_offs[b + 1]])

    def lookup(self, candidates: Sequence[int], stats: IntersectStats | None = None) -> list[int]:
        """tf của từng ứng viên (đã sắp tăng) trong postings này; 0 nếu không có.

        ``stats.comparisons`` đếm phép so sánh doc_id, ``stats.skips`` đếm số khối KHÔNG phải giải mã.
        """
        heads, last = self._heads, len(self._heads) - 1
        ids: list[int] = []
        tfs: list[int] = []
        b, loaded, j = 0, -1, 0
        comps = decoded = 0
        out: list[int] = []
        for c in candidates:
            while b < last:  # còn khối sau bắt đầu ở doc_id ≤ c thì nhảy, chưa giải mã gì
                comps += 1
                if heads[b + 1] > c:
                    break
                b += 1
            if b != loaded:
                ids, tfs = self._decode_block(b)
                loaded, j = b, 0
                decoded += 1
            while j < len(ids):
                comps += 1
                if ids[j] >= c:
                    break
                j += 1
            out.append(tfs[j] if j < len(ids) and ids[j] == c else 0)
        if stats is not None:
            stats.comparisons += comps
            stats.skips += len(heads) - decoded
        return out


class BlockSkipTable(dict[str, BlockSkipPostings]):
    """``term -> BlockSkipPostings``. Dựng sẵn cho term dài hơn một khối; term ngắn tạo khi cần."""

    def __init__(self, blobs: Mapping[str, tuple[bytes, bytes, bytes]], dfs: Mapping[str, int], block: int) -> None:
        super().__init__((t, BlockSkipPostings(blobs[t], block)) for t, df in dfs.items() if df > block)
        self._blobs = blobs
        self.block = block

    def __missing__(self, term: str) -> BlockSkipPostings:
        return BlockSkipPostings(self._blobs[term], self.block)
