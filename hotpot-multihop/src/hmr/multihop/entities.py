"""Thực thể cầu nối: title trong corpus được nhắc trong đoạn hop 1 nhưng chưa có trong câu hỏi [M4].

Không cần model NER: kho title Wikipedia chính là từ điển thực thể.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_WORD = re.compile(r"\w+")
_PAREN = re.compile(r"\s*\([^)]*\)\s*$")
# Từ thường hay viết hoa đầu câu, trùng với title phim/bài hát
_COMMON = frozenset(
    "after also although before both born during each from have here however later many most other "
    "since some such than that their them then there these they this those through under when where "
    "which while with".split()
)


def normalize(text: str) -> str:
    """Chữ thường, chỉ giữ từ."""
    return " ".join(_WORD.findall(text.lower()))


class TitleLinker:
    """Khớp cụm từ dài nhất trong văn bản với title của corpus."""

    def __init__(self, titles: Iterable[str], max_words: int = 8, min_chars: int = 4) -> None:
        self.max_words = max_words
        self.titles: dict[str, str] = {}
        for title in titles:
            name = _PAREN.sub("", title)
            key = normalize(name)
            if len(key) >= min_chars:
                self.titles.setdefault(key, name)

    def extract(self, text: str, question: str, limit: int, own_title: str = "") -> list[str]:
        """Tối đa ``limit`` thực thể theo thứ tự xuất hiện."""
        words = _WORD.findall(text)
        seen = f" {normalize(question)} "
        own = normalize(_PAREN.sub("", own_title))
        found: list[str] = []
        i = 0
        while i < len(words) and len(found) < limit:
            step = 1
            # Tên riêng phải bắt đầu bằng chữ hoa hoặc số, tránh khớp danh từ thường
            if words[i][0].isupper() or words[i][0].isdigit():
                for n in range(min(self.max_words, len(words) - i), 0, -1):
                    key = " ".join(words[i : i + n]).lower()
                    if key in self.titles:
                        step = n
                        name = self.titles[key]
                        if key not in _COMMON and key != own and f" {key} " not in seen and name not in found:
                            found.append(name)
                        break
            i += step
        return found
