"""Trích xuất proposition (giai đoạn ii của pipeline): S -> P.

Văn bản thô của LLM được ánh xạ về một câu trả lời chuẩn (thực thể / khái niệm / số nguyên),
sau đó được biểu diễn thành một proposition ký hiệu, ví dụ
``located_in(Eiffel Tower, Paris)`` hoặc ``equals(3+2, 5)``.
Gom nhóm "các proposition giống nhau" (bước 3 của thuật toán, xem algorithm.py) = gom nhóm các câu trả lời
chuẩn bằng nhau.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Optional

from .schema import Query

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS_WORDS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALE_WORDS = {"hundred": 100, "thousand": 1000}

_PREFIXES = (
    "final answer", "the answer is", "answer is", "answer", "it is located in",
    "it is in", "it is", "its", "it s", "they are", "you use a", "you use an",
    "you use", "you", "in the", "in a", "in an", "in", "at the", "at", "a", "an", "the",
)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize(s: str) -> str:
    """Chuyển về chữ thường, bỏ dấu và dấu câu, gộp các khoảng trắng liên tiếp."""
    s = strip_accents(s).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9\-\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_prefixes(s: str) -> str:
    changed = True
    while changed and s:
        changed = False
        for p in _PREFIXES:
            if s == p:
                return ""
            if s.startswith(p + " "):
                s = s[len(p) + 1:].strip()
                changed = True
                break
    return s


def _is_number_word(tok: str) -> bool:
    return tok in _NUMBER_WORDS or tok in _TENS_WORDS or tok in _SCALE_WORDS


def _words_to_int(words: List[str]) -> Optional[int]:
    """Số viết bằng chữ tiếng Anh -> int, ví dụ ["one", "hundred", "twenty", "one"] -> 121."""
    total, current, seen = 0, 0, False
    for w in words:
        if w in _NUMBER_WORDS:
            current += _NUMBER_WORDS[w]
        elif w in _TENS_WORDS:
            current += _TENS_WORDS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w == "thousand":
            total += max(current, 1) * 1000
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


def parse_integer(text: str) -> Optional[int]:
    """Trả về số nguyên cuối cùng xuất hiện trong ``text`` (chữ số hoặc số viết bằng chữ,
    kể cả dạng ghép như "thirty-five" hay "one hundred and twenty")."""
    m = re.findall(r"(?<![\w-])-?\d+|\d+", text.replace(",", ""))
    if m:
        return int(m[-1])
    toks = normalize(text).replace("-", " ").split()
    # chuỗi số-bằng-chữ liên tiếp dài nhất ở cuối (cho phép "and" nằm bên trong chuỗi)
    end = len(toks)
    while end > 0 and not _is_number_word(toks[end - 1]):
        end -= 1
    if end == 0:
        return None
    start = end
    while start > 0 and (_is_number_word(toks[start - 1])
                         or (toks[start - 1] == "and" and start > 1 and _is_number_word(toks[start - 2]))):
        start -= 1
    return _words_to_int([t for t in toks[start:end] if t != "and"])


class AliasLexicon:
    """Ánh xạ các dạng bề mặt (surface form) đã chuẩn hoá về câu trả lời chuẩn."""

    def __init__(self) -> None:
        self._map: Dict[str, str] = {}

    def add(self, canonical: str, surfaces: Iterable[str] = ()) -> None:
        for s in [canonical, *surfaces]:
            key = normalize(s)
            if key:
                self._map.setdefault(key, canonical)
                art = strip_prefixes(key)
                if art and art != key:
                    self._map.setdefault(art, canonical)

    def lookup(self, key: str) -> Optional[str]:
        hit = self._map.get(key)
        if hit is None:  # dạng số nhiều: "barns" -> "barn", "boxes" -> "box"
            for suffix in ("es", "s"):
                if key.endswith(suffix) and len(key) > len(suffix) + 2:
                    hit = self._map.get(key[: -len(suffix)])
                    if hit is not None:
                        break
        return hit

    def search(self, text: str) -> Optional[str]:
        """Tìm một surface form bên trong ``text`` đã chuẩn hoá, khớp nguyên cụm từ.

        Lần xuất hiện sớm nhất được chọn ("Paris, not Berlin" -> Paris); trong số các
        lần xuất hiện bắt đầu cùng vị trí, cụm dài nhất được chọn ("new york city" thay vì
        "new york").
        """
        best: Optional[tuple] = None
        for key, canonical in self._map.items():
            m = re.search(rf"(?<![a-z0-9]){re.escape(key)}(?:e?s)?(?![a-z0-9])", text)
            if m:
                rank = (m.start(), -len(key))
                if best is None or rank < best[0]:
                    best = (rank, canonical)
        return best[1] if best else None

    @classmethod
    def from_query(cls, q: Query) -> "AliasLexicon":
        lex = cls()
        lex.add(q.gold, q.aliases.get(q.gold, []))
        for d in q.distractors:
            lex.add(d, q.aliases.get(d, []))
        return lex


class PropositionExtractor:
    """Văn bản -> câu trả lời chuẩn -> proposition."""

    def __init__(self, global_lexicon: Optional[AliasLexicon] = None) -> None:
        self.global_lexicon = global_lexicon or AliasLexicon()
        self._cache: Dict[str, AliasLexicon] = {}

    def _lex(self, q: Query) -> AliasLexicon:
        if q.qid not in self._cache:
            self._cache[q.qid] = AliasLexicon.from_query(q)
        return self._cache[q.qid]

    def extract(self, text: str, q: Query) -> Optional[str]:
        """Trả về câu trả lời chuẩn có trong ``text`` (None nếu không phân tích được)."""
        if text is None:
            return None
        first_line = text.strip().splitlines()[0] if text.strip() else ""
        if q.question and q.question in first_line:  # bỏ phần câu hỏi bị lặp lại
            first_line = first_line.replace(q.question, " ").strip()
        if q.task == "arithmetic":
            val = parse_integer(first_line)
            return None if val is None else str(val)
        norm = normalize(first_line)
        if not norm:
            return None
        lex = self._lex(q)
        candidates = [norm, strip_prefixes(norm)]
        # "Paris, France" -> "Paris"; "Washington, D.C." được khớp trước khi tách
        if "," in first_line:
            head = normalize(first_line.split(",")[0])
            candidates += [head, strip_prefixes(head)]
        for c in candidates:
            for lx in (lex, self.global_lexicon):
                hit = lx.lookup(c)
                if hit is not None:
                    return hit
        # câu tự do ("The city of Paris", "Paris is the answer"):
        # tìm một surface form đã biết bên trong câu
        for lx in (lex, self.global_lexicon):
            hit = lx.search(norm)
            if hit is not None:
                return hit
        # câu trả lời mở không có trong lexicon: giữ lại cụm từ lõi đã chuẩn hoá
        core = strip_prefixes(norm)
        return core or None

    @staticmethod
    def render(q: Query, answer: str) -> str:
        subj = q.subject if q.task != "commonsense" else q.qid
        return f"{q.relation}({subj}, {answer})"

    @staticmethod
    def is_correct(q: Query, answer: Optional[str]) -> bool:
        if answer is None:
            return False
        if q.task == "arithmetic":
            return answer.strip() == q.gold.strip()
        return normalize(answer) == normalize(q.gold)
