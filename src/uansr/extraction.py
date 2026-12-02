"""Proposition extraction (pipeline stage ii): S -> P.

Raw LLM text is mapped to a canonical answer (entity / concept / integer),
which is then rendered as a symbolic proposition, e.g.
``located_in(Eiffel Tower, Paris)`` or ``equals(3+2, 5)``.
Grouping "identical propositions" (Algorithm 1, line 3) = grouping equal
canonical answers.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, Optional

from .schema import Query

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

_PREFIXES = (
    "final answer", "the answer is", "answer is", "answer", "it is located in",
    "it is in", "it is", "its", "it s", "they are", "you use a", "you use an",
    "you use", "you", "in the", "in a", "in an", "in", "at the", "at", "a", "an", "the",
)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize(s: str) -> str:
    """Lower-case, strip accents and punctuation, collapse whitespace."""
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


def parse_integer(text: str) -> Optional[int]:
    """Return the last integer mentioned in ``text`` (digits or number word)."""
    m = re.findall(r"-?\d+", text.replace(",", ""))
    if m:
        return int(m[-1])
    toks = normalize(text).split()
    for tok in reversed(toks):
        if tok in _NUMBER_WORDS:
            return _NUMBER_WORDS[tok]
    return None


class AliasLexicon:
    """Maps normalised surface forms to canonical answers."""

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
        return self._map.get(key)

    @classmethod
    def from_query(cls, q: Query) -> "AliasLexicon":
        lex = cls()
        lex.add(q.gold, q.aliases.get(q.gold, []))
        for d in q.distractors:
            lex.add(d, q.aliases.get(d, []))
        return lex


class PropositionExtractor:
    """Text -> canonical answer -> proposition."""

    def __init__(self, global_lexicon: Optional[AliasLexicon] = None) -> None:
        self.global_lexicon = global_lexicon or AliasLexicon()
        self._cache: Dict[str, AliasLexicon] = {}

    def _lex(self, q: Query) -> AliasLexicon:
        if q.qid not in self._cache:
            self._cache[q.qid] = AliasLexicon.from_query(q)
        return self._cache[q.qid]

    def extract(self, text: str, q: Query) -> Optional[str]:
        """Return the canonical answer contained in ``text`` (None if unparseable)."""
        if text is None:
            return None
        first_line = text.strip().splitlines()[0] if text.strip() else ""
        if q.question and q.question in first_line:  # drop an echoed question
            first_line = first_line.replace(q.question, " ").strip()
        if q.task == "arithmetic":
            val = parse_integer(first_line)
            return None if val is None else str(val)
        norm = normalize(first_line)
        if not norm:
            return None
        lex = self._lex(q)
        candidates = [norm, strip_prefixes(norm)]
        # "Paris, France" -> "Paris"; "Washington, D.C." is matched before splitting
        if "," in first_line:
            head = normalize(first_line.split(",")[0])
            candidates += [head, strip_prefixes(head)]
        for c in candidates:
            for lx in (lex, self.global_lexicon):
                hit = lx.lookup(c)
                if hit is not None:
                    return hit
        # open-ended answer not in the lexicon: keep the normalised core phrase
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
