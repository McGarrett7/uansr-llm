"""Semantic consistency score s_j in [0, 1] (Algorithm 1, line 10).

The paper defines s_j as "the alignment of each candidate with the dominant
semantic pattern in the sample set" without giving a formula. We implement it
as the mean semantic similarity between candidate c_j and every extracted
sample proposition (unparseable samples contribute 0):

    s_j = (1/k) * sum_i sim(c_j, p^(i))

sim = 1 for identical propositions; otherwise character-trigram cosine for
text and 0 for two different integers. The similarity function is
pluggable (e.g. an embedding model) via ``SemanticScorer(sim_fn=...)``.

Distinct integers are deliberately *not* given partial similarity: an
arithmetic result is either right or wrong, and a closeness score
(``numeric_similarity``) would reward the answer lying in the middle of the
other samples. Because the arithmetic distractors are built around the gold
answer (gold +/- 1, gold +/- 10), that would leak the gold answer into s_j.
``numeric_similarity`` is kept for opt-in experiments only.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Optional, Sequence

from .extraction import normalize


def _trigrams(s: str) -> Counter:
    s = f"  {normalize(s)} "
    return Counter(s[i:i + 3] for i in range(len(s) - 2))


def trigram_cosine(a: str, b: str) -> float:
    ta, tb = _trigrams(a), _trigrams(b)
    num = sum(ta[g] * tb[g] for g in ta.keys() & tb.keys())
    den = math.sqrt(sum(v * v for v in ta.values())) * math.sqrt(sum(v * v for v in tb.values()))
    return num / den if den else 0.0


def _as_int(s: str) -> Optional[int]:
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def numeric_similarity(a: int, b: int) -> float:
    return max(0.0, 1.0 - abs(a - b) / max(abs(a), abs(b), 1))


def default_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if _as_int(a) is not None and _as_int(b) is not None:
        return 0.0  # different numbers: no partial credit (see module docstring)
    return trigram_cosine(a, b)


def similarity_with_numeric_closeness(a: str, b: str) -> float:
    """Opt-in variant: relative closeness for integers (leaks gold, see docstring)."""
    if a == b:
        return 1.0
    ia, ib = _as_int(a), _as_int(b)
    if ia is not None and ib is not None:
        return numeric_similarity(ia, ib)
    return trigram_cosine(a, b)


class SemanticScorer:
    def __init__(self, sim_fn: Callable[[str, str], float] = default_similarity) -> None:
        self.sim_fn = sim_fn

    def consistency(self, candidate: str, sample_answers: Sequence[Optional[str]]) -> float:
        if not sample_answers:
            return 0.0
        total = sum(self.sim_fn(candidate, a) for a in sample_answers if a is not None)
        return float(min(1.0, max(0.0, total / len(sample_answers))))
