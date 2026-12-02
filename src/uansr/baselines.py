"""Baselines of Section 5.3.

* Standard LLM     -- single (greedy) output, no uncertainty modelling. Its
                      implicit confidence is 1.0 ("Overconfident" in Table 3).
* Self-consistency -- majority voting over the same k samples used by UANSR.
                      Ties are broken by first occurrence in sample order.
                      Confidence is "Not modelled" in Table 3; the vote share
                      is stored in ``extra`` for the extended analysis.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import List, Optional, Sequence

from .extraction import PropositionExtractor
from .schema import Prediction, Query, Sample


def majority_answer(answers: Sequence[Optional[str]]) -> tuple[Optional[str], float]:
    """Modal parsed answer and its vote share (first occurrence wins ties)."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None, 0.0
    counts = Counter(valid)
    top = max(counts.values())
    for a in valid:  # first occurrence among the tied
        if counts[a] == top:
            return a, top / len(answers)
    return None, 0.0  # unreachable


def standard_llm(query: Query, greedy: Sample, extractor: PropositionExtractor,
                 confidence_mode: str = "implicit") -> Prediction:
    ans = extractor.extract(greedy.text, query)
    seq_prob = math.exp(greedy.logprob) if greedy.logprob is not None else None
    conf = 1.0 if confidence_mode == "implicit" else seq_prob
    return Prediction(qid=query.qid, task=query.task, method="Standard LLM", answer=ans,
                      correct=extractor.is_correct(query, ans), confidence=conf,
                      extra={"sequence_prob": seq_prob, "text": greedy.text,
                             "confidence_label": "Overconfident"})


def self_consistency(query: Query, sample_answers: List[Optional[str]],
                     extractor: PropositionExtractor) -> Prediction:
    ans, share = majority_answer(sample_answers)
    return Prediction(qid=query.qid, task=query.task, method="Self-consistency", answer=ans,
                      correct=extractor.is_correct(query, ans), confidence=None,
                      agrees_with_majority=True if ans is not None else None,
                      extra={"vote_share": share, "confidence_label": "Not modeled"})
