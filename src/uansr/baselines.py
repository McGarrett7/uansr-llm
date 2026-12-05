"""Các baseline của Section 5.3.

* Standard LLM     -- một output duy nhất (greedy), không mô hình hóa độ bất định.
                      Confidence ngầm định của nó là 1.0 ("Overconfident" trong Table 3).
* Self-consistency -- bỏ phiếu đa số trên cùng k sample mà UANSR sử dụng.
                      Trường hợp hòa được phá bằng lần xuất hiện đầu tiên theo thứ tự sample.
                      Confidence là "Not modelled" trong Table 3; tỷ lệ phiếu
                      được lưu trong ``extra`` cho phân tích mở rộng.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import List, Optional, Sequence

from .extraction import PropositionExtractor
from .schema import Prediction, Query, Sample


def majority_answer(answers: Sequence[Optional[str]]) -> tuple[Optional[str], float]:
    """Câu trả lời (đã parse) xuất hiện nhiều nhất và tỷ lệ phiếu của nó (khi hòa, lần xuất hiện đầu tiên thắng)."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None, 0.0
    counts = Counter(valid)
    top = max(counts.values())
    for a in valid:  # lần xuất hiện đầu tiên trong số các câu trả lời hòa
        if counts[a] == top:
            return a, top / len(answers)
    return None, 0.0  # không bao giờ tới được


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
