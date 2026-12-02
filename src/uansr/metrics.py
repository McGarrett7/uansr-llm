"""Evaluation metrics (Section 5.3).

The paper lists the metrics only informally; the operational definitions
used here are:

* Accuracy     -- proportion of queries whose final prediction is correct
                  (abstentions count as incorrect).
* Reliability  -- "correctness of the selected proposition": precision of the
                  propositions admitted into K' (correct / answered). It equals
                  accuracy when the method never abstains.
* Consistency  -- "agreement among sampled outputs": fraction of queries whose
                  final output agrees with the consensus (modal proposition)
                  of the k samples. Undefined ("--") for the single-output
                  Standard LLM. The raw inter-sample agreement (mean max
                  frequency) is reported separately as ``sample_agreement``.
* Calibration  -- confidence quality via w = 1 - u: mean over queries of
                  (w if correct else 1 - w), i.e. 1 - mean |correct - w|.
                  With all predictions correct it equals mean(w), which is how
                  0.95 / 0.95 / 0.872 -> 0.924 arises in Tables 2 and 4.
* ECE          -- sum_b |B_b|/n * |acc(B_b) - conf(B_b)| over B equal-width bins.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .schema import Prediction


def accuracy(preds: Sequence[Prediction]) -> float:
    return float(np.mean([p.correct for p in preds])) if preds else float("nan")


def reliability(preds: Sequence[Prediction]) -> Optional[float]:
    answered = [p for p in preds if p.answer is not None]
    return float(np.mean([p.correct for p in answered])) if answered else None


def consistency(preds: Sequence[Prediction]) -> Optional[float]:
    vals = [p.agrees_with_majority for p in preds if p.agrees_with_majority is not None]
    return float(np.mean(vals)) if vals else None


def calibration_scores(preds: Sequence[Prediction]) -> List[float]:
    return [(p.confidence if p.correct else 1.0 - p.confidence)
            for p in preds if p.confidence is not None and p.answer is not None]


def calibration(preds: Sequence[Prediction]) -> Optional[float]:
    s = calibration_scores(preds)
    return float(np.mean(s)) if s else None


def expected_calibration_error(confidences: Sequence[float], correct: Sequence[bool],
                               n_bins: int = 10) -> float:
    conf = np.asarray(confidences, dtype=float)
    acc = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin b = (edges[b], edges[b+1]]; confidence 0 goes to the first bin
    ids = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            ece += m.sum() / conf.size * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def ece(preds: Sequence[Prediction], n_bins: int = 10) -> Optional[float]:
    ps = [p for p in preds if p.confidence is not None and p.answer is not None]
    if not ps:
        return None
    return expected_calibration_error([p.confidence for p in ps], [p.correct for p in ps], n_bins)


def brier(preds: Sequence[Prediction]) -> Optional[float]:
    ps = [p for p in preds if p.confidence is not None and p.answer is not None]
    if not ps:
        return None
    return float(np.mean([(p.confidence - float(p.correct)) ** 2 for p in ps]))


def compute_all(preds: Sequence[Prediction], n_bins: int = 10) -> Dict[str, Optional[float]]:
    us = [p.uncertainty for p in preds if p.uncertainty is not None]
    ws = [p.confidence for p in preds if p.confidence is not None]
    agree = [p.extra.get("sample_agreement") for p in preds if p.extra.get("sample_agreement") is not None]
    return {
        "n": len(preds),
        "accuracy": accuracy(preds),
        "reliability": reliability(preds),
        "consistency": consistency(preds),
        "calibration": calibration(preds),
        "ece": ece(preds, n_bins),
        "brier": brier(preds),
        "mean_u": float(np.mean(us)) if us else None,
        "mean_w": float(np.mean(ws)) if ws else None,
        "abstention_rate": float(np.mean([p.answer is None for p in preds])) if preds else None,
        "sample_agreement": float(np.mean(agree)) if agree else None,
    }
