"""Uncertainty quantification (Section 4.2 and Algorithm 1, lines 5-9).

    u(p) = alpha * H(p) + beta * D(p),   w = phi(u) = 1 - u

Two entropy sources are supported because the paper describes both:
  * ``"sample"`` (Algorithm 1, line 6: "entropy H_j over sample distribution"):
    Shannon entropy of the empirical distribution of candidates among the k
    samples, normalised by ln(k) so that H in [0, 1].
  * ``"token"`` (Section 4.2: "entropy of the token-level probability
    distribution associated with p"): normalised token entropy of the
    answer span aggregated per sample, averaged over the samples that
    produced candidate c_j.

Per-sample aggregation defaults to ``"max"``: the most uncertain token of the
answer span. ``"mean"`` is length-biased -- after the first (decision) token
the remaining tokens of a multi-token answer ("New York City") are almost
deterministic, so averaging lowers H for long answers regardless of how
uncertain the model actually was.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.stats import entropy as _scipy_entropy

ENTROPY_SOURCES = ("sample", "token")


def normalized_entropy(probs: Sequence[float], n_outcomes: int) -> float:
    """Shannon entropy (nats) of ``probs`` divided by ln(n_outcomes)."""
    p = np.asarray(probs, dtype=float)
    p = p[p > 0]
    if p.size == 0 or n_outcomes <= 1:
        return 0.0
    h = float(_scipy_entropy(p / p.sum()))
    return float(min(1.0, max(0.0, h / math.log(n_outcomes))))


def sample_entropy(counts: Sequence[int], k: int) -> float:
    """Normalised entropy of the empirical sample distribution.

    Unparseable samples are counted as one extra outcome bucket so that the
    distribution sums to k.
    """
    counts = [c for c in counts if c > 0]
    rest = k - sum(counts)
    if rest > 0:
        counts = counts + [rest]
    return normalized_entropy(np.asarray(counts, dtype=float) / k, k)


TOKEN_AGGS = ("max", "mean", "first")


def token_entropy(per_sample_token_entropies: Iterable[Sequence[float]],
                  agg: str = "max") -> float:
    """Average (over samples of one candidate) of the aggregated token entropy."""
    if agg not in TOKEN_AGGS:
        raise ValueError(f"agg must be one of {TOKEN_AGGS}")
    vals = []
    for ents in per_sample_token_entropies:
        if not ents:
            continue
        e = np.asarray(ents, dtype=float)
        vals.append(float(e.max() if agg == "max" else e[0] if agg == "first" else e.mean()))
    return float(np.mean(vals)) if vals else 0.0


def disagreement(frequency: float) -> float:
    """D_j = 1 - f_j (Algorithm 1, line 7)."""
    return 1.0 - frequency


def uncertainty_score(h: float, d: float, alpha: float = 0.5, beta: float = 0.5) -> float:
    """u = alpha*H + beta*D, clipped to [0, 1] (Eq. in Section 4.2)."""
    if alpha < 0 or beta < 0:
        raise ValueError("alpha and beta must be non-negative")
    return float(min(1.0, max(0.0, alpha * h + beta * d)))


def phi_linear(u: float) -> float:
    """Reliability weight phi(u) = 1 - u (monotonically decreasing)."""
    return 1.0 - u


PHI: dict[str, Callable[[float], float]] = {"linear": phi_linear}
