"""Định lượng độ bất định (Section 4.2 và Algorithm 1, dòng 5-9).

    u(p) = alpha * H(p) + beta * D(p),   w = phi(u) = 1 - u

Hỗ trợ hai nguồn entropy vì bài báo mô tả cả hai:
  * ``"sample"`` (Algorithm 1, dòng 6: "entropy H_j over sample distribution"):
    Shannon entropy của phân phối thực nghiệm của các candidate trên k
    sample, chuẩn hóa bằng ln(k) để H thuộc [0, 1].
  * ``"token"`` (Section 4.2: "entropy of the token-level probability
    distribution associated with p"): token entropy đã chuẩn hóa của
    answer span, gộp theo từng sample, rồi lấy trung bình trên các sample
    sinh ra candidate c_j.

Cách gộp theo từng sample mặc định là ``"max"``: token bất định nhất của
answer span. ``"mean"`` bị thiên lệch theo độ dài -- sau token đầu tiên (token
quyết định), các token còn lại của câu trả lời nhiều token ("New York City")
gần như tất định, nên lấy trung bình sẽ làm giảm H với câu trả lời dài bất kể
mô hình thực sự bất định đến mức nào.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.stats import entropy as _scipy_entropy

ENTROPY_SOURCES = ("sample", "token")


def normalized_entropy(probs: Sequence[float], n_outcomes: int) -> float:
    """Shannon entropy (nats) của ``probs`` chia cho ln(n_outcomes)."""
    p = np.asarray(probs, dtype=float)
    p = p[p > 0]
    if p.size == 0 or n_outcomes <= 1:
        return 0.0
    h = float(_scipy_entropy(p / p.sum()))
    return float(min(1.0, max(0.0, h / math.log(n_outcomes))))


def sample_entropy(counts: Sequence[int], k: int) -> float:
    """Entropy đã chuẩn hóa của phân phối sample thực nghiệm.

    Các sample không parse được được tính là một nhóm kết quả bổ sung để
    tổng phân phối bằng k.
    """
    counts = [c for c in counts if c > 0]
    rest = k - sum(counts)
    if rest > 0:
        counts = counts + [rest]
    return normalized_entropy(np.asarray(counts, dtype=float) / k, k)


TOKEN_AGGS = ("max", "mean", "first")


def token_entropy(per_sample_token_entropies: Iterable[Sequence[float]],
                  agg: str = "max") -> float:
    """Trung bình (trên các sample của một candidate) của token entropy đã gộp."""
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
    """D_j = 1 - f_j (Algorithm 1, dòng 7)."""
    return 1.0 - frequency


def uncertainty_score(h: float, d: float, alpha: float = 0.5, beta: float = 0.5) -> float:
    """u = alpha*H + beta*D, cắt về đoạn [0, 1] (phương trình trong Section 4.2)."""
    if alpha < 0 or beta < 0:
        raise ValueError("alpha and beta must be non-negative")
    return float(min(1.0, max(0.0, alpha * h + beta * d)))


def phi_linear(u: float) -> float:
    """Trọng số độ tin cậy phi(u) = 1 - u (đơn điệu giảm)."""
    return 1.0 - u


PHI: dict[str, Callable[[float], float]] = {"linear": phi_linear}
