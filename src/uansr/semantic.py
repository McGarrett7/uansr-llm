"""Điểm nhất quán ngữ nghĩa s_j thuộc [0, 1] (Algorithm 1, dòng 10).

Bài báo định nghĩa s_j là "the alignment of each candidate with the dominant
semantic pattern in the sample set" nhưng không đưa ra công thức. Ở đây ta cài
đặt nó là độ tương đồng ngữ nghĩa trung bình giữa candidate c_j và mọi
proposition trích xuất từ các sample (sample không parse được đóng góp 0):

    s_j = (1/k) * sum_i sim(c_j, p^(i))

sim = 1 với các proposition giống hệt nhau; ngược lại dùng cosine trên
trigram ký tự đối với văn bản và 0 đối với hai số nguyên khác nhau. Hàm
tương đồng có thể thay thế (ví dụ một embedding model) qua
``SemanticScorer(sim_fn=...)``.

Các số nguyên khác nhau được cố ý *không* cho độ tương đồng một phần: kết quả
số học chỉ có đúng hoặc sai, và một điểm gần đúng (``numeric_similarity``) sẽ
thưởng cho câu trả lời nằm ở giữa các sample khác. Vì các distractor số học
được xây dựng quanh đáp án gold (gold +/- 1, gold +/- 10), điều đó sẽ làm rò
rỉ đáp án gold vào s_j. ``numeric_similarity`` chỉ được giữ lại cho các thí
nghiệm bật tùy chọn.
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
        return 0.0  # số khác nhau: không cho điểm một phần (xem docstring của module)
    return trigram_cosine(a, b)


def similarity_with_numeric_closeness(a: str, b: str) -> float:
    """Biến thể tùy chọn: độ gần tương đối cho số nguyên (rò rỉ gold, xem docstring)."""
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
