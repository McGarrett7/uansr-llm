"""Các cấu trúc dữ liệu cốt lõi dùng chung trong toàn bộ pipeline UANSR."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Query:
    """Một query đánh giá x cùng với ground truth của nó.

    ``aliases`` ánh xạ một câu trả lời chuẩn sang các dạng bề mặt thay thế
    (ví dụ ``"refrigerator" -> ["fridge"]``). ``relation``/``subject`` được dùng
    để biểu diễn proposition ký hiệu, ví dụ ``located_in(Eiffel Tower, Paris)``.
    """

    qid: str
    task: str
    question: str
    gold: str
    distractors: List[str]
    aliases: Dict[str, List[str]] = field(default_factory=dict)
    relation: str = "answer"
    subject: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Query":
        return cls(**d)


@dataclass
class Sample:
    """Một output ngẫu nhiên S^(i) của LLM.

    ``token_entropies``: entropy đã chuẩn hóa trong [0,1] của phân phối
    next-token tại mỗi token của *answer span*.
    ``logprob``: log-probability của chuỗi answer span (nếu có).
    """

    text: str
    token_entropies: List[float] = field(default_factory=list)
    logprob: Optional[float] = None


@dataclass
class Candidate:
    """Một nhóm các proposition giống hệt nhau c_j cùng mọi tín hiệu của UANSR (f, H, D, u, w, s, Score)."""

    answer: str
    proposition: str
    count: int
    frequency: float      # f_j = count(c_j) / k
    entropy: float        # H_j
    disagreement: float   # D_j = 1 - f_j
    uncertainty: float    # u_j = alpha*H_j + beta*D_j
    confidence: float     # w_j = phi(u_j) = 1 - u_j
    semantic: float       # s_j
    score: float          # Score(c_j) = f_j * w_j + lambda * s_j
    first_index: int = 0  # vị trí xuất hiện đầu tiên (phá hòa tất định)
    filtered: bool = False  # True nếu bị loại bởi threshold tau


@dataclass
class KnowledgeItem:
    """Phần tử (p_i, v_i, u_i) của cơ sở tri thức K / K' (kèm w_i)."""

    proposition: str
    truth: int
    uncertainty: float
    confidence: float
    answer: Optional[str] = None
    score: Optional[float] = None
    derived: bool = False


@dataclass
class Prediction:
    """Output cuối cùng của một phương pháp trên một query."""

    qid: str
    task: str
    method: str
    answer: Optional[str]          # None => từ chối trả lời / không parse được
    correct: bool
    confidence: Optional[float]    # None => không mô hình hóa confidence
    uncertainty: Optional[float] = None
    agrees_with_majority: Optional[bool] = None
    extra: Dict[str, Any] = field(default_factory=dict)
