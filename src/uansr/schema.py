"""Core data structures shared across the UANSR pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Query:
    """One evaluation query x with its ground truth.

    ``aliases`` maps a canonical answer to alternative surface forms
    (e.g. ``"refrigerator" -> ["fridge"]``). ``relation``/``subject`` are used
    to render the symbolic proposition, e.g. ``located_in(Eiffel Tower, Paris)``.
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
    """One stochastic LLM output S^(i).

    ``token_entropies``: normalised entropy in [0,1] of the next-token
    distribution at every token of the *answer span*.
    ``logprob``: sequence log-probability of the answer span (if available).
    """

    text: str
    token_entropies: List[float] = field(default_factory=list)
    logprob: Optional[float] = None


@dataclass
class Candidate:
    """A group of identical propositions c_j and all signals of Algorithm 1."""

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
    first_index: int = 0  # position of first occurrence (deterministic tie-break)
    filtered: bool = False  # True if removed by threshold tau


@dataclass
class KnowledgeItem:
    """Element (p_i, v_i, u_i) of the knowledge base K / K' (plus w_i)."""

    proposition: str
    truth: int
    uncertainty: float
    confidence: float
    answer: Optional[str] = None
    score: Optional[float] = None
    derived: bool = False


@dataclass
class Prediction:
    """Final output of one method on one query."""

    qid: str
    task: str
    method: str
    answer: Optional[str]          # None => abstained / unparseable
    correct: bool
    confidence: Optional[float]    # None => confidence not modelled
    uncertainty: Optional[float] = None
    agrees_with_majority: Optional[bool] = None
    extra: Dict[str, Any] = field(default_factory=dict)
