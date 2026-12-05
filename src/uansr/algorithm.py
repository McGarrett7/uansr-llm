"""Algorithm 1 -- UANSR: Uncertainty-Aware Neuro-Symbolic Reasoning.

    1  S <- {M(x)^(1..k)}                       sinh nhiều sample
    2  P <- Extract(S)                          trích xuất proposition
    3  group identical propositions -> {c_1..c_m}
    4  for each c_j:
    5      f_j = count(c_j) / k
    6      H_j  (entropy)
    7      D_j = 1 - f_j
    8      u_j = alpha*H_j + beta*D_j
    9      w_j = 1 - u_j
   10      s_j  (độ nhất quán ngữ nghĩa)
   11      Score(c_j) = f_j * w_j + lambda * s_j
   12  c* = argmax_j Score(c_j)
   13  K' = {(c*, u*, w*)}

Tùy chọn (Section 4.3, giai đoạn "scoring and filtering" của Section 5.2):
threshold cứng ``tau`` -- các candidate có u_j > tau bị loại; nếu không còn
candidate nào, phương pháp từ chối trả lời (K' = {}). ``tau=None`` tắt việc
lọc, đúng với hành vi của Algorithm 1 như được mô tả.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from .extraction import PropositionExtractor
from .semantic import SemanticScorer
from .schema import Candidate, KnowledgeItem, Query, Sample
from .uncertainty import (ENTROPY_SOURCES, PHI, TOKEN_AGGS, disagreement, sample_entropy,
                          token_entropy, uncertainty_score)


@dataclass
class UANSRConfig:
    k: int = 5                       # số sample mỗi query (bài báo: k = 5)
    alpha: float = 0.5               # trọng số entropy (bài báo: 0.5)
    beta: float = 0.5                # trọng số bất đồng (bài báo: 0.5)
    lam: float = 0.5                 # lambda cho độ nhất quán ngữ nghĩa (KHÔNG có trong bài báo)
    entropy_source: str = "sample"   # "sample" (Alg. 1) | "token" (Sec. 4.2)
    token_entropy_agg: str = "max"   # max | mean | first ("mean" bị thiên lệch theo độ dài)
    tau: Optional[float] = None      # threshold lọc cứng; None = tắt
    phi: str = "linear"              # w = phi(u) = 1 - u

    def __post_init__(self) -> None:
        if self.entropy_source not in ENTROPY_SOURCES:
            raise ValueError(f"entropy_source must be one of {ENTROPY_SOURCES}")
        if self.token_entropy_agg not in TOKEN_AGGS:
            raise ValueError(f"token_entropy_agg must be one of {TOKEN_AGGS}")
        if self.k < 1:
            raise ValueError("k must be >= 1")


@dataclass
class UANSRResult:
    candidates: List[Candidate]
    selected: Optional[Candidate]
    knowledge_base: List[KnowledgeItem]
    sample_answers: List[Optional[str]] = field(default_factory=list)

    @property
    def answer(self) -> Optional[str]:
        return self.selected.answer if self.selected else None


class UANSR:
    def __init__(self, config: Optional[UANSRConfig] = None,
                 extractor: Optional[PropositionExtractor] = None,
                 semantic: Optional[SemanticScorer] = None) -> None:
        self.cfg = config or UANSRConfig()
        self.extractor = extractor or PropositionExtractor()
        self.semantic = semantic or SemanticScorer()
        self.phi = PHI[self.cfg.phi]

    # ---- dòng 2-11 --------------------------------------------------------
    def score_candidates(self, query: Query, samples: Sequence[Sample]) -> tuple[List[Candidate], List[Optional[str]]]:
        k = len(samples)
        if k == 0:
            return [], []
        answers = [self.extractor.extract(s.text, query) for s in samples]
        groups: "OrderedDict[str, List[int]]" = OrderedDict()
        for i, a in enumerate(answers):
            if a is not None:
                groups.setdefault(a, []).append(i)

        h_sample = sample_entropy([len(ix) for ix in groups.values()], k)
        cands: List[Candidate] = []
        for ans, idx in groups.items():
            f = len(idx) / k
            if self.cfg.entropy_source == "sample":
                h = h_sample
            else:
                h = token_entropy([samples[i].token_entropies for i in idx], self.cfg.token_entropy_agg)
            d = disagreement(f)
            u = uncertainty_score(h, d, self.cfg.alpha, self.cfg.beta)
            w = self.phi(u)
            s = self.semantic.consistency(ans, answers)
            score = f * w + self.cfg.lam * s
            cands.append(Candidate(
                answer=ans, proposition=self.extractor.render(query, ans), count=len(idx),
                frequency=f, entropy=h, disagreement=d, uncertainty=u, confidence=w,
                semantic=s, score=score, first_index=idx[0],
            ))
        return cands, answers

    # ---- dòng 12-13 -------------------------------------------------------
    def select(self, cands: List[Candidate]) -> Optional[Candidate]:
        pool = cands
        if self.cfg.tau is not None:
            for c in cands:
                c.filtered = c.uncertainty > self.cfg.tau
            pool = [c for c in cands if not c.filtered]
        if not pool:
            return None
        # argmax Score; phá hòa tất định: u thấp hơn, f cao hơn, xuất hiện lần đầu sớm hơn
        return max(pool, key=lambda c: (round(c.score, 12), -round(c.uncertainty, 12),
                                        c.frequency, -c.first_index))

    def run(self, query: Query, samples: Sequence[Sample]) -> UANSRResult:
        cands, answers = self.score_candidates(query, samples)
        best = self.select(cands)
        kb = []
        if best is not None:
            kb.append(KnowledgeItem(proposition=best.proposition, truth=1,
                                    uncertainty=best.uncertainty, confidence=best.confidence,
                                    answer=best.answer, score=best.score))
        return UANSRResult(candidates=cands, selected=best, knowledge_base=kb, sample_answers=answers)
