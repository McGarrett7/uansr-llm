"""Toán tử suy luận tổng quát có xét độ bất định K' = Infer(K, u) (Section 4.3).

Ba giai đoạn:
  (i)   lọc có xét độ bất định  -- w_i = phi(u_i); cứng (bỏ u_i > tau)
        hoặc mềm (giữ lại, làm suy giảm theo w_i);
  (ii)  giải quyết xung đột dựa trên độ bất định --
        C* = argmin_{C' subset C, consistent} sum u_i trên các tập con nhất
        quán *cực đại* (giới hạn ở tập con cực đại tránh nghiệm tầm thường là
        tập rỗng, khớp với "selects a maximally consistent subset");
  (iii) lan truyền độ bất định có kiểm soát -- với luật r: p_1..p_k -> q,
        u(q) = Psi(u_1..u_k) với Psi thuộc {max, mean, tconorm}.

Algorithm 1 (dùng trong các thí nghiệm) là trường hợp đặc biệt dựa trên xếp
hạng; module này được cung cấp cho đầy đủ và được đánh giá như một ablation
("UANSR-Infer"), trong đó các candidate của một query loại trừ lẫn nhau.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .schema import KnowledgeItem


# ---------------------------------------------------------------- Psi -------
def psi_max(us: Sequence[float]) -> float:
    return max(us) if us else 0.0


def psi_mean(us: Sequence[float]) -> float:
    return sum(us) / len(us) if us else 0.0


def psi_tconorm(us: Sequence[float]) -> float:
    """t-conorm xác suất (tổng xác suất): 1 - prod(1 - u_i)."""
    return 1.0 - math.prod(1.0 - u for u in us) if us else 0.0


PSI: Dict[str, Callable[[Sequence[float]], float]] = {
    "max": psi_max, "mean": psi_mean, "tconorm": psi_tconorm,
}


@dataclass(frozen=True)
class Rule:
    premises: Tuple[str, ...]
    conclusion: str
    name: str = ""


# --------------------------------------------------------- giai đoạn (i) -----
def filter_knowledge(kb: Sequence[KnowledgeItem], tau: Optional[float],
                     mode: str = "hard",
                     phi: Callable[[float], float] = lambda u: 1.0 - u) -> List[KnowledgeItem]:
    out = []
    for it in kb:
        if mode == "hard" and tau is not None and it.uncertainty > tau:
            continue
        out.append(replace(it, confidence=phi(it.uncertainty)))
    return out


# -------------------------------------------------------- giai đoạn (ii) -----
ConflictFn = Callable[[KnowledgeItem, KnowledgeItem], bool]


def negation_conflict(a: KnowledgeItem, b: KnowledgeItem) -> bool:
    """p và not-p: cùng proposition, khác giá trị chân lý."""
    return a.proposition == b.proposition and a.truth != b.truth


def conflict_graph(kb: Sequence[KnowledgeItem], conflict: ConflictFn) -> Dict[int, Set[int]]:
    """Kiểm tra tính nhất quán theo từng cặp, O(m^2)."""
    g: Dict[int, Set[int]] = {i: set() for i in range(len(kb))}
    for i in range(len(kb)):
        for j in range(i + 1, len(kb)):
            if conflict(kb[i], kb[j]) or conflict(kb[j], kb[i]):
                g[i].add(j)
                g[j].add(i)
    return g


def _maximal_consistent_subsets(nodes: Set[int], g: Dict[int, Set[int]]) -> List[Set[int]]:
    """Các tập độc lập cực đại của đồ thị xung đột (Bron-Kerbosch có pivot
    trên đồ thị tương thích)."""
    compat = {v: (nodes - g[v]) - {v} for v in nodes}
    out: List[Set[int]] = []

    def bk(r: Set[int], p: Set[int], x: Set[int]) -> None:
        if not p and not x:
            out.append(r)
            return
        pivot = max(p | x, key=lambda v: len(compat[v] & p))
        for v in list(p - compat[pivot]):
            bk(r | {v}, p & compat[v], x & compat[v])
            p = p - {v}
            x = x | {v}

    bk(set(), set(nodes), set())
    return out


def resolve_conflicts(kb: Sequence[KnowledgeItem], conflict: ConflictFn) -> List[KnowledgeItem]:
    """Giữ các phần tử không xung đột; trong mỗi thành phần xung đột liên thông,
    chọn tập con nhất quán cực đại có tổng độ bất định nhỏ nhất."""
    g = conflict_graph(kb, conflict)
    seen: Set[int] = set()
    keep: Set[int] = set()
    for start in range(len(kb)):
        if start in seen:
            continue
        comp, stack = set(), [start]
        while stack:
            v = stack.pop()
            if v in comp:
                continue
            comp.add(v)
            stack.extend(g[v] - comp)
        seen |= comp
        if len(comp) == 1:
            keep |= comp
            continue
        subsets = _maximal_consistent_subsets(comp, g)
        best = min(subsets, key=lambda s: (sum(kb[i].uncertainty for i in s), -len(s), sorted(s)))
        keep |= best
    return [kb[i] for i in sorted(keep)]


# ------------------------------------------------------- giai đoạn (iii) -----
def propagate(kb: Sequence[KnowledgeItem], rules: Iterable[Rule], psi: str = "max",
              phi: Callable[[float], float] = lambda u: 1.0 - u,
              max_iter: int = 100) -> List[KnowledgeItem]:
    """Suy diễn tiến (forward chaining) trên các luật Horn cho đến điểm bất động.
    Một kết luận được suy ra theo nhiều cách sẽ giữ độ bất định thấp nhất
    (phép suy diễn tốt nhất)."""
    agg = PSI[psi]
    rules = list(rules)
    facts: Dict[str, KnowledgeItem] = {it.proposition: it for it in kb if it.truth == 1}
    for _ in range(max_iter):
        changed = False
        for r in rules:
            if all(p in facts for p in r.premises):
                u = min(1.0, max(0.0, agg([facts[p].uncertainty for p in r.premises])))
                old = facts.get(r.conclusion)
                if old is None or u < old.uncertainty - 1e-12:
                    facts[r.conclusion] = KnowledgeItem(
                        proposition=r.conclusion, truth=1, uncertainty=u,
                        confidence=phi(u), derived=True)
                    changed = True
        if not changed:
            break
    negatives = [it for it in kb if it.truth != 1]
    return list(facts.values()) + negatives


# -------------------------------------------------------------- toán tử -----
def infer(kb: Sequence[KnowledgeItem], tau: Optional[float] = None, mode: str = "hard",
          conflict: ConflictFn = negation_conflict, rules: Iterable[Rule] = (),
          psi: str = "max") -> List[KnowledgeItem]:
    """K' = Infer(K, u): lọc -> giải quyết xung đột -> lan truyền."""
    k1 = filter_knowledge(kb, tau, mode)
    k2 = resolve_conflicts(k1, conflict)
    return propagate(k2, rules, psi)
