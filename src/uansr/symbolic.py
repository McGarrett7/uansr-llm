"""General uncertainty-aware inference operator K' = Infer(K, u) (Section 4.3).

Three stages:
  (i)   uncertainty-aware filtering  -- w_i = phi(u_i); hard (drop u_i > tau)
        or soft (keep, attenuate by w_i);
  (ii)  uncertainty-guided conflict resolution --
        C* = argmin_{C' subset C, consistent} sum u_i over *maximal*
        consistent subsets (restricting to maximal subsets avoids the trivial
        empty-set minimiser, matching "selects a maximally consistent subset");
  (iii) controlled uncertainty propagation -- for a rule r: p_1..p_k -> q,
        u(q) = Psi(u_1..u_k) with Psi in {max, mean, tconorm}.

Algorithm 1 (used in the experiments) is the ranking-based special case; this
module is provided for completeness and is evaluated as an ablation
("UANSR-Infer") in which candidates of one query are mutually exclusive.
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
    """Probabilistic t-conorm (probabilistic sum): 1 - prod(1 - u_i)."""
    return 1.0 - math.prod(1.0 - u for u in us) if us else 0.0


PSI: Dict[str, Callable[[Sequence[float]], float]] = {
    "max": psi_max, "mean": psi_mean, "tconorm": psi_tconorm,
}


@dataclass(frozen=True)
class Rule:
    premises: Tuple[str, ...]
    conclusion: str
    name: str = ""


# ------------------------------------------------------------ stage (i) -----
def filter_knowledge(kb: Sequence[KnowledgeItem], tau: Optional[float],
                     mode: str = "hard",
                     phi: Callable[[float], float] = lambda u: 1.0 - u) -> List[KnowledgeItem]:
    out = []
    for it in kb:
        if mode == "hard" and tau is not None and it.uncertainty > tau:
            continue
        out.append(replace(it, confidence=phi(it.uncertainty)))
    return out


# ----------------------------------------------------------- stage (ii) -----
ConflictFn = Callable[[KnowledgeItem, KnowledgeItem], bool]


def negation_conflict(a: KnowledgeItem, b: KnowledgeItem) -> bool:
    """p and not-p: same proposition, different truth value."""
    return a.proposition == b.proposition and a.truth != b.truth


def conflict_graph(kb: Sequence[KnowledgeItem], conflict: ConflictFn) -> Dict[int, Set[int]]:
    """O(m^2) pairwise consistency check."""
    g: Dict[int, Set[int]] = {i: set() for i in range(len(kb))}
    for i in range(len(kb)):
        for j in range(i + 1, len(kb)):
            if conflict(kb[i], kb[j]) or conflict(kb[j], kb[i]):
                g[i].add(j)
                g[j].add(i)
    return g


def _maximal_consistent_subsets(nodes: Set[int], g: Dict[int, Set[int]]) -> List[Set[int]]:
    """Maximal independent sets of the conflict graph (Bron-Kerbosch with pivot
    on the compatibility graph)."""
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
    """Keep conflict-free items; inside every connected conflict component choose
    the maximal consistent subset with minimal total uncertainty."""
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


# ---------------------------------------------------------- stage (iii) -----
def propagate(kb: Sequence[KnowledgeItem], rules: Iterable[Rule], psi: str = "max",
              phi: Callable[[float], float] = lambda u: 1.0 - u,
              max_iter: int = 100) -> List[KnowledgeItem]:
    """Forward chaining over Horn rules until a fixpoint. A conclusion derived
    in several ways keeps its lowest uncertainty (best derivation)."""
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


# ------------------------------------------------------------- operator -----
def infer(kb: Sequence[KnowledgeItem], tau: Optional[float] = None, mode: str = "hard",
          conflict: ConflictFn = negation_conflict, rules: Iterable[Rule] = (),
          psi: str = "max") -> List[KnowledgeItem]:
    """K' = Infer(K, u): filtering -> conflict resolution -> propagation."""
    k1 = filter_knowledge(kb, tau, mode)
    k2 = resolve_conflicts(k1, conflict)
    return propagate(k2, rules, psi)
