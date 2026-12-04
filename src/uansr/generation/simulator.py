"""Seeded LLM simulator (Section 5.2: "GPU: optional (not required for
lightweight simulation)"; "we fix the random seed during sample simulation").

Generative model per query x (deterministic given (seed, qid)):
  * a latent answer distribution pi over {gold} U distractors
      - scenario "stochastic": pi_gold ~ Beta(a, b) (task profile), the rest
        is split over distractors ~ Dirichlet(conc) (first distractor is the
        primary confusable alternative);
      - scenario "pattern": the k samples follow a fixed count pattern such
        as [4, 1] (4 x gold, 1 x first distractor) -- this reproduces the
        sample compositions reported in Table 2 of the paper;
  * temperature T: sampling distribution pi_T ~ pi^(1/T);
  * k samples ~ Categorical(pi_T);
  * single "greedy" output (Standard LLM baseline), ``greedy_mode``:
      - "sample" (default for "stochastic"): one draw from pi^(1/T_g) with a
        low T_g (``greedy_temperature``, default 0.3) on its own RNG stream.
        A single deterministic decode inherits the model's per-query errors;
        it does not get to read the latent distribution.
      - "oracle": argmax pi. NOT a fair baseline: the k samples only see pi
        through k noisy draws while this output reads pi directly, so
        majority voting / UANSR can never beat it in expectation.
      - "gold" (default for "pattern"): always the gold answer, as in the
        paper's Table 3 setting (every method is then correct by construction);
  * token-level entropies of the answer span: the decision token carries the
    top-K distribution (pi_T over candidates + leak epsilon over the other
    K - |C| vocabulary slots), the remaining answer tokens are near
    deterministic; each entropy is normalised by ln(K);
  * surface realisation with templates/aliases/number words to exercise
    proposition extraction.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import entropy as _entropy

from ..schema import Query, Sample
from .base import LLMBackend

_NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
              "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
              "seventeen", "eighteen", "nineteen", "twenty"]

_TEMPLATES = {
    "factual": ["{a}", "{a}.", "It is in {a}.", "The answer is {a}."],
    "commonsense": ["{a}", "{a}.", "In the {a}.", "The answer is {a}."],
    "arithmetic": ["{a}", "{a}.", "The answer is {a}.", "{q} {a}"],
}


@dataclass
class TaskProfile:
    beta_a: float = 8.0          # pi_gold ~ Beta(beta_a, beta_b)
    beta_b: float = 2.0
    primary_conc: float = 3.0    # Dirichlet concentration of the first distractor
    other_conc: float = 1.0
    pattern: Optional[List[int]] = None   # e.g. [4, 1]; used in "pattern" scenario


DEFAULT_PROFILES: Dict[str, TaskProfile] = {
    "factual": TaskProfile(8.0, 2.0, 3.0, 1.0, [4, 1]),
    "commonsense": TaskProfile(8.0, 2.0, 4.0, 1.0, [4, 1]),
    "arithmetic": TaskProfile(6.0, 4.0, 3.0, 1.0, [3, 2]),
}


def stable_hash(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


@dataclass
class SimulatorConfig:
    seed: int = 42
    scenario: str = "pattern"          # "pattern" | "stochastic"
    temperature: float = 1.0
    top_k_vocab: int = 20               # K used for token entropy normalisation
    leak: float = 0.02                  # mass on non-candidate tokens at decision token
    surface_variation: bool = True
    profiles: Dict[str, TaskProfile] = field(default_factory=lambda: dict(DEFAULT_PROFILES))
    greedy_mode: Optional[str] = None   # "sample" | "oracle" | "gold"; None = scenario default
    greedy_temperature: float = 0.3     # T_g for greedy_mode = "sample"


GREEDY_MODES = ("sample", "oracle", "gold")


class SimulatedLLM(LLMBackend):
    name = "simulator"

    def __init__(self, cfg: Optional[SimulatorConfig] = None) -> None:
        self.cfg = cfg or SimulatorConfig()
        if self.cfg.scenario not in ("pattern", "stochastic"):
            raise ValueError("scenario must be 'pattern' or 'stochastic'")
        if self.cfg.greedy_mode is None:
            self.cfg.greedy_mode = "gold" if self.cfg.scenario == "pattern" else "sample"
        if self.cfg.greedy_mode not in GREEDY_MODES:
            raise ValueError(f"greedy_mode must be one of {GREEDY_MODES}")
        self._dist_cache: Dict[str, Tuple[List[str], np.ndarray]] = {}
        self._k = 5  # last k used by sample(); greedy() uses the same latent distribution

    # ------------------------------------------------------------------ utils
    def _rng(self, qid: str, stream: int) -> np.random.Generator:
        return np.random.default_rng([self.cfg.seed, stable_hash(qid), stream])

    def answer_distribution(self, q: Query, k: int = 5) -> Tuple[List[str], np.ndarray]:
        """Latent distribution pi over candidate answers (gold first)."""
        key = f"{q.qid}|{k}"
        if key in self._dist_cache:
            return self._dist_cache[key]
        prof = self.cfg.profiles[q.task]
        answers = [q.gold] + list(q.distractors)
        if self.cfg.scenario == "pattern":
            pat = list(prof.pattern or [k])
            if sum(pat) != k:
                raise ValueError(f"pattern {pat} must sum to k={k}")
            if len(pat) > len(answers):
                raise ValueError(f"pattern {pat} needs more distractors for {q.qid}")
            pi = np.zeros(len(answers))
            pi[: len(pat)] = np.asarray(pat, dtype=float) / k
        else:
            rng = self._rng(q.qid, 0)
            g = rng.beta(prof.beta_a, prof.beta_b)
            conc = np.full(len(answers) - 1, prof.other_conc)
            conc[0] = prof.primary_conc
            rest = rng.dirichlet(conc) * (1.0 - g)
            pi = np.concatenate([[g], rest])
        self._dist_cache[key] = (answers, pi)
        return answers, pi

    def _tempered(self, pi: np.ndarray, t: Optional[float] = None) -> np.ndarray:
        t = self.cfg.temperature if t is None else t
        if t <= 0:
            out = np.zeros_like(pi)
            out[int(np.argmax(pi))] = 1.0
            return out
        with np.errstate(divide="ignore"):
            logits = np.where(pi > 0, np.log(pi) / t, -np.inf)
        logits -= logits.max()
        p = np.exp(logits)
        return p / p.sum()

    def _decision_token_entropy(self, pi_t: np.ndarray, rng: np.random.Generator) -> float:
        kv = self.cfg.top_k_vocab
        cand = pi_t[pi_t > 0]
        n_other = max(1, kv - cand.size)
        leak = rng.dirichlet(np.ones(n_other)) * self.cfg.leak
        dist = np.concatenate([cand * (1.0 - self.cfg.leak), leak])
        return float(_entropy(dist) / math.log(kv))

    def _token_entropies(self, answer: str, pi_t: np.ndarray, rng: np.random.Generator) -> List[float]:
        n_tok = max(1, len(answer.split()))
        first = self._decision_token_entropy(pi_t, rng)
        rest = list(rng.beta(1.0, 40.0, size=n_tok - 1))  # near-deterministic continuation
        return [first] + [float(x) for x in rest]

    def _surface(self, q: Query, answer: str, rng: np.random.Generator) -> str:
        if not self.cfg.surface_variation:
            return answer
        form = answer
        if q.task == "arithmetic":
            v = int(answer)
            if 0 <= v <= 20 and rng.random() < 0.1:
                form = _NUM_WORDS[v]
        else:
            alts = q.aliases.get(answer, [])
            if alts and rng.random() < 0.3:
                form = alts[int(rng.integers(len(alts)))]
            if rng.random() < 0.15:
                form = form.lower()
        tpl = _TEMPLATES[q.task][int(rng.integers(len(_TEMPLATES[q.task])))]
        return tpl.format(a=form, q=q.question)

    # ---------------------------------------------------------------- backend
    def sample(self, query: Query, k: int) -> List[Sample]:
        self._k = k
        answers, pi = self.answer_distribution(query, k)
        pi_t = self._tempered(pi) if self.cfg.scenario == "stochastic" else pi
        rng = self._rng(query.qid, 1)
        if self.cfg.scenario == "pattern":
            idx = np.concatenate([np.full(int(round(p * k)), i) for i, p in enumerate(pi) if p > 0])
            rng.shuffle(idx)
        else:
            idx = rng.choice(len(answers), size=k, p=pi_t)
        out = []
        for i in idx:
            a = answers[int(i)]
            out.append(Sample(text=self._surface(query, a, rng),
                              token_entropies=self._token_entropies(a, pi_t, rng),
                              logprob=float(np.log(pi_t[int(i)]))))
        return out

    def greedy(self, query: Query) -> Sample:
        answers, pi = self.answer_distribution(query, self._k)
        rng = self._rng(query.qid, 2)
        mode = self.cfg.greedy_mode
        if mode == "gold":
            i, pi_g = 0, pi  # paper setting: the single-output baseline returns the true answer
        elif mode == "oracle":
            i, pi_g = int(np.argmax(pi)), pi
        else:  # "sample"
            pi_g = self._tempered(pi, self.cfg.greedy_temperature)
            i = int(rng.choice(len(answers), p=pi_g))
        return Sample(text=answers[i],
                      token_entropies=self._token_entropies(answers[i], pi_g, rng),
                      logprob=float(np.log(max(pi_g[i], 1e-12))))


def make_simulator(seed: int, scenario: str, temperature: float = 1.0,
                   top_k_vocab: int = 20, profiles: Optional[Dict[str, dict]] = None,
                   surface_variation: bool = True, greedy_mode: Optional[str] = None,
                   greedy_temperature: float = 0.3) -> SimulatedLLM:
    prof = dict(DEFAULT_PROFILES)
    for task, p in (profiles or {}).items():
        base = prof.get(task, TaskProfile())
        prof[task] = TaskProfile(**{**base.__dict__, **p})
    return SimulatedLLM(SimulatorConfig(seed=seed, scenario=scenario, temperature=temperature,
                                        top_k_vocab=top_k_vocab, profiles=prof,
                                        surface_variation=surface_variation,
                                        greedy_mode=greedy_mode,
                                        greedy_temperature=greedy_temperature))
