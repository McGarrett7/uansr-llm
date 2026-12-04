"""Optional real-LLM backend based on HuggingFace ``transformers``.

Produces k sampled answers + one greedy answer per query and the token-level
entropy of every generated answer token (top-K renormalised distribution,
normalised by ln K -- the same convention as the simulator).
Requires: ``pip install torch transformers`` (see requirements-llm.txt).

Details that matter for the uncertainty signals:
  * RNG: seeded per (seed, qid), so query results do not depend on run order
    and different queries do not share one random stream.
  * Entropy/log-prob are computed from the model's *raw* logits
    (``output_logits``), not from the temperature/top-p processed scores, so
    H measures the model's own distribution rather than the sampler's.
  * Only tokens of the answer span count: leading tokens of a formula such as
    "The answer is" and trailing punctuation-only tokens are dropped
    (``answer_span``).
  * Sampling uses exactly the configured temperature/top_p; ``top_k`` and
    ``repetition_penalty`` are set explicitly so that defaults shipped in a
    model's ``generation_config`` do not silently change the sampler.
"""
from __future__ import annotations

import math
import zlib
from typing import List, Optional, Sequence, Tuple

from ..extraction import normalize, strip_prefixes
from ..schema import Query, Sample
from .base import LLMBackend

PROMPTS = {
    "factual": "Answer with the name of the city only.\nQuestion: {q}\nAnswer:",
    "commonsense": "Answer with one or two words only.\nQuestion: {q}\nAnswer:",
    "arithmetic": "Answer with the number only.\nQuestion: {q}\nAnswer:",
}


def query_seed(seed: int, qid: str) -> int:
    """Deterministic per-query seed (independent of run order)."""
    return (seed * 1_000_003 + (zlib.crc32(qid.encode("utf-8")) & 0xFFFFFFFF)) % (2 ** 63)


def answer_span(token_texts: Sequence[str]) -> Tuple[int, int]:
    """[start, end) indices of the tokens that make up the answer.

    start = first token at which the text so far, after removing answer
    formulas ("the answer is", "it is in", articles, ...), is a non-empty
    prefix of the final answer core. end excludes trailing tokens that are
    only punctuation/whitespace. Falls back to the full range.
    """
    n = len(token_texts)
    full_core = strip_prefixes(normalize("".join(token_texts)))
    if n == 0 or not full_core:
        return 0, n
    start = 0
    for i in range(n):
        core = strip_prefixes(normalize("".join(token_texts[: i + 1])))
        if core and full_core.startswith(core):
            start = i
            break
    end = n
    while end > start + 1 and not normalize(token_texts[end - 1]):
        end -= 1
    return start, end


class HFBackend(LLMBackend):
    name = "hf"

    def __init__(self, model_name: str, temperature: float = 0.7, top_p: float = 1.0,
                 max_new_tokens: int = 12, top_k_vocab: int = 20, seed: int = 42,
                 device: Optional[str] = None, use_chat_template: bool = True,
                 top_k: int = 0, repetition_penalty: float = 1.0) -> None:
        import torch  # lazy imports
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.temperature, self.top_p = temperature, top_p
        self.top_k, self.repetition_penalty = top_k, repetition_penalty
        self.max_new_tokens, self.top_k_vocab = max_new_tokens, top_k_vocab
        self.seed = seed
        self.use_chat_template = use_chat_template and getattr(self.tok, "chat_template", None)

    def _prompt(self, q: Query) -> str:
        text = PROMPTS[q.task].format(q=q.question)
        if self.use_chat_template:
            return self.tok.apply_chat_template([{"role": "user", "content": text}],
                                                tokenize=False, add_generation_prompt=True)
        return text

    def _token_stats(self, steps, seq_ids, prompt_len: int, row: int):
        """Per generated token of the first line: (text, normalised top-K entropy, log p)."""
        torch = self.torch
        stop_ids = {self.tok.eos_token_id, self.tok.pad_token_id}
        texts: List[str] = []
        ents: List[float] = []
        logps: List[float] = []
        gen = seq_ids[prompt_len:]
        for t, step_logits in enumerate(steps):
            if t >= len(gen):
                break
            tok_id = int(gen[t])
            if tok_id in stop_ids:
                break
            piece = self.tok.decode([tok_id])
            if "\n" in piece:
                head = piece.split("\n")[0]
                if not head.strip():
                    break
                piece = head  # keep the part of the token before the line break
            probs_full = torch.softmax(step_logits[row].float(), dim=-1)
            top = torch.topk(probs_full, self.top_k_vocab).values
            top = top / top.sum()
            h = float(-(top * torch.log(top.clamp_min(1e-12))).sum())
            texts.append(piece)
            ents.append(h / math.log(self.top_k_vocab))
            logps.append(math.log(max(float(probs_full[tok_id]), 1e-12)))
            if "\n" in self.tok.decode([tok_id]):
                break
        return texts, ents, logps

    def _generate(self, q: Query, k: int, do_sample: bool) -> List[Sample]:
        torch = self.torch
        torch.manual_seed(query_seed(self.seed, q.qid))
        enc = self.tok(self._prompt(q), return_tensors="pt").to(self.device)
        kwargs = dict(max_new_tokens=self.max_new_tokens, num_return_sequences=k,
                      output_logits=True, output_scores=True, return_dict_in_generate=True,
                      pad_token_id=self.tok.pad_token_id,
                      repetition_penalty=self.repetition_penalty)
        if do_sample:
            kwargs.update(do_sample=True, temperature=self.temperature, top_p=self.top_p,
                          top_k=self.top_k)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = self.model.generate(**enc, **kwargs)
        steps = getattr(out, "logits", None) or out.scores  # raw logits when available
        plen = enc["input_ids"].shape[1]
        samples = []
        for r in range(k):
            seq = out.sequences[r]
            text = self.tok.decode(seq[plen:], skip_special_tokens=True).strip()
            texts, ents, logps = self._token_stats(steps, seq, plen, r)
            s, e = answer_span(texts)
            samples.append(Sample(text=text.split("\n")[0], token_entropies=ents[s:e] or ents,
                                  logprob=float(sum(logps))))
        return samples

    def sample(self, query: Query, k: int) -> List[Sample]:
        return self._generate(query, k, do_sample=True)

    def greedy(self, query: Query) -> Sample:
        return self._generate(query, 1, do_sample=False)[0]
