"""Optional real-LLM backend based on HuggingFace ``transformers``.

Produces k sampled answers + one greedy answer per query and the token-level
entropy of every generated answer token (top-K renormalised distribution,
normalised by ln K -- the same convention as the simulator).
Requires: ``pip install torch transformers`` (see requirements-llm.txt).
"""
from __future__ import annotations

import math
from typing import List, Optional

from ..schema import Query, Sample
from .base import LLMBackend

PROMPTS = {
    "factual": "Answer with the name of the city only.\nQuestion: {q}\nAnswer:",
    "commonsense": "Answer with one or two words only.\nQuestion: {q}\nAnswer:",
    "arithmetic": "Answer with the number only.\nQuestion: {q}\nAnswer:",
}


class HFBackend(LLMBackend):
    name = "hf"

    def __init__(self, model_name: str, temperature: float = 0.7, top_p: float = 1.0,
                 max_new_tokens: int = 12, top_k_vocab: int = 20, seed: int = 42,
                 device: Optional[str] = None, use_chat_template: bool = True) -> None:
        import torch  # lazy imports
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.temperature, self.top_p = temperature, top_p
        self.max_new_tokens, self.top_k_vocab = max_new_tokens, top_k_vocab
        self.seed = seed
        self.use_chat_template = use_chat_template and getattr(self.tok, "chat_template", None)

    def _prompt(self, q: Query) -> str:
        text = PROMPTS[q.task].format(q=q.question)
        if self.use_chat_template:
            return self.tok.apply_chat_template([{"role": "user", "content": text}],
                                                tokenize=False, add_generation_prompt=True)
        return text

    def _entropies(self, scores, seq_ids, prompt_len: int, row: int):
        torch = self.torch
        ents, logp = [], 0.0
        gen = seq_ids[prompt_len:]
        for t, step_scores in enumerate(scores):
            if t >= len(gen):
                break
            tok_id = int(gen[t])
            if tok_id in (self.tok.eos_token_id, self.tok.pad_token_id):
                break
            logits = step_scores[row].float()
            probs_full = torch.softmax(logits, dim=-1)
            logp += math.log(max(float(probs_full[tok_id]), 1e-12))
            top = torch.topk(probs_full, self.top_k_vocab).values
            top = top / top.sum()
            h = float(-(top * torch.log(top.clamp_min(1e-12))).sum())
            ents.append(h / math.log(self.top_k_vocab))
            if "\n" in self.tok.decode([tok_id]):
                break
        return ents, logp

    def _generate(self, q: Query, k: int, do_sample: bool) -> List[Sample]:
        torch = self.torch
        torch.manual_seed(self.seed)
        enc = self.tok(self._prompt(q), return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc, do_sample=do_sample, num_return_sequences=k,
                temperature=self.temperature if do_sample else None,
                top_p=self.top_p if do_sample else None,
                max_new_tokens=self.max_new_tokens, output_scores=True,
                return_dict_in_generate=True, pad_token_id=self.tok.pad_token_id)
        plen = enc["input_ids"].shape[1]
        samples = []
        for r in range(k):
            seq = out.sequences[r]
            text = self.tok.decode(seq[plen:], skip_special_tokens=True).strip()
            ents, logp = self._entropies(out.scores, seq, plen, r)
            samples.append(Sample(text=text.split("\n")[0], token_entropies=ents, logprob=logp))
        return samples

    def sample(self, query: Query, k: int) -> List[Sample]:
        return self._generate(query, k, do_sample=True)

    def greedy(self, query: Query) -> Sample:
        return self._generate(query, 1, do_sample=False)[0]
