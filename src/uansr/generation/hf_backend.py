"""Backend LLM thật (tuỳ chọn) dựa trên HuggingFace ``transformers``.

Sinh k câu trả lời được sample + một câu trả lời greedy cho mỗi query, cùng với
entropy mức token của từng token trong câu trả lời được sinh (phân phối top-K
được chuẩn hoá lại, chia cho ln K -- cùng quy ước với simulator).
Yêu cầu: ``pip install torch transformers`` (xem requirements-llm.txt).

Các chi tiết quan trọng đối với tín hiệu uncertainty:
  * RNG: seed theo (seed, qid), nên kết quả của query không phụ thuộc thứ tự chạy
    và các query khác nhau không dùng chung một luồng ngẫu nhiên.
  * Entropy/log-prob được tính từ logits *thô* của model
    (``output_logits``), không phải từ score đã qua xử lý temperature/top-p, nên
    H đo phân phối của chính model chứ không phải của sampler.
  * Chỉ tính các token thuộc answer span: các token mở đầu của câu khuôn mẫu như
    "The answer is" và các token cuối chỉ chứa dấu câu bị loại bỏ
    (``answer_span``).
  * Sampling dùng đúng temperature/top_p đã cấu hình; ``top_k`` và
    ``repetition_penalty`` được đặt tường minh để các giá trị mặc định đi kèm
    ``generation_config`` của model không âm thầm thay đổi sampler.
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
    """Seed tất định cho từng query (không phụ thuộc thứ tự chạy)."""
    return (seed * 1_000_003 + (zlib.crc32(qid.encode("utf-8")) & 0xFFFFFFFF)) % (2 ** 63)


def answer_span(token_texts: Sequence[str]) -> Tuple[int, int]:
    """Chỉ số [start, end) của các token tạo thành câu trả lời.

    start = token đầu tiên mà tại đó phần văn bản tính đến token này, sau khi bỏ các
    câu khuôn mẫu ("the answer is", "it is in", mạo từ, ...), là một prefix khác rỗng
    của phần lõi câu trả lời cuối cùng. end loại trừ các token cuối chỉ gồm
    dấu câu/khoảng trắng. Nếu không xác định được thì dùng toàn bộ khoảng.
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
        import torch  # import trễ (lazy)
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
        """Với mỗi token được sinh ở dòng đầu tiên: (text, top-K entropy đã chuẩn hoá, log p)."""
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
                piece = head  # giữ phần của token nằm trước dấu xuống dòng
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
        steps = getattr(out, "logits", None) or out.scores  # dùng logits thô nếu có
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
