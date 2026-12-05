"""LLM backend dùng Chat Completions API tương thích OpenAI.

Hoạt động với mọi nhà cung cấp có endpoint ``POST {base_url}/chat/completions`` theo
định dạng OpenAI (DeepSeek, OpenRouter, vLLM, ...). Chỉ dùng thư viện chuẩn.

* API key: đọc từ biến môi trường có tên trong ``api_key_env``
  (mặc định ``UANSR_API_KEY``); không bao giờ lưu vào config hay kết quả.
* k sample: k request riêng biệt (không phải nhà cung cấp nào cũng hỗ trợ ``n``),
  mỗi request có ``seed`` riêng theo (seed, qid, i) -- chỉ là best effort, nhà cung
  cấp có thể bỏ qua.
* Standard LLM: một request với temperature 0.
* Token entropy: lấy từ ``logprobs`` / ``top_logprobs`` khi nhà cung cấp trả về
  (chuẩn hoá lại top-K, chia cho ln K, chỉ tính trên answer span -- cùng quy ước
  với HF backend). Nếu không có logprobs thì ``token_entropies`` rỗng và chỉ
  H dựa trên sample của Algorithm 1 là có ý nghĩa.
* Response được cache trên đĩa (``cache_dir``), nên chạy lại thực nghiệm
  không tốn phí và cho ra đúng các sample như cũ.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

from ..schema import Query, Sample
from .base import LLMBackend
from .hf_backend import PROMPTS, answer_span, query_seed

RETRY_STATUS = {408, 409, 500, 502, 503, 504}  # 429 được xử lý riêng (cooldown dùng chung)
# special token bị lọt ra như "<｜begin▁of▁sentence｜>" (gặp khi output chạm max_tokens)
SPECIAL_TOKEN_RE = re.compile(r"<[｜|][^<>]{0,64}[｜|]>")


def entropies_from_logprobs(content: List[Dict[str, Any]], top_k: int) -> tuple:
    """(token_texts, entropy đã chuẩn hoá, tổng logprob) từ ``logprobs.content`` của OpenAI."""
    texts, ents, total = [], [], 0.0
    for item in content or []:
        tok = item.get("token", "")
        if "\n" in tok:
            head = tok.split("\n")[0]
            if not head.strip():
                break
            tok = head
        total += float(item.get("logprob", 0.0))
        tops = [t["logprob"] for t in (item.get("top_logprobs") or [])][:top_k]
        if len(tops) >= 2:
            ps = [math.exp(lp) for lp in tops]
            z = sum(ps)
            h = -sum(p / z * math.log(p / z) for p in ps if p > 0)
            ents.append(h / math.log(len(ps)))
        else:
            ents.append(0.0)
        texts.append(tok)
        if "\n" in item.get("token", ""):
            break
    return texts, ents, total


class APIBackend(LLMBackend):
    name = "api"

    def __init__(self, base_url: str, model: str, temperature: float = 0.7, top_p: float = 1.0,
                 max_tokens: int = 12, top_logprobs: int = 20, logprobs: bool = True,
                 seed: int = 42, api_key_env: str = "UANSR_API_KEY",
                 cache_dir: Optional[str] = "cache/api", timeout: float = 60.0,
                 max_retries: int = 6, system_prompt: Optional[str] = None,
                 extra_body: Optional[Dict[str, Any]] = None, concurrency: int = 5,
                 max_rate_wait: float = 300.0, max_rate_retries: int = 500) -> None:
        self.concurrency = concurrency
        self.max_rate_wait, self.max_rate_retries = max_rate_wait, max_rate_retries
        self._lock = threading.Lock()
        self._cooldown_until = 0.0
        self._rate_wait = 0.0
        if not base_url or not model:
            raise ValueError("backend.base_url and backend.model are required for type 'api'")
        self.api_key = os.environ.get(api_key_env)
        if not self.api_key:
            raise RuntimeError(f"environment variable {api_key_env} is not set (API key)")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.top_p = model, temperature, top_p
        self.max_tokens, self.top_logprobs, self.logprobs = max_tokens, top_logprobs, logprobs
        self.seed, self.timeout, self.max_retries = seed, timeout, max_retries
        self.system_prompt, self.extra_body = system_prompt, dict(extra_body or {})
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    # ------------------------------------------------------------------ http
    def _wait_cooldown(self) -> None:
        while True:
            with self._lock:
                remaining = self._cooldown_until - time.time()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 5.0))

    def _on_rate_limit(self, detail: str) -> None:
        """429: tạm dừng *tất cả* các thread (giới hạn tính theo key), thời gian chờ tăng dần."""
        with self._lock:
            now = time.time()
            if self._cooldown_until > now:  # một thread khác đã lùi lại rồi
                return
            self._rate_wait = min(self.max_rate_wait, self._rate_wait * 2 if self._rate_wait else 30.0)
            self._cooldown_until = now + self._rate_wait
            print(f"[api] 429 rate limit ({detail.strip()[:80]}); pausing {self._rate_wait:.0f}s",
                  file=sys.stderr, flush=True)

    def _post(self, body: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        attempt, rate_hits = 0, 0
        while True:
            self._wait_cooldown()
            req = urllib.request.Request(self.url, data=data, method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                with self._lock:
                    self._rate_wait = 0.0  # trở lại bình thường sau một lần thành công
                return out
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:500]
                if e.code == 429:
                    rate_hits += 1
                    if rate_hits > self.max_rate_retries:
                        raise RuntimeError(f"API error 429 after {rate_hits} waits: {detail}") from None
                    self._on_rate_limit(detail)
                    continue
                if e.code not in RETRY_STATUS or attempt >= self.max_retries:
                    raise RuntimeError(f"API error {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"API unreachable: {e}") from None
            attempt += 1
            time.sleep(min(60.0, 2.0 ** attempt))

    def _cached_post(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if not self.cache_dir:
            return self._post(body)
        key = hashlib.sha256(json.dumps({"url": self.url, **body}, sort_keys=True).encode()).hexdigest()
        path = os.path.join(self.cache_dir, key[:2], key + ".json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    return json.load(fh)
            except (json.JSONDecodeError, OSError):
                pass  # file bị cắt cụt (process bị kill giữa lúc ghi): gọi lại
        out = self._post(body)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False)
        os.replace(tmp, path)  # atomic: file cache hoặc đầy đủ hoặc không tồn tại
        return out

    # --------------------------------------------------------------- backend
    def _messages(self, q: Query) -> List[Dict[str, str]]:
        msgs = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
        return msgs + [{"role": "user", "content": PROMPTS[q.task].format(q=q.question)}]

    def _one(self, q: Query, temperature: float, seed: int) -> Sample:
        body: Dict[str, Any] = {"model": self.model, "messages": self._messages(q),
                                "temperature": temperature, "max_tokens": self.max_tokens,
                                "seed": seed, **self.extra_body}
        if temperature > 0:
            body["top_p"] = self.top_p
        if self.logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = self.top_logprobs
        resp = self._cached_post(body)
        choice = resp["choices"][0]
        text = SPECIAL_TOKEN_RE.sub("", choice.get("message", {}).get("content") or "").strip()
        lp = choice.get("logprobs") or {}
        texts, ents, total = entropies_from_logprobs(lp.get("content") or [], self.top_logprobs)
        if texts:
            s, e = answer_span(texts)
            ents = ents[s:e] or ents
        return Sample(text=text.split("\n")[0] if text else "", token_entropies=ents,
                      logprob=total if texts else None)

    def sample(self, query: Query, k: int) -> List[Sample]:
        base = query_seed(self.seed, query.qid)
        seeds = [(base + i) % (2 ** 31) for i in range(k)]
        if self.concurrency <= 1:
            return [self._one(query, self.temperature, s) for s in seeds]
        with ThreadPoolExecutor(max_workers=min(self.concurrency, k)) as pool:
            return list(pool.map(lambda s: self._one(query, self.temperature, s), seeds))  # giữ nguyên thứ tự

    def greedy(self, query: Query) -> Sample:
        return self._one(query, 0.0, query_seed(self.seed, query.qid) % (2 ** 31))

    def prefetch(self, queries: Sequence[Query], k: int, workers: int = 24) -> None:
        """Gửi đồng thời mọi request của lần chạy (k sample + greedy cho mỗi query)
        để nạp cache; vòng lặp thực nghiệm sau đó đọc lại đúng các sample này từ cache.
        Kết quả không phụ thuộc vào ``workers`` (mỗi request có seed cố định)."""
        jobs = []
        for q in queries:
            base = query_seed(self.seed, q.qid)
            jobs += [(q, self.temperature, (base + i) % (2 ** 31)) for i in range(k)]
            jobs.append((q, 0.0, base % (2 ** 31)))
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for _ in pool.map(lambda j: self._one(*j), jobs):
                done += 1
                if done % 100 == 0 or done == len(jobs):
                    print(f"[api prefetch] {done}/{len(jobs)} requests", flush=True)
