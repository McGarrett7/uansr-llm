"""Interface của LLM backend (giai đoạn i của pipeline: sinh sample)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..schema import Query, Sample


class LLMBackend(ABC):
    name: str = "base"

    @abstractmethod
    def sample(self, query: Query, k: int) -> List[Sample]:
        """k output ngẫu nhiên độc lập {M(x)^(1..k)}."""

    @abstractmethod
    def greedy(self, query: Query) -> Sample:
        """Một output tất định duy nhất (baseline Standard LLM)."""
