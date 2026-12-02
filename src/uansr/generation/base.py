"""LLM backend interface (pipeline stage i: sample generation)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..schema import Query, Sample


class LLMBackend(ABC):
    name: str = "base"

    @abstractmethod
    def sample(self, query: Query, k: int) -> List[Sample]:
        """k independent stochastic outputs {M(x)^(1..k)}."""

    @abstractmethod
    def greedy(self, query: Query) -> Sample:
        """Single deterministic output (Standard LLM baseline)."""
