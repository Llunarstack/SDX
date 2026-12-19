"""Multi-hypothesis visual reality v0: keep competing interpretations, prune early.

Stores lightweight hypothesis scores (not full images) and allocates a compute budget
fraction to each. Callers generate cheap previews / thought graphs per branch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Hypothesis:
    id: str
    description: str
    score: float = 0.5
    budget: float = 0.0
    state: dict[str, Any] = field(default_factory=dict)
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HypothesisPool:
    hypotheses: list[Hypothesis] = field(default_factory=list)
    min_budget: float = 0.05

    def add(self, h: Hypothesis) -> None:
        self.hypotheses.append(h)
        self.reallocate()

    def reallocate(self) -> None:
        active = [h for h in self.hypotheses if h.active]
        if not active:
            return
        # Softmax-ish on scores
        import math

        m = max(h.score for h in active)
        exps = [math.exp(h.score - m) for h in active]
        s = sum(exps) or 1.0
        for h, e in zip(active, exps, strict=True):
            h.budget = max(self.min_budget, e / s)
        # Renormalize to 1
        tot = sum(h.budget for h in active) or 1.0
        for h in active:
            h.budget /= tot

    def prune(self, *, keep: int = 2) -> list[Hypothesis]:
        ranked = sorted(self.hypotheses, key=lambda h: h.score, reverse=True)
        for i, h in enumerate(ranked):
            h.active = i < keep
        self.reallocate()
        return [h for h in self.hypotheses if h.active]

    def best(self) -> Hypothesis | None:
        active = [h for h in self.hypotheses if h.active]
        return max(active, key=lambda h: h.score) if active else None

    def to_dict(self) -> dict[str, Any]:
        return {"hypotheses": [h.to_dict() for h in self.hypotheses]}
