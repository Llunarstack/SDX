"""Token-bucket rate limiter for genesis tool / API calls."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class TokenBucket:
    rate: float  # tokens per second
    capacity: float
    tokens: float = field(init=False)
    updated: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.tokens = float(self.capacity)

    def allow(self, cost: float = 1.0, *, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        elapsed = max(0.0, t - self.updated)
        self.updated = t
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
