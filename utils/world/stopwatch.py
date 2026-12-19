"""Simple stopwatch for genesis CLI timing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Stopwatch:
    start: float = field(default_factory=time.perf_counter)
    laps: list[float] = field(default_factory=list)

    def lap(self) -> float:
        now = time.perf_counter()
        dt = now - self.start
        self.laps.append(dt)
        self.start = now
        return dt

    def total(self) -> float:
        return sum(self.laps)
