"""Simple generation budget guard: steps × pixels × batch cost estimate."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BudgetEstimate:
    megapixels: float
    step_mp: float
    relative_cost: float
    warn: bool

    def to_dict(self) -> dict:
        return {
            "megapixels": self.megapixels,
            "step_mp": self.step_mp,
            "relative_cost": self.relative_cost,
            "warn": self.warn,
        }


def estimate_cost(
    *,
    width: int,
    height: int,
    steps: int,
    batch: int = 1,
    warn_above: float = 50.0,
) -> BudgetEstimate:
    mp = (width * height) / 1e6
    step_mp = mp * max(1, steps) * max(1, batch)
    # Relative to 512² × 30
    baseline = (512 * 512 / 1e6) * 30
    rel = step_mp / max(1e-9, baseline)
    return BudgetEstimate(megapixels=mp, step_mp=step_mp, relative_cost=rel, warn=rel >= warn_above)
