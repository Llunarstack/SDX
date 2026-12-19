"""Pass/fail gate from a rubric score."""

from __future__ import annotations


def pass_fail(score: float, *, threshold: float = 0.7) -> bool:
    return float(score) >= float(threshold)
