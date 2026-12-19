"""Kendall tau-a correlation (ties ignored in pairs)."""

from __future__ import annotations

from collections.abc import Sequence


def score_kendall(a: Sequence[float], b: Sequence[float]) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    n = len(aa)
    if n < 2:
        return 0.0
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = aa[i] - aa[j]
            db = bb[i] - bb[j]
            if da == 0.0 or db == 0.0:
                continue
            if da * db > 0.0:
                conc += 1
            else:
                disc += 1
    total = conc + disc
    if total == 0:
        return 0.0
    return (conc - disc) / float(total)
