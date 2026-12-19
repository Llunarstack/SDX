"""Linear-interpolated percentile of an iterable of floats."""

from __future__ import annotations

from collections.abc import Iterable


def percentile(values: Iterable[float], q: float) -> float:
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be in [0, 100]")
    vals = sorted(float(v) for v in values)
    if not vals:
        raise ValueError("percentile() arg is an empty sequence")
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac
