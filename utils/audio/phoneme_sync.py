"""Phoneme-level sync scaffold: map text → crude timing grid for lips / subtitles.

Not a real G2P model — character-duration heuristic for wiring tests until a phoneme model ships.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class PhonemeEvent:
    symbol: str
    start_s: float
    end_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def rough_align(text: str, *, duration_s: float | None = None, cps: float = 12.0) -> list[PhonemeEvent]:
    """Split into characters as fake phones with constant rate ``cps`` (chars/sec)."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return []
    if duration_s is None:
        duration_s = max(0.3, len(chars) / max(1e-6, cps))
    step = duration_s / len(chars)
    out: list[PhonemeEvent] = []
    t = 0.0
    for ch in chars:
        out.append(PhonemeEvent(symbol=ch.lower(), start_s=t, end_s=t + step))
        t += step
    return out
