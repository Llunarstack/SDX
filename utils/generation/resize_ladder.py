"""Resolution ladder for progressive / LOD generation plans."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LadderStep:
    width: int
    height: int
    scale: float


def build_ladder(
    width: int,
    height: int,
    *,
    min_side: int = 64,
    factor: float = 0.5,
) -> list[LadderStep]:
    """Coarse→fine sizes ending at target ``width``×``height``."""
    steps: list[LadderStep] = []
    w, h = width, height
    chain: list[tuple[int, int]] = [(w, h)]
    while min(w, h) > min_side:
        w = max(min_side, int(w * factor))
        h = max(min_side, int(h * factor))
        # snap even
        w -= w % 2
        h -= h % 2
        if (w, h) == chain[-1]:
            break
        chain.append((w, h))
    chain.reverse()
    for cw, ch in chain:
        steps.append(LadderStep(width=cw, height=ch, scale=cw / float(width)))
    return steps
