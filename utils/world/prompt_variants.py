"""Generate light prompt variants for multi-hypothesis sampling (lexical, not LLM)."""

from __future__ import annotations

import itertools
from collections.abc import Iterable

_SWAPS: list[tuple[str, list[str]]] = [
    ("soft light", ["soft light", "diffused light", "gentle light"]),
    ("cinematic", ["cinematic", "film still", "dramatic lighting"]),
    ("detailed", ["detailed", "intricate", "highly detailed"]),
]


def expand_prompt(prompt: str, *, max_variants: int = 6) -> list[str]:
    """Return the original plus synonym expansions when tokens match."""
    base = prompt.strip()
    options: list[list[str]] = []
    for needle, alts in _SWAPS:
        if needle in base.lower():
            options.append(alts)
    if not options:
        return [base]
    variants = [base]
    for combo in itertools.product(*options):
        text = base
        lower = text.lower()
        for needle, alts in _SWAPS:
            if needle not in lower:
                continue
            # replace first occurrence case-insensitively with chosen alt
            idx = lower.find(needle)
            if idx < 0:
                continue
            # find which alt was selected for this needle group
            chosen = next((a for a in combo if a in alts), alts[0])
            text = text[:idx] + chosen + text[idx + len(needle) :]
            lower = text.lower()
        if text not in variants:
            variants.append(text)
        if len(variants) >= max_variants:
            break
    return variants[:max_variants]


def unique(seq: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out
