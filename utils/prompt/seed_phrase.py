"""Deterministic seed phrases for reproducible creative-council / DNA notes."""

from __future__ import annotations

import hashlib

_WORDS = (
    "amber",
    "basin",
    "cedar",
    "delta",
    "ember",
    "flint",
    "grove",
    "haven",
    "ivory",
    "jade",
    "keel",
    "lunar",
    "moss",
    "north",
    "opal",
    "prism",
    "quartz",
    "ridge",
    "sable",
    "tide",
    "umbra",
    "vale",
    "willow",
    "zenith",
)


def seed_phrase(seed: int, *, words: int = 3) -> str:
    if words < 1:
        raise ValueError("words must be >= 1")
    out: list[str] = []
    digest = hashlib.sha256(f"sdx:{seed}".encode()).digest()
    for i in range(words):
        # refresh digest chain
        digest = hashlib.sha256(digest + bytes([i])).digest()
        idx = int.from_bytes(digest[:2], "big") % len(_WORDS)
        out.append(_WORDS[idx])
    return "-".join(out)
