"""Shannon entropy of softmax(scores) in bits."""

from __future__ import annotations

import math
from collections.abc import Sequence

from utils.agentic.score_softmax import score_softmax


def score_entropy(scores: Sequence[float]) -> float:
    probs = score_softmax(scores)
    if not probs:
        return 0.0
    h = 0.0
    for p in probs:
        if p > 0.0:
            h -= p * math.log2(p)
    return h
