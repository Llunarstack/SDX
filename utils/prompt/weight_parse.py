"""Parse ``(phrase:1.2)`` style concept weights from prompt text."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

_WEIGHT = re.compile(r"\(([^:()]+):([+-]?\d+(?:\.\d+)?)\)")


@dataclass
class WeightedPhrase:
    text: str
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_weights(prompt: str) -> list[WeightedPhrase]:
    out: list[WeightedPhrase] = []
    for m in _WEIGHT.finditer(prompt or ""):
        out.append(WeightedPhrase(text=m.group(1).strip(), weight=float(m.group(2))))
    return out


def strip_weights(prompt: str) -> str:
    """Replace ``(phrase:w)`` with ``phrase``."""

    def repl(m: re.Match[str]) -> str:
        return m.group(1).strip()

    return _WEIGHT.sub(repl, prompt or "")
