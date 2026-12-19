"""Apply a sequence of single-arg callables left-to-right."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


def pipeline(value: Any, fns: Sequence[Callable[[Any], Any]]) -> Any:
    out = value
    for fn in fns:
        out = fn(out)
    return out
