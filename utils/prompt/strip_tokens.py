"""Strip whitespace from tokens and drop empties."""

from __future__ import annotations

from collections.abc import Sequence


def strip_tokens(parts: Sequence[str]) -> list[str]:
    return [str(p).strip() for p in parts if str(p).strip()]
