"""Replace all occurrences of old token with new."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def replace_token(parts: Sequence[str], old: str, new: str) -> list[str]:
    o = str(old).strip()
    n = str(new).strip()
    return [n if t == o else t for t in strip_tokens(parts)]
