"""True if last token equals needle."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def ends_with_token(parts: Sequence[str], token: str) -> bool:
    toks = strip_tokens(parts)
    return bool(toks) and toks[-1] == str(token).strip()
