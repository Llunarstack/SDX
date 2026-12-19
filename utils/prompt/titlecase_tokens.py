"""Title-case each token."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def titlecase_tokens(parts: Sequence[str]) -> list[str]:
    return [t.title() for t in strip_tokens(parts)]
