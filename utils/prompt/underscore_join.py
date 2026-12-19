"""Alias for snake_join."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.snake_join import snake_join


def underscore_join(parts: Sequence[str]) -> str:
    return snake_join(parts)
