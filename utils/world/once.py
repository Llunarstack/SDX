"""Run-once guard keyed by idempotency string (process-local)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from utils.world.idempotency import idempotency_key

T = TypeVar("T")

_SEEN: set[str] = set()


def once(key_parts: tuple, fn: Callable[[], T]) -> T | None:
    """Execute ``fn`` only the first time ``key_parts`` is seen; else return None."""
    key = idempotency_key(*key_parts)
    if key in _SEEN:
        return None
    _SEEN.add(key)
    return fn()


def clear_once() -> None:
    _SEEN.clear()
