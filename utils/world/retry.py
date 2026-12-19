"""Tiny retry helper for flaky tool adapters (Blender/Photopea bridges)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def retry(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    delay_s: float = 0.01,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    last: BaseException | None = None
    for i in range(max(1, attempts)):
        try:
            return fn()
        except retry_on as exc:
            last = exc
            if i + 1 >= attempts:
                break
            if delay_s > 0:
                time.sleep(delay_s)
    assert last is not None
    raise last
