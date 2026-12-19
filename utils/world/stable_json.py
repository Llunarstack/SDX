"""Stable JSON dumps for golden tests / manifests."""

from __future__ import annotations

import json
from typing import Any


def dumps_stable(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def loads(s: str) -> Any:
    return json.loads(s)
