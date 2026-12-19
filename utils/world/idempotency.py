"""Idempotency keys for genesis ops / job queue dedupe."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def idempotency_key(*parts: Any) -> str:
    payload = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
