"""Stamp genesis module versions into project provenance."""

from __future__ import annotations

from typing import Any

GENESIS_TOOLKIT_VERSION = "0.15.100"


def toolkit_stamp(**extra: Any) -> dict[str, Any]:
    return {"genesis_toolkit": GENESIS_TOOLKIT_VERSION, **extra}
