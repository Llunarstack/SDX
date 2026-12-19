"""Deep-merge JSON overlays for Genesis sample configs."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in overlay.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_overlay_stack(paths: list[str | Path]) -> dict[str, Any]:
    acc: dict[str, Any] = {}
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"overlay must be object: {p}")
        acc = deep_merge(acc, data)
    return acc
