"""Run manifest: capture sample.py argv fingerprint for reproducibility next to outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def write_run_manifest(
    out_path: str | Path,
    *,
    args: Any,
    extra: dict[str, Any] | None = None,
) -> Path:
    path = Path(out_path)
    side = path.with_suffix(path.suffix + ".run.json")
    # Pull common fields if present
    keys = (
        "prompt",
        "negative_prompt",
        "seed",
        "steps",
        "width",
        "height",
        "ckpt",
        "cfg",
        "scheduler",
    )
    payload: dict[str, Any] = {"schema": "sdx.run_manifest.v0", "out": str(path), "ts": time.time()}
    for k in keys:
        if hasattr(args, k):
            payload[k] = getattr(args, k)
    if extra:
        payload["extra"] = dict(extra)
    side.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return side
