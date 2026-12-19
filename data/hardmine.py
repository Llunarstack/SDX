"""HardMine: rank manifest rows by missing captions, short captions, or low recorded weight."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def rank_hard_examples(path: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """Lowest-scoring rows first. Score uses recorded weight when present, else caption length."""
    scored: list[tuple[float, dict[str, Any]]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                scored.append((-1.0, {"line": line_no, "reason": "json"}))
                continue
            cap = str(row.get("caption") or row.get("text") or row.get("prompt") or "")
            weight = row.get("weight", row.get("aesthetic_score"))
            if not cap.strip():
                score = -1.0
                reason = "missing_caption"
            elif weight is not None:
                score = float(weight)
                reason = "weight"
            else:
                score = float(len(cap))
                reason = "caption_len"
            scored.append((score, {"line": line_no, "score": score, "reason": reason, "caption": cap[:120]}))
    scored.sort(key=lambda item: item[0])
    return [item[1] for item in scored[:limit]]
