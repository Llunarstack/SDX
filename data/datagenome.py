"""DataGenome: caption concept counts from a JSONL manifest. Lexical, not a trained tagger."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

_TOKEN = re.compile(r"[a-z0-9']+")


def caption_genome(path: Path, *, top: int = 20) -> dict[str, Any]:
    """Count caption tokens and rows missing a caption. Does not download images."""
    counts: Counter[str] = Counter()
    rows = missing = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                missing += 1
                continue
            cap = str(row.get("caption") or row.get("text") or row.get("prompt") or "").lower()
            if not cap.strip():
                missing += 1
                continue
            counts.update(_TOKEN.findall(cap))
    return {
        "path": str(path),
        "rows": rows,
        "missing_caption": missing,
        "unique_tokens": len(counts),
        "top_tokens": counts.most_common(top),
    }
