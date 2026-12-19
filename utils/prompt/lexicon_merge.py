"""Merge Style Genome / DNA tags into a prompt clause list without inventing weights."""

from __future__ import annotations

from typing import Any


def merge_clauses(*groups: list[str], sep: str = ", ") -> str:
    seen: set[str] = set()
    out: list[str] = []
    for group in groups:
        for item in group:
            s = str(item).strip()
            if not s or s.lower() in seen:
                continue
            seen.add(s.lower())
            out.append(s)
    return sep.join(out)


def clauses_from_dna_bundle(bundle: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    for key in ("film", "material", "lighting", "emotion", "style"):
        block = bundle.get(key) or {}
        if isinstance(block, dict):
            tags.extend(str(t) for t in (block.get("tags") or []))
            if key == "emotion" and block.get("primary"):
                tags.append(str(block["primary"]))
            if key == "style":
                attrs = block.get("attributes") or {}
                # surface a few high attributes as soft tags
                for name, val in list(attrs.items())[:5]:
                    try:
                        if float(val) > 0.6:
                            tags.append(str(name).replace("_", " "))
                    except (TypeError, ValueError):
                        continue
    return tags
