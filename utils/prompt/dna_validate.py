"""Validate DNA bundle / style dict payloads before save (schema-lite)."""

from __future__ import annotations

from typing import Any

REQUIRED_STYLE_KEYS = ("palette", "contrast", "version")


def validate_style_dna(payload: dict[str, Any]) -> list[str]:
    """Return list of problems (empty ⇒ ok)."""
    problems: list[str] = []
    if not isinstance(payload, dict):
        return ["not a dict"]
    for key in REQUIRED_STYLE_KEYS:
        if key not in payload:
            problems.append(f"missing:{key}")
    palette = payload.get("palette")
    if palette is not None:
        if not isinstance(palette, (list, tuple)) or len(palette) == 0:
            problems.append("palette:empty")
    return problems


def validate_dna_bundle(payload: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if not isinstance(payload, dict):
        return ["not a dict"]
    if "style" in payload:
        problems.extend(f"style.{p}" for p in validate_style_dna(payload["style"]))
    if "version" not in payload:
        problems.append("missing:version")
    return problems
