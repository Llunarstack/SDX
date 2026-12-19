"""Path sandbox: resolve paths under a project root (no escape)."""

from __future__ import annotations

from pathlib import Path


class PathEscapeError(ValueError):
    pass


def resolve_under(root: str | Path, relative: str | Path) -> Path:
    base = Path(root).resolve()
    target = (base / relative).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise PathEscapeError(f"{relative} escapes {base}") from exc
    return target


def safe_join(root: str | Path, *parts: str) -> Path:
    rel = Path(*parts) if parts else Path(".")
    if rel.is_absolute():
        raise PathEscapeError("absolute paths not allowed")
    return resolve_under(root, rel)
