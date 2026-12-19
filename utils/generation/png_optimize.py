"""Re-save PNG with optimize flag (size reduction helper)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def optimize_png(path: str | Path, *, out: str | Path | None = None) -> Path:
    src = Path(path)
    dest = Path(out) if out else src
    img = Image.open(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, format="PNG", optimize=True)
    return dest
