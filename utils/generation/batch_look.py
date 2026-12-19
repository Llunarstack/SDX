"""Apply a look preset to many images on disk."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from utils.generation.look_stack import apply_look


def batch_look(
    paths: list[str | Path],
    out_dir: str | Path,
    *,
    name: str,
    suffix: str = "",
) -> list[Path]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for p in paths:
        src = Path(p)
        img = apply_look(Image.open(src), name)
        dest = root / f"{src.stem}{suffix or ('_' + name)}{src.suffix or '.png'}"
        img.save(dest)
        written.append(dest)
    return written
