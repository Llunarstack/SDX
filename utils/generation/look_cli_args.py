"""Apply optional ``--look`` post-process after sample save."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image


def maybe_apply_look(args: Any, out_path: Path) -> Path | None:
    name = str(getattr(args, "look", "") or "").strip()
    if not name:
        return None
    from utils.generation.look_stack import apply_look

    img = apply_look(Image.open(out_path), name)
    dest = out_path.with_name(f"{out_path.stem}_{name}{out_path.suffix}")
    img.save(dest)
    return dest
