"""Visual search-and-replace v0: swap masked regions across an image set via paste.

For neural replace, callers should use ObjectSpace regen; this handles template paste.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def paste_replacement(
    canvas: Image.Image,
    replacement: Image.Image,
    mask: Image.Image,
    *,
    box: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    base = canvas.convert("RGBA")
    rep = replacement.convert("RGBA")
    m = mask.convert("L")
    if box is None:
        if rep.size != base.size:
            rep = rep.resize(base.size, Image.Resampling.LANCZOS)
        if m.size != base.size:
            m = m.resize(base.size, Image.Resampling.NEAREST)
        base.paste(rep, (0, 0), m)
        return base.convert("RGB")
    x0, y0, x1, y1 = box
    tw, th = max(1, x1 - x0), max(1, y1 - y0)
    rep_r = rep.resize((tw, th), Image.Resampling.LANCZOS)
    m_r = m.resize((tw, th), Image.Resampling.NEAREST) if m.size != (tw, th) else m
    base.paste(rep_r, (x0, y0), m_r)
    return base.convert("RGB")


def batch_replace(
    image_paths: list[str | Path],
    replacement: Image.Image,
    mask: Image.Image,
    out_dir: str | Path,
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for p in image_paths:
        src = Path(p)
        result = paste_replacement(Image.open(src), replacement, mask)
        dest = out / src.name
        result.save(dest)
        written.append(dest)
    return written
