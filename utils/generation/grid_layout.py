"""Deterministic grid layout for typography / sticker sheets / proof cards."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont


@dataclass
class GridCell:
    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int


def make_grid(
    width: int,
    height: int,
    *,
    rows: int,
    cols: int,
    margin: int = 8,
    gap: int = 8,
) -> list[GridCell]:
    cells: list[GridCell] = []
    inner_w = width - 2 * margin - gap * (cols - 1)
    inner_h = height - 2 * margin - gap * (rows - 1)
    cw = max(1, inner_w // cols)
    ch = max(1, inner_h // rows)
    for r in range(rows):
        for c in range(cols):
            x0 = margin + c * (cw + gap)
            y0 = margin + r * (ch + gap)
            cells.append(GridCell(r, c, x0, y0, x0 + cw, y0 + ch))
    return cells


def render_label_grid(
    labels: list[str],
    *,
    width: int = 512,
    height: int = 512,
    cols: int | None = None,
    bg: tuple[int, int, int] = (245, 245, 245),
) -> Image.Image:
    n = max(1, len(labels))
    cols = cols or max(1, int(n**0.5 + 0.5))
    rows = (n + cols - 1) // cols
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    for cell, label in zip(make_grid(width, height, rows=rows, cols=cols), labels):
        draw.rectangle([cell.x0, cell.y0, cell.x1, cell.y1], outline=(40, 40, 40), width=1)
        draw.text((cell.x0 + 4, cell.y0 + 4), label[:48], fill=(20, 20, 20), font=font)
    return img
