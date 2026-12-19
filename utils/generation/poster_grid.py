"""Layout many images into a labeled poster grid (contact-sheet cousin)."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


def poster_grid(
    images: list[Image.Image],
    *,
    cols: int = 3,
    tile: int = 128,
    gap: int = 4,
    labels: list[str] | None = None,
    bg: tuple[int, int, int] = (24, 24, 24),
    label_h: int = 16,
) -> Image.Image:
    if cols <= 0:
        raise ValueError("cols must be positive")
    n = len(images)
    rows = max(1, (n + cols - 1) // cols)
    cell_h = tile + (label_h if labels else 0)
    w = cols * tile + (cols + 1) * gap
    h = rows * cell_h + (rows + 1) * gap
    canvas = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        x = gap + c * (tile + gap)
        y = gap + r * (cell_h + gap)
        thumb = img.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x, y))
        if labels and i < len(labels):
            draw.text((x + 2, y + tile + 1), labels[i][:24], fill=(220, 220, 220), font=font)
    return canvas
