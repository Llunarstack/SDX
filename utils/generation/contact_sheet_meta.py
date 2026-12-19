"""Annotate a contact sheet with captions under each tile."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


def annotate_tiles(
    sheet: Image.Image,
    captions: list[str],
    *,
    cols: int,
    tile_w: int,
    tile_h: int,
    gap: int = 0,
    caption_h: int = 18,
    fill: tuple[int, int, int] = (240, 240, 240),
    text_fill: tuple[int, int, int] = (20, 20, 20),
) -> Image.Image:
    """Expand a contact sheet vertically per row to hold one-line captions."""
    if cols <= 0:
        raise ValueError("cols must be positive")
    n = len(captions)
    rows = (n + cols - 1) // cols if n else 0
    out_h = rows * (tile_h + caption_h + gap) + gap
    out_w = sheet.width
    canvas = Image.new("RGB", (out_w, max(out_h, sheet.height + rows * caption_h)), fill)
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for i, caption in enumerate(captions):
        r, c = divmod(i, cols)
        x = gap + c * (tile_w + gap)
        y_img = gap + r * (tile_h + caption_h + gap)
        # blit corresponding region from original sheet if present
        src_y = gap + r * (tile_h + gap)
        src_x = gap + c * (tile_w + gap)
        box = (src_x, src_y, src_x + tile_w, src_y + tile_h)
        if box[2] <= sheet.width and box[3] <= sheet.height:
            canvas.paste(sheet.crop(box), (x, y_img))
        draw.text((x + 2, y_img + tile_h + 2), caption[:48], fill=text_fill, font=font)
    return canvas
