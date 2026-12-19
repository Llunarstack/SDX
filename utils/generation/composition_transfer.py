"""Composition transfer v0: remap subject bbox layout from a reference onto a canvas size.

Geometric only — paste/scale guides for ObjectSpace / control nets, not neural transfer.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def normalized(self, width: int, height: int) -> BBox:
        return BBox(self.x0 / width, self.y0 / height, self.x1 / width, self.y1 / height)

    def denormalized(self, width: int, height: int) -> BBox:
        return BBox(
            self.x0 * width,
            self.y0 * height,
            self.x1 * width,
            self.y1 * height,
        )

    def as_int(self) -> tuple[int, int, int, int]:
        return (int(self.x0), int(self.y0), int(self.x1), int(self.y1))


def transfer_boxes(
    boxes: list[BBox],
    *,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> list[BBox]:
    sw, sh = src_size
    dw, dh = dst_size
    out: list[BBox] = []
    for b in boxes:
        n = b.normalized(sw, sh)
        out.append(n.denormalized(dw, dh))
    return out


def paste_guided(
    canvas: Image.Image,
    subject: Image.Image,
    box: BBox,
) -> Image.Image:
    base = canvas.convert("RGBA")
    x0, y0, x1, y1 = box.as_int()
    tw, th = max(1, x1 - x0), max(1, y1 - y0)
    sub = subject.convert("RGBA").resize((tw, th), Image.Resampling.LANCZOS)
    base.paste(sub, (x0, y0), sub)
    return base.convert("RGB")
