"""Safe-area overlays for title/action framing (broadcast-style)."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw


@dataclass
class SafeArea:
    action: tuple[float, float, float, float]  # normalized x0,y0,x1,y1
    title: tuple[float, float, float, float]


def broadcast_safe() -> SafeArea:
    return SafeArea(action=(0.05, 0.05, 0.95, 0.95), title=(0.1, 0.1, 0.9, 0.9))


def draw_safe_area(image: Image.Image, area: SafeArea | None = None) -> Image.Image:
    area = area or broadcast_safe()
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size

    def box(norm: tuple[float, float, float, float], color: tuple[int, int, int]) -> None:
        x0, y0, x1, y1 = norm
        draw.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=color, width=2)

    box(area.action, (0, 200, 80))
    box(area.title, (220, 180, 40))
    return out


def point_in_title_safe(x: float, y: float, area: SafeArea | None = None) -> bool:
    area = area or broadcast_safe()
    x0, y0, x1, y1 = area.title
    return x0 <= x <= x1 and y0 <= y <= y1
