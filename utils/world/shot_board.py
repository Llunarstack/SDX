"""Shot board: contact sheet of storyboard cards with labels."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont
from pipelines.video.shot_list import Shot, ShotList

from utils.generation.contact_sheet import build_contact_sheet


def placeholder_card(shot: Shot, *, size: int = 160) -> Image.Image:
    img = Image.new("RGB", (size, size), (32, 36, 44))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((8, 8), shot.id, fill=(220, 220, 220), font=font)
    draw.text((8, 24), shot.size, fill=(160, 200, 255), font=font)
    draw.text((8, 48), (shot.description or "")[:48], fill=(200, 200, 200), font=font)
    return img


def render_shot_board(shots: ShotList | list[Shot], *, thumb: int = 160) -> Image.Image:
    seq = shots.shots if isinstance(shots, ShotList) else list(shots)
    cards = [placeholder_card(s, size=thumb) for s in seq]
    labels = [f"{s.id}:{s.size}" for s in seq]
    return build_contact_sheet(cards, thumb=thumb, labels=labels)
