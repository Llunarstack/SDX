"""Surface Typography Engine: deterministic font rendering into editable text layers.

Uses Pillow's FreeType backend (no neural lettering). Stores the original string and
layout params so OCR verification / later edits can reuse them.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# "TEXT@x,y,size[,font]" — font is optional basename or path
_SPEC_RE = re.compile(
    r"^(?P<text>.+?)@(?P<x>-?\d+(?:\.\d+)?),(?P<y>-?\d+(?:\.\d+)?),(?P<size>\d+(?:\.\d+)?)(?:,(?P<font>.+))?$"
)


@dataclass
class TextLayerSpec:
    text: str
    x: float
    y: float
    size: float = 48.0
    font: str = ""
    color: tuple[int, int, int, int] = (255, 255, 255, 255)
    anchor: str = "lt"  # Pillow text anchor
    perspective: tuple[float, float, float, float, float, float, float, float] | None = None
    # eight floats: destination quad for perspective warp (x0,y0,...x3,y3)
    id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["color"] = list(self.color)
        if self.perspective is not None:
            d["perspective"] = list(self.perspective)
        return d


def parse_text_layer_spec(spec: str) -> TextLayerSpec:
    """Parse ``TEXT@x,y,size[,font]`` into a :class:`TextLayerSpec`."""
    s = str(spec).strip()
    m = _SPEC_RE.match(s)
    if not m:
        raise ValueError(f"text layer spec must look like 'CAFE@100,200,64[,font.ttf]', got {spec!r}")
    font = (m.group("font") or "").strip()
    return TextLayerSpec(
        text=m.group("text"),
        x=float(m.group("x")),
        y=float(m.group("y")),
        size=float(m.group("size")),
        font=font,
    )


def load_text_layout(path: str | Path) -> list[TextLayerSpec]:
    """Load a JSON list of text layer dicts or ``{ "layers": [...] }``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data["layers"] if isinstance(data, dict) and "layers" in data else data
    if not isinstance(raw, list):
        raise ValueError("text layout JSON must be a list or {layers: [...]}")
    out: list[TextLayerSpec] = []
    for i, item in enumerate(raw):
        if isinstance(item, str):
            out.append(parse_text_layer_spec(item))
            continue
        if not isinstance(item, dict):
            raise ValueError(f"layout entry {i} must be str or object")
        color = item.get("color", [255, 255, 255, 255])
        if len(color) == 3:
            color = list(color) + [255]
        persp = item.get("perspective")
        out.append(
            TextLayerSpec(
                text=str(item["text"]),
                x=float(item.get("x", 0)),
                y=float(item.get("y", 0)),
                size=float(item.get("size", 48)),
                font=str(item.get("font") or ""),
                color=(int(color[0]), int(color[1]), int(color[2]), int(color[3])),
                anchor=str(item.get("anchor") or "lt"),
                perspective=(tuple(float(v) for v in persp) if persp else None),  # type: ignore[arg-type]
                id=str(item.get("id") or f"text_{i:03d}"),
                meta=dict(item.get("meta") or {}),
            )
        )
    return out


def resolve_font(font: str, size: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a FreeType font; fall back to Pillow default if path/name missing."""
    size_i = max(1, int(round(size)))
    candidates: list[Path] = []
    if font:
        p = Path(font)
        if p.is_file():
            candidates.append(p)
        else:
            # Common Windows / Linux font locations for short names
            name = font if font.lower().endswith((".ttf", ".otf")) else f"{font}.ttf"
            windir = Path(__import__("os").environ.get("WINDIR", r"C:\Windows"))
            candidates.extend(
                [
                    windir / "Fonts" / name,
                    Path("/usr/share/fonts/truetype/dejavu") / name,
                    Path("/usr/share/fonts/truetype/liberation") / name,
                    Path("/System/Library/Fonts") / name,
                ]
            )
    for c in candidates:
        if c.is_file():
            try:
                from fontTools.ttLib import TTFont

                TTFont(str(c), lazy=True).close()
            except Exception:
                pass
            try:
                return ImageFont.truetype(str(c), size_i)
            except OSError:
                continue
    # Prefer DejaVu / Arial if present without an explicit font
    for fallback in (
        Path(__import__("os").environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if fallback.is_file():
            try:
                return ImageFont.truetype(str(fallback), size_i)
            except OSError:
                pass
    return ImageFont.load_default()


def render_text_rgba(spec: TextLayerSpec, canvas_size: tuple[int, int] | None = None) -> Image.Image:
    """Rasterize ``spec`` to an RGBA image (transparent background).

    If ``canvas_size`` is set, place the glyph at ``(x,y)`` on a full-frame transparent canvas.
    Otherwise return a tight crop of the glyphs only (top-left origin).
    """
    font = resolve_font(spec.font, spec.size)
    # Measure on a throwaway image
    probe = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    draw = ImageDraw.Draw(probe)
    bbox = draw.textbbox((0, 0), spec.text, font=font, anchor="lt")
    tw = max(1, bbox[2] - bbox[0] + 4)
    th = max(1, bbox[3] - bbox[1] + 4)
    glyph = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ImageDraw.Draw(glyph).text((-bbox[0] + 2, -bbox[1] + 2), spec.text, font=font, fill=spec.color)

    if spec.perspective is not None:
        glyph = _perspective_warp(glyph, spec.perspective)

    if canvas_size is None:
        return glyph

    W, H = canvas_size
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    x, y = int(round(spec.x)), int(round(spec.y))
    canvas.alpha_composite(glyph, dest=(x, y))
    return canvas


def _perspective_warp(img: Image.Image, quad: tuple[float, ...]) -> Image.Image:
    """Warp ``img`` so its corners map to the destination quad (8 floats)."""
    if len(quad) != 8:
        raise ValueError("perspective requires 8 floats")
    w, h = img.size
    src = (0.0, 0.0, float(w), 0.0, float(w), float(h), 0.0, float(h))
    # Destination bounding box
    xs = [quad[0], quad[2], quad[4], quad[6]]
    ys = [quad[1], quad[3], quad[5], quad[7]]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    out_w = max(1, int(round(max_x - min_x)))
    out_h = max(1, int(round(max_y - min_y)))
    dest = (
        quad[0] - min_x,
        quad[1] - min_y,
        quad[2] - min_x,
        quad[3] - min_y,
        quad[4] - min_x,
        quad[5] - min_y,
        quad[6] - min_x,
        quad[7] - min_y,
    )
    coeffs = _find_coeffs(dest, src)
    return img.transform((out_w, out_h), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC)


def _find_coeffs(pa: tuple[float, ...], pb: tuple[float, ...]) -> list[float]:
    """Perspective coefficients mapping pb→pa (Pillow PERSPECTIVE)."""
    matrix = []
    for i in range(4):
        p1 = pa[i * 2 : i * 2 + 2]
        p2 = pb[i * 2 : i * 2 + 2]
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0] * p1[0], -p2[0] * p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1] * p1[0], -p2[1] * p1[1]])
    A = np.array(matrix, dtype=np.float64)
    B = np.array([pb[i] for i in range(8)], dtype=np.float64)
    res = np.linalg.lstsq(A, B, rcond=None)[0]
    return [float(x) for x in res]


def _composite_rgba(base: Image.Image, overlay: Image.Image) -> Image.Image:
    """Alpha-composite ``overlay`` onto ``base``. Uses the HLSL kernel when it matches Pillow."""
    pil = Image.alpha_composite(base, overlay)
    try:
        from utils.accel.composite import alpha_over

        fg = np.asarray(overlay.convert("RGBA"), dtype=np.float32) / 255.0
        bg = np.asarray(base.convert("RGBA"), dtype=np.float32) / 255.0
        mixed = alpha_over(fg, bg)
        hlsl = Image.fromarray(np.clip(np.rint(mixed * 255.0), 0, 255).astype(np.uint8), mode="RGBA")
        if np.max(np.abs(np.asarray(hlsl, dtype=np.int16) - np.asarray(pil, dtype=np.int16))) <= 1:
            return hlsl
    except Exception:
        return pil
    return pil


def composite_text_layers(
    base: Image.Image,
    specs: list[TextLayerSpec],
) -> tuple[Image.Image, list[Image.Image], list[dict[str, Any]]]:
    """Composite text layers onto ``base`` (RGB or RGBA).

    Returns ``(composited_rgb, list_of_rgba_layers, metadata_dicts)``.
    """
    canvas = base.convert("RGBA")
    W, H = canvas.size
    layers: list[Image.Image] = []
    meta: list[dict[str, Any]] = []
    for i, spec in enumerate(specs):
        if not spec.id:
            spec.id = f"text_{i:03d}"
        layer = render_text_rgba(spec, canvas_size=(W, H))
        canvas = _composite_rgba(canvas, layer)
        layers.append(layer)
        meta.append(spec.to_dict())
    return canvas.convert("RGB"), layers, meta


def verify_text_with_ocr(image_rgb: Image.Image, expected: str) -> dict[str, Any]:
    """Score OCR match using the existing pick-best OCR helper when available.

    Returns ``{ok, score, expected, backend}``. Never raises if OCR is unavailable —
    reports ``backend=none`` and ``ok=False``.
    """
    expected = str(expected or "").strip()
    if not expected:
        return {"ok": False, "score": 0.0, "expected": expected, "backend": "none", "error": "empty expected"}
    arr = np.asarray(image_rgb.convert("RGB"), dtype=np.uint8)
    try:
        from utils.quality import test_time_pick as _ttp

        score = float(_ttp.score_ocr_match(arr, expected))
        return {"ok": score >= 0.65, "score": score, "expected": expected, "backend": "test_time_pick"}
    except Exception as e:
        return {"ok": False, "score": 0.0, "expected": expected, "backend": "none", "error": str(e)}
