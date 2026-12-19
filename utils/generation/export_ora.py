"""OpenRaster (.ora) export for Genesis layer stacks — zip of PNGs + stack.xml.

ORA is supported by Krita and others. This writer is minimal and standards-oriented;
it does not claim full OpenRaster feature coverage (no filters, no PSD parity).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element, SubElement, tostring

from PIL import Image

from utils.world.schema import LayerStack


def _stack_xml(stack: LayerStack, layer_files: dict[str, str]) -> bytes:
    root = Element("image", {"version": "0.0.5", "w": str(stack.width), "h": str(stack.height)})
    layers_el = SubElement(root, "stack")
    # ORA paints bottom-first; our sorted_layers is bottom→top by z_index
    for L in stack.sorted_layers():
        src = layer_files.get(L.id)
        if not src:
            continue
        attrs = {
            "name": L.name or L.id,
            "src": src,
            "opacity": f"{L.opacity:.4f}",
            "visibility": "visible" if L.visible else "hidden",
            "composite-op": "svg:src-over",
        }
        SubElement(layers_el, "layer", attrs)
    return tostring(root, encoding="utf-8", xml_declaration=True)


def write_ora(
    out_path: str | Path,
    stack: LayerStack,
    layer_images: dict[str, Image.Image],
    *,
    merged: Image.Image | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write an ``.ora`` zip. Returns the path."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    layer_files: dict[str, str] = {}
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", b"image/openraster", compress_type=zipfile.ZIP_STORED)
        for L in stack.sorted_layers():
            img = layer_images.get(L.id)
            if img is None:
                continue
            rel = f"data/{L.id}.png"
            layer_files[L.id] = rel
            buf = __import__("io").BytesIO()
            img.convert("RGBA").save(buf, format="PNG")
            zf.writestr(rel, buf.getvalue())
        zf.writestr("stack.xml", _stack_xml(stack, layer_files))
        # Merged image (required by many readers)
        if merged is None:
            from utils.generation.layers import composite_layers

            merged = composite_layers(stack, layer_images)
        buf = __import__("io").BytesIO()
        merged.convert("RGB").save(buf, format="PNG")
        zf.writestr("mergedimage.png", buf.getvalue())
        # Thumbnail
        thumb = merged.convert("RGB").copy()
        thumb.thumbnail((256, 256))
        buf = __import__("io").BytesIO()
        thumb.save(buf, format="PNG")
        zf.writestr("Thumbnails/thumbnail.png", buf.getvalue())
        if meta:
            zf.writestr("sdx-meta.json", json.dumps(meta, indent=2).encode("utf-8"))
    return out
