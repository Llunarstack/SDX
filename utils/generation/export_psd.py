"""Minimal Photoshop PSD writer for Genesis layer stacks.

Writes PSD version 1 with 8-bit RGB color mode, four channel planes (RGBA) in the
merged image, and one raster layer per ``LayerStack`` entry (bottom→top). Not a full
PSD feature clone (no text layers, smart objects, or adjustment layers). Prefer ORA
when tools support it.
"""

from __future__ import annotations

import struct
from pathlib import Path

from PIL import Image

from utils.world.schema import Layer, LayerStack


def _be16(n: int) -> bytes:
    return struct.pack(">H", n & 0xFFFF)


def _be32(n: int) -> bytes:
    return struct.pack(">I", n & 0xFFFFFFFF)


def _pascal_name(name: str, pad_to: int = 4) -> bytes:
    raw = name.encode("mac_roman", errors="replace")[:255]
    body = bytes([len(raw)]) + raw
    while len(body) % pad_to:
        body += b"\x00"
    return body


def _channel_bytes(plane: Image.Image) -> bytes:
    return plane.tobytes()


def _pack_layer_record(
    *,
    name: str,
    top: int,
    left: int,
    bottom: int,
    right: int,
    opacity: int,
    visible: bool,
    channel_data: list[bytes],
) -> tuple[bytes, bytes]:
    """Return (layer_record, image_data_including_compression)."""
    n_ch = len(channel_data)
    ch_info = b""
    img_data = b""
    for i, data in enumerate(channel_data):
        # -1 = alpha, 0=R, 1=G, 2=B
        cid = -1 if i == 0 else i - 1
        payload = b"\x00\x00" + data  # compression 0 = raw
        ch_info += struct.pack(">h", cid) + _be32(len(payload))
        img_data += payload

    flags = 0x00 if visible else 0x02
    blend = b"8BIM" + b"norm" + bytes([opacity & 0xFF, 0x00, flags, 0x00])
    extra = _be32(0) + _be32(0) + _pascal_name(name)
    record = (
        _be32(top)
        + _be32(left)
        + _be32(bottom)
        + _be32(right)
        + _be16(n_ch)
        + ch_info
        + blend
        + _be32(len(extra))
        + extra
    )
    return record, img_data


def write_psd(
    out_path: str | Path,
    stack: LayerStack,
    layer_images: dict[str, Image.Image],
    *,
    merged: Image.Image | None = None,
) -> Path:
    """Write a minimal multi-layer PSD. Returns path."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = int(stack.width), int(stack.height)

    if merged is None:
        from utils.generation.layers import composite_layers

        merged = composite_layers(stack, layer_images)
    merged_rgba = merged.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)

    layer_records = b""
    layer_pixels = b""
    count = 0
    for L in stack.sorted_layers():
        img = layer_images.get(L.id)
        if img is None:
            continue
        rgba = img.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
        r, g, b, a = rgba.split()
        opacity = int(max(0, min(255, round(float(L.opacity) * 255))))
        rec, pix = _pack_layer_record(
            name=L.name or L.id,
            top=0,
            left=0,
            bottom=h,
            right=w,
            opacity=opacity,
            visible=bool(L.visible),
            channel_data=[_channel_bytes(a), _channel_bytes(r), _channel_bytes(g), _channel_bytes(b)],
        )
        layer_records += rec
        layer_pixels += pix
        count += 1

    layer_info_body = _be16(count) + layer_records + layer_pixels
    if len(layer_info_body) % 2:
        layer_info_body += b"\x00"
    layer_info = _be32(len(layer_info_body)) + layer_info_body
    global_mask = _be32(0)
    layer_mask_section = layer_info + global_mask

    # channels=4, depth=8, mode=3 (RGB)
    header = b"8BPS" + _be16(1) + (b"\x00" * 6) + _be16(4) + _be32(h) + _be32(w) + _be16(8) + _be16(3)
    color_mode = _be32(0)
    image_resources = _be32(0)
    layer_section = _be32(len(layer_mask_section)) + layer_mask_section

    mr, mg, mb, ma = merged_rgba.split()
    planar = _channel_bytes(mr) + _channel_bytes(mg) + _channel_bytes(mb) + _channel_bytes(ma)
    merged_data = _be16(0) + planar

    out.write_bytes(header + color_mode + image_resources + layer_section + merged_data)
    return out


def write_psd_simple(
    out_path: str | Path,
    images: list[tuple[str, Image.Image]],
    *,
    width: int | None = None,
    height: int | None = None,
) -> Path:
    """Convenience: build a LayerStack from named images and write PSD."""
    if not images:
        raise ValueError("need at least one layer image")
    w = width or images[0][1].size[0]
    h = height or images[0][1].size[1]
    stack = LayerStack(width=w, height=h, layers=[])
    layer_images: dict[str, Image.Image] = {}
    for i, (name, img) in enumerate(images):
        lid = f"L{i}"
        stack.layers.append(Layer(id=lid, name=name, z_index=i, opacity=1.0, visible=True))
        layer_images[lid] = img
    return write_psd(out_path, stack, layer_images)
