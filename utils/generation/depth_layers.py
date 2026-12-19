"""Depth-ordered layer helpers: sort/split layers by a coarse depth map.

Uses a provided depth image (lighter = nearer by default). No monocular network shipped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from utils.world.schema import Layer, LayerStack


@dataclass
class DepthBand:
    layer_id: str
    mean_depth: float
    near: bool


def mean_depth_in_mask(
    depth: Image.Image,
    mask: Image.Image,
    *,
    nearer_is_higher: bool = True,
) -> float:
    d = np.asarray(depth.convert("L"), dtype=np.float32) / 255.0
    m = np.asarray(mask.convert("L"), dtype=np.float32) > 127
    if not m.any():
        return 0.5
    val = float(d[m].mean())
    return val if nearer_is_higher else 1.0 - val


def order_layers_by_depth(
    stack: LayerStack,
    depth: Image.Image,
    masks: dict[str, Image.Image],
    *,
    nearer_is_higher: bool = True,
) -> LayerStack:
    """Return a new stack with ``z_index`` assigned far→near (low z = far)."""
    bands: list[DepthBand] = []
    for L in stack.layers:
        mask = masks.get(L.id)
        if mask is None:
            bands.append(DepthBand(L.id, 0.5, False))
            continue
        md = mean_depth_in_mask(depth, mask, nearer_is_higher=nearer_is_higher)
        bands.append(DepthBand(L.id, md, md > 0.55))
    bands.sort(key=lambda b: b.mean_depth)  # far first
    id_to_z = {b.layer_id: i for i, b in enumerate(bands)}
    new_layers: list[Layer] = []
    for L in stack.layers:
        new_layers.append(
            Layer(
                id=L.id,
                name=L.name,
                kind=L.kind,
                object_id=L.object_id,
                rgba_ref=L.rgba_ref,
                opacity=L.opacity,
                visible=L.visible,
                z_index=id_to_z.get(L.id, L.z_index),
                locks=list(L.locks),
                deps=list(L.deps),
                dirty_deps=L.dirty_deps,
                meta={**L.meta, "mean_depth": next(b.mean_depth for b in bands if b.layer_id == L.id)},
            )
        )
    return LayerStack(width=stack.width, height=stack.height, layers=new_layers)


def depth_preview_rgb(depth: Image.Image) -> Image.Image:
    """False-color preview (near=warm)."""
    d = np.asarray(depth.convert("L"), dtype=np.float32) / 255.0
    r = (d * 255).astype(np.uint8)
    g = ((1.0 - np.abs(d - 0.5) * 2) * 200).astype(np.uint8)
    b = ((1.0 - d) * 255).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
