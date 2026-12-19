"""Neural Layer Engine v0: ObjectSpace masks → RGBA layers + dependency-aware shadows.

Builds an editable layer stack from an RGB image and object masks. Contact shadows are
generated with a deterministic blur/offset (not a physics sim). Neural regen of one layer
is delegated to ObjectSpace MDM inpaint via :func:`layer_regen_command`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from utils.world.project import SdxProjectV0, save_project
from utils.world.schema import Layer, LayerStack, WorldObject, WorldState


def contact_shadow_rgba(
    mask: Image.Image,
    *,
    size: tuple[int, int],
    offset: tuple[int, int] = (6, 8),
    blur: int = 7,
    opacity: float = 0.45,
) -> Image.Image:
    """Deterministic contact shadow from an object mask (offset + blur + black alpha)."""
    m = mask.convert("L")
    if m.size != size:
        m = m.resize(size, Image.Resampling.NEAREST)
    # Soften then shift
    soft = m.filter(ImageFilter.GaussianBlur(radius=max(0, int(blur))))
    canvas = Image.new("L", size, 0)
    canvas.paste(soft, (int(offset[0]), int(offset[1])))
    alpha = canvas.point(lambda v, o=opacity: int(v * o))
    return Image.merge("RGBA", (Image.new("L", size, 0), Image.new("L", size, 0), Image.new("L", size, 0), alpha))


def refresh_shadow_layers(
    stack: LayerStack,
    layer_images: dict[str, Image.Image],
    *,
    only_dirty: bool = True,
) -> list[str]:
    """Rebuild shadow RGBA for semantic layers (all or only ``dirty_deps``). Returns refreshed ids."""
    refreshed: list[str] = []
    by_id = {L.id: L for L in stack.layers}
    for L in stack.layers:
        if L.kind != "semantic":
            continue
        for dep_id in L.deps:
            dep = by_id.get(dep_id)
            if dep is None or dep.kind != "shadow":
                continue
            if only_dirty and not dep.dirty_deps:
                continue
            src = layer_images.get(L.id)
            if src is None:
                continue
            # Alpha channel of the semantic layer is the mask
            mask = src.split()[-1] if src.mode == "RGBA" else src.convert("L")
            layer_images[dep_id] = contact_shadow_rgba(mask, size=(stack.width, stack.height))
            dep.dirty_deps = False
            dep.meta = {**(dep.meta or {}), "stub": False, "generator": "contact_shadow_v0"}
            refreshed.append(dep_id)
    return refreshed


def layer_regen_command(
    objects_json: str | Path,
    object_id: int,
    *,
    prompt: str,
    ckpt: str,
    out_path: str | Path | None = None,
    **kwargs: Any,
) -> list[str]:
    """Build ``sample.py`` argv to regenerate one ObjectSpace object (MDM inpaint)."""
    from utils.generation.objectspace import regen_command

    return regen_command(objects_json, object_id, prompt=prompt, ckpt=ckpt, out_path=out_path, **kwargs)


def _rgba_from_mask(rgb: Image.Image, mask: Image.Image) -> Image.Image:
    """Keep RGB where mask is white; alpha from mask."""
    rgb_u = rgb.convert("RGB")
    m = mask.convert("L")
    if m.size != rgb_u.size:
        m = m.resize(rgb_u.size, Image.Resampling.NEAREST)
    r, g, b = rgb_u.split()
    return Image.merge("RGBA", (r, g, b, m))


def _background_residual(rgb: Image.Image, masks: list[Image.Image]) -> Image.Image:
    """Pixels not covered by any object mask (union)."""
    rgb_u = rgb.convert("RGB")
    W, H = rgb_u.size
    covered = np.zeros((H, W), dtype=np.uint8)
    for m in masks:
        arr = np.asarray(m.convert("L").resize((W, H), Image.Resampling.NEAREST))
        covered = np.maximum(covered, (arr >= 128).astype(np.uint8) * 255)
    inv = Image.fromarray(255 - covered, mode="L")
    return _rgba_from_mask(rgb_u, inv)


def layers_from_objectspace(
    image: Image.Image | str | Path,
    objects_doc: dict[str, Any] | str | Path,
    *,
    add_shadow_stubs: bool = True,
) -> tuple[LayerStack, dict[str, Image.Image], WorldState]:
    """Build a :class:`LayerStack` from ObjectSpace ``objects.json`` (+ masks).

    Returns ``(stack, layer_id -> RGBA image, world_state)``.
    """
    if not isinstance(image, Image.Image):
        rgb = Image.open(image).convert("RGB")
    else:
        rgb = image.convert("RGB")

    if not isinstance(objects_doc, dict):
        from utils.generation.objectspace import load_objects

        doc = load_objects(objects_doc)
    else:
        doc = objects_doc

    W, H = int(doc.get("width") or rgb.size[0]), int(doc.get("height") or rgb.size[1])
    if rgb.size != (W, H):
        rgb = rgb.resize((W, H), Image.Resampling.BICUBIC)

    layer_images: dict[str, Image.Image] = {}
    layers: list[Layer] = []
    world_objs: list[WorldObject] = []
    masks: list[Image.Image] = []

    for i, obj in enumerate(doc.get("objects") or []):
        oid = f"obj_{int(obj.get('id', i)):03d}"
        lid = f"layer_{oid}"
        mask_path = obj.get("mask_path")
        if not mask_path:
            continue
        mask = Image.open(mask_path).convert("L")
        masks.append(mask)
        rgba = _rgba_from_mask(rgb, mask)
        layer_images[lid] = rgba
        deps: list[str] = []
        shadow_id = None
        if add_shadow_stubs:
            shadow_id = f"layer_shadow_{oid}"
            deps.append(shadow_id)
            layer_images[shadow_id] = contact_shadow_rgba(mask, size=(W, H))
            layers.append(
                Layer(
                    id=shadow_id,
                    name=f"Shadow ({obj.get('label') or oid})",
                    kind="shadow",
                    object_id=oid,
                    rgba_ref=f"layers/{shadow_id}.png",
                    opacity=1.0,
                    visible=True,
                    z_index=10 + i * 2,
                    deps=[],
                    dirty_deps=False,
                    meta={"stub": False, "generator": "contact_shadow_v0"},
                )
            )
        layers.append(
            Layer(
                id=lid,
                name=str(obj.get("label") or oid),
                kind="semantic",
                object_id=oid,
                rgba_ref=f"layers/{lid}.png",
                opacity=1.0,
                visible=True,
                z_index=11 + i * 2,
                deps=deps,
                dirty_deps=False,
            )
        )
        bbox = obj.get("bbox")
        world_objs.append(
            WorldObject(
                id=oid,
                semantic_class="object",
                label=str(obj.get("label") or ""),
                bbox=[int(v) for v in bbox] if bbox else None,
                mask_ref=str(mask_path),
                uncertainty=max(0.0, 1.0 - float(obj.get("score") or 0.0)),
                meta={"objectspace_id": obj.get("id")},
            )
        )

    bg_id = "layer_background"
    layer_images[bg_id] = _background_residual(rgb, masks)
    layers.append(
        Layer(
            id=bg_id,
            name="Background",
            kind="background",
            object_id=None,
            rgba_ref=f"layers/{bg_id}.png",
            opacity=1.0,
            visible=True,
            z_index=0,
        )
    )

    stack = LayerStack(width=W, height=H, layers=layers)
    world = WorldState(objects=world_objs)
    return stack, layer_images, world


def composite_layers(stack: LayerStack, layer_images: dict[str, Image.Image]) -> Image.Image:
    """Alpha-composite visible layers in z-order onto a transparent canvas → RGB."""
    canvas = Image.new("RGBA", (stack.width, stack.height), (0, 0, 0, 0))
    for L in stack.sorted_layers():
        if not L.visible:
            continue
        img = layer_images.get(L.id)
        if img is None:
            continue
        rgba = img.convert("RGBA")
        if rgba.size != (stack.width, stack.height):
            rgba = rgba.resize((stack.width, stack.height), Image.Resampling.BILINEAR)
        if L.opacity < 1.0:
            r, g, b, a = rgba.split()
            a = a.point(lambda v, o=L.opacity: int(v * o))
            rgba = Image.merge("RGBA", (r, g, b, a))
        canvas = Image.alpha_composite(canvas, rgba)
    return canvas.convert("RGB")


def move_layer(
    stack: LayerStack,
    layer_images: dict[str, Image.Image],
    layer_id: str,
    dx: int,
    dy: int,
) -> list[str]:
    """Translate a layer's RGBA by ``(dx, dy)`` and mark dependent layers dirty.

    Returns the list of layer ids marked dirty (typically shadow/reflection stubs).
    """
    img = layer_images.get(layer_id)
    if img is None:
        raise KeyError(layer_id)
    rgba = img.convert("RGBA")
    W, H = rgba.size
    shifted = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shifted.paste(rgba, (int(dx), int(dy)))
    layer_images[layer_id] = shifted
    dirty = stack.mark_deps_dirty(layer_id)
    refresh_shadow_layers(stack, layer_images, only_dirty=True)
    return dirty


def export_layer_stack(
    out_dir: str | Path,
    stack: LayerStack,
    layer_images: dict[str, Image.Image],
    *,
    world: WorldState | None = None,
    rgb: Image.Image | None = None,
    prompt: str = "",
    seed: int | None = None,
) -> Path:
    """Write transparent PNGs + ``project.json`` (``.sdx`` project v0 layout)."""
    out = Path(out_dir)
    composed = rgb if rgb is not None else composite_layers(stack, layer_images)
    project = SdxProjectV0(
        prompt=prompt,
        seed=seed,
        world=world or WorldState(),
        layers=stack,
        provenance={"tools": ["neural_layer_engine_v0"]},
    )
    return save_project(out, project, rgb=composed, layer_images=layer_images)


def stack_summary(stack: LayerStack) -> str:
    lines = [f"LayerStack {stack.width}x{stack.height} ({len(stack.layers)} layers)"]
    for L in stack.sorted_layers():
        dirty = " dirty" if L.dirty_deps else ""
        vis = "" if L.visible else " hidden"
        lines.append(f"  z={L.z_index:3d} {L.id:<28} kind={L.kind:<12} op={L.opacity:.2f}{vis}{dirty}")
    return "\n".join(lines)


def load_stack_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
