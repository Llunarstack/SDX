"""Hybrid Visual Engine (HVE) v0: choose deterministic tools vs neural regen.

A thin router that records which tool should handle a request. Implementations call
into typography, layer compose, Blender adapter, ObjectSpace regen, or OCR verify.
External apps (Photopea/Krita) are optional adapters — never hard dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class ToolKind(StrEnum):
    TYPOGRAPHY = "typography"
    LAYER_COMPOSE = "layer_compose"
    LAYER_REGEN = "layer_regen"
    BLENDER_CONTROLS = "blender_controls"
    OCR_VERIFY = "ocr_verify"
    ORA_EXPORT = "ora_export"
    PSD_EXPORT = "psd_export"
    OBJECTSPACE_SPLIT = "objectspace_split"
    NEURAL_SAMPLE = "neural_sample"
    EXTERNAL_EDITOR = "external_editor"
    PHOTOPEA = "photopea"


@dataclass
class ToolDecision:
    tool: ToolKind
    reason: str
    args: dict[str, Any] = field(default_factory=dict)
    prefer_deterministic: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tool"] = str(self.tool)
        return d


def route_request(intent: str, *, context: dict[str, Any] | None = None) -> ToolDecision:
    """Map a high-level intent string to a tool. Conservative: prefer deterministic tools."""
    ctx = context or {}
    s = intent.strip().lower()

    if any(k in s for k in ("text", "font", "typography", "lettering", "sign says", "write")):
        return ToolDecision(ToolKind.TYPOGRAPHY, "exact lettering → FreeType path", prefer_deterministic=True)
    if "ora" in s or "krita" in s or "openraster" in s:
        return ToolDecision(ToolKind.ORA_EXPORT, "layered document export", prefer_deterministic=True)
    if "psd" in s or "photoshop export" in s:
        return ToolDecision(ToolKind.PSD_EXPORT, "minimal PSD layer export", prefer_deterministic=True)
    if "photopea" in s:
        return ToolDecision(ToolKind.PHOTOPEA, "Photopea bridge (blocked without CDP)", prefer_deterministic=True)
    if "ocr" in s or "spell" in s or "read the text" in s:
        return ToolDecision(ToolKind.OCR_VERIFY, "verify rendered text", prefer_deterministic=True)
    if any(k in s for k in ("pose", "depth", "normal", "blender", "skeleton", "rig")):
        return ToolDecision(
            ToolKind.BLENDER_CONTROLS, "geometry references from Blender/synthetic", prefer_deterministic=True
        )
    if any(k in s for k in ("split object", "segment", "mask object", "objectspace")):
        return ToolDecision(ToolKind.OBJECTSPACE_SPLIT, "ObjectSpace masks", prefer_deterministic=False)
    if any(k in s for k in ("regen", "inpaint", "replace object", "fix hand", "fix face")):
        return ToolDecision(
            ToolKind.LAYER_REGEN,
            "localized neural inpaint via ObjectSpace",
            args={"object_id": ctx.get("object_id")},
            prefer_deterministic=False,
        )
    if any(k in s for k in ("layer", "composite", "opacity", "shadow")):
        return ToolDecision(ToolKind.LAYER_COMPOSE, "layer stack ops", prefer_deterministic=True)
    if any(k in s for k in ("photoshop", "gimp", "external edit")):
        return ToolDecision(
            ToolKind.EXTERNAL_EDITOR,
            "external editor requested — not bundled; use export then edit",
            prefer_deterministic=True,
        )
    return ToolDecision(ToolKind.NEURAL_SAMPLE, "default to neural generation", prefer_deterministic=False)


def execute_decision(decision: ToolDecision, **kwargs: Any) -> dict[str, Any]:
    """Run a decision when kwargs supply the needed inputs. Returns a status dict."""
    tool = decision.tool
    if tool == ToolKind.TYPOGRAPHY:
        from utils.generation.typography import composite_text_layers, parse_text_layer_spec

        image = kwargs["image"]
        specs = kwargs.get("specs") or [parse_text_layer_spec(s) for s in kwargs.get("text_layers") or []]
        composed, layers, meta = composite_text_layers(image, specs)
        return {"status": "ok", "image": composed, "layers": layers, "meta": meta}
    if tool == ToolKind.ORA_EXPORT:
        from utils.generation.export_ora import write_ora

        path = write_ora(kwargs["out"], kwargs["stack"], kwargs["layer_images"], merged=kwargs.get("merged"))
        return {"status": "ok", "path": str(path)}
    if tool == ToolKind.PSD_EXPORT:
        from utils.generation.export_psd import write_psd

        path = write_psd(kwargs["out"], kwargs["stack"], kwargs["layer_images"], merged=kwargs.get("merged"))
        return {"status": "ok", "path": str(path)}
    if tool == ToolKind.PHOTOPEA:
        from utils.tools.photopea_adapter import open_project

        result = open_project(kwargs["path"], browser_bridge=kwargs.get("browser_bridge"))
        return result.to_dict()
    if tool == ToolKind.OCR_VERIFY:
        from utils.generation.typography import verify_text_with_ocr

        return {"status": "ok", **verify_text_with_ocr(kwargs["image"], kwargs["expected"])}
    if tool == ToolKind.BLENDER_CONTROLS:
        from utils.tools.blender_adapter import render_control_passes

        result = render_control_passes(
            kwargs["out"],
            width=int(kwargs.get("width") or 512),
            height=int(kwargs.get("height") or 512),
            blender_bin=kwargs.get("blender_bin"),
        )
        return {
            "status": result.status,
            "passes": {k: str(v) for k, v in result.passes.items()},
            "message": result.message,
        }
    if tool == ToolKind.OBJECTSPACE_SPLIT:
        from utils.generation.objectspace import split_objects

        doc = split_objects(
            kwargs["image"], kwargs["out"], labels=kwargs.get("labels") or (), boxes=kwargs.get("boxes") or ()
        )
        return {"status": "ok", "doc": doc}
    if tool == ToolKind.LAYER_COMPOSE:
        from utils.generation.layers import composite_layers

        return {"status": "ok", "image": composite_layers(kwargs["stack"], kwargs["layer_images"])}
    if tool == ToolKind.LAYER_REGEN:
        from utils.generation.layers import layer_regen_command

        cmd = layer_regen_command(
            kwargs["objects_json"],
            int(kwargs["object_id"]),
            prompt=str(kwargs["prompt"]),
            ckpt=str(kwargs["ckpt"]),
            out_path=kwargs.get("out"),
        )
        return {"status": "ok", "command": cmd, "note": "run command to perform neural inpaint"}
    if tool == ToolKind.EXTERNAL_EDITOR:
        return {
            "status": "blocked-by-tool",
            "message": "External editors are optional. Export ORA/PNG layers and edit outside SDX.",
        }
    return {"status": "ok", "note": "neural_sample — invoke sample.py separately"}
