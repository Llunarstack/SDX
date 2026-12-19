"""Genesis ops dispatcher — real post/pre generation operators for ``--genesis-ops``.

Replaces the previous cond-flag-only stub. Ops run on CPU around sampling:

* ``typography`` — composite ``--text-layer`` / ``--text-layout`` onto the saved RGB
* ``layers`` — build ObjectSpace layer stack into ``--sdx-project`` (or sibling folder)
* ``blender`` — optional control passes (usually invoked *before* sampling)
* ``verify_text`` — OCR check against expected strings

DiT weights are not modified. ``cond["genesis_ops"]=True`` remains a marker for
checkpoints that may learn to read it later; the dispatcher does the useful work today.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass
class GenesisOpsReport:
    ran: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ran": list(self.ran),
            "skipped": list(self.skipped),
            "errors": list(self.errors),
            "artifacts": dict(self.artifacts),
            "details": dict(self.details),
        }


def _truthy_genesis(args: Any) -> bool:
    return bool(getattr(args, "genesis_ops", False))


def collect_text_specs(args: Any) -> list[Any]:
    from utils.generation.typography import load_text_layout, parse_text_layer_spec

    specs = []
    for raw in getattr(args, "text_layer", None) or []:
        specs.append(parse_text_layer_spec(raw))
    layout = str(getattr(args, "text_layout", "") or "").strip()
    if layout:
        specs.extend(load_text_layout(layout))
    return specs


def prepare_blender_controls(args: Any) -> GenesisOpsReport:
    """If ``--blender-controls`` is set, render passes and inject ``--control`` paths."""
    report = GenesisOpsReport()
    if not bool(getattr(args, "blender_controls", False)):
        report.skipped.append("blender")
        return report
    from utils.tools.blender_adapter import render_control_passes

    out = str(getattr(args, "blender_out", "") or "").strip()
    if not out:
        out_path = Path(getattr(args, "out", "output.png")).expanduser()
        out = str(out_path.parent / f"{out_path.stem}_blender")
    w = int(getattr(args, "width", 0) or 0) or 512
    h = int(getattr(args, "height", 0) or 0) or w
    result = render_control_passes(
        out,
        width=w,
        height=h,
        blender_bin=str(getattr(args, "blender_bin", "") or "") or None,
    )
    report.details["blender"] = {
        "status": result.status,
        "message": result.message,
        "passes": {k: str(v) for k, v in result.passes.items()},
    }
    if result.status == "ok":
        report.ran.append("blender")
    elif result.status == "blocked-by-tool":
        report.skipped.append("blender")
        report.errors.append(result.message)
    else:
        report.errors.append(result.message)
        if result.passes:
            report.ran.append("blender_synthetic")
        else:
            report.skipped.append("blender")

    # Inject controls into args if empty / append
    existing = list(getattr(args, "control", None) or [])
    for frag in result.control_argv():
        # control_argv returns ["--control", "path:type:scale", ...]
        if frag == "--control":
            continue
        if frag not in existing:
            existing.append(frag)
    args.control = existing
    if result.passes.get("depth") and not str(getattr(args, "control_image", "") or "").strip():
        args.control_image = str(result.passes["depth"])
        if not str(getattr(args, "control_type", "") or "").strip() or args.control_type == "auto":
            args.control_type = "depth"
    for k, p in result.passes.items():
        report.artifacts[f"blender_{k}"] = str(p)
    return report


def apply_after_save(args: Any, image_path: str | Path) -> GenesisOpsReport:
    """Run typography / layers / OCR verify on the saved image when enabled."""
    report = GenesisOpsReport()
    path = Path(image_path)
    if not path.is_file():
        report.errors.append(f"missing image: {path}")
        return report

    want_ops = _truthy_genesis(args)
    specs = collect_text_specs(args)
    sdx_project = str(getattr(args, "sdx_project", "") or "").strip()
    objects_json = str(getattr(args, "genesis_objects", "") or "").strip()
    verify = bool(getattr(args, "verify_text", False)) or want_ops

    # Typography
    if specs or (want_ops and specs):
        if not specs:
            report.skipped.append("typography")
        else:
            try:
                from utils.generation.typography import composite_text_layers, verify_text_with_ocr

                img = Image.open(path).convert("RGB")
                composed, _layers, meta = composite_text_layers(img, specs)
                composed.save(path, format="PNG")
                report.ran.append("typography")
                report.details["typography"] = meta
                side = path.with_suffix(".typography.json")
                side.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                report.artifacts["typography_json"] = str(side)
                if verify or want_ops:
                    expected = " ".join(s.text for s in specs)
                    v = verify_text_with_ocr(composed, expected)
                    report.details["ocr"] = v
                    report.ran.append("verify_text")
            except Exception as e:
                report.errors.append(f"typography: {e}")
    else:
        report.skipped.append("typography")

    # Layers / project
    if sdx_project or (want_ops and objects_json):
        if not objects_json:
            report.skipped.append("layers")
        else:
            try:
                from utils.generation.layers import export_layer_stack, layers_from_objectspace

                img = Image.open(path).convert("RGB")
                stack, layer_images, world = layers_from_objectspace(img, objects_json)
                dest = Path(sdx_project) if sdx_project else path.parent / f"{path.stem}.sdx"
                export_layer_stack(
                    dest,
                    stack,
                    layer_images,
                    world=world,
                    rgb=img,
                    prompt=str(getattr(args, "prompt", "") or ""),
                    seed=int(getattr(args, "seed", 0) or 0),
                )
                report.ran.append("layers")
                report.artifacts["sdx_project"] = str(dest)
            except Exception as e:
                report.errors.append(f"layers: {e}")
    else:
        report.skipped.append("layers")

    # Visual proof checklist (Blueprint planners; no claim of mathematical proof)
    if bool(getattr(args, "visual_proof", False)) or want_ops:
        try:
            from utils.world.compiler import evaluate_proof, world_from_prompt

            prompt = str(getattr(args, "prompt", "") or "")
            _world, proof = world_from_prompt(
                prompt,
                negative=str(getattr(args, "negative_prompt", "") or ""),
                width=int(getattr(args, "width", 0) or 0),
                height=int(getattr(args, "height", 0) or 0),
            )
            # OCR evidence for text requirements when typography ran
            ocr_map: dict[str, dict] = {}
            if "ocr" in report.details and isinstance(report.details["ocr"], dict):
                expected = str(report.details["ocr"].get("expected") or "")
                if expected:
                    ocr_map[expected] = report.details["ocr"]
            evaluate_proof(proof, ocr_results=ocr_map)
            proof_path = path.with_suffix(".proof.json")
            proof_path.write_text(json.dumps(proof.to_dict(), indent=2), encoding="utf-8")
            report.ran.append("visual_proof")
            report.artifacts["proof"] = str(proof_path)
            report.details["proof_summary"] = proof.summary()
        except Exception as e:
            report.errors.append(f"visual_proof: {e}")
    else:
        report.skipped.append("visual_proof")

    def _load_project_layers(project_root: str) -> tuple[Any, dict[str, Image.Image]]:
        from utils.world.project import load_project

        proj = load_project(project_root)
        if proj.layers is None:
            raise RuntimeError("project has no layers")
        layer_images: dict[str, Image.Image] = {}
        root = Path(project_root)
        for L in proj.layers.layers:
            if L.rgba_ref and (root / L.rgba_ref).is_file():
                layer_images[L.id] = Image.open(root / L.rgba_ref)
        return proj, layer_images

    # ORA export when layers were built
    ora_path = str(getattr(args, "export_ora", "") or "").strip()
    if ora_path and "sdx_project" in report.artifacts:
        try:
            from utils.generation.export_ora import write_ora

            proj, layer_images = _load_project_layers(report.artifacts["sdx_project"])
            write_ora(ora_path, proj.layers, layer_images, meta={"prompt": proj.prompt})
            report.ran.append("ora_export")
            report.artifacts["ora"] = ora_path
        except Exception as e:
            report.errors.append(f"ora_export: {e}")
    else:
        report.skipped.append("ora_export")

    psd_path = str(getattr(args, "export_psd", "") or "").strip()
    if psd_path and "sdx_project" in report.artifacts:
        try:
            from utils.generation.export_psd import write_psd

            proj, layer_images = _load_project_layers(report.artifacts["sdx_project"])
            write_psd(psd_path, proj.layers, layer_images)
            report.ran.append("psd_export")
            report.artifacts["psd"] = psd_path
        except Exception as e:
            report.errors.append(f"psd_export: {e}")
    else:
        report.skipped.append("psd_export")

    if want_ops and not report.ran and not report.errors:
        report.skipped.append("genesis_ops_noop")
        report.details["hint"] = (
            "Pass --text-layer / --text-layout and/or --genesis-objects + --sdx-project "
            "(and optionally --blender-controls / --visual-proof) to exercise genesis ops."
        )

    report_path = str(getattr(args, "genesis_report", "") or "").strip()
    if report_path:
        Path(report_path).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        report.artifacts["report"] = report_path
    elif want_ops or report.ran:
        side = path.with_suffix(".genesis.json")
        side.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        report.artifacts["report"] = str(side)

    if report.ran or report.errors:
        print(f"Genesis ops: ran={report.ran} skipped={report.skipped} errors={report.errors}", file=sys.stderr)
    return report
