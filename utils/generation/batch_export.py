"""Batch export pack: write PNG/ORA/PSD siblings from one LayerStack."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from utils.world.schema import LayerStack


@dataclass
class ExportPackReport:
    written: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"written": list(self.written), "errors": list(self.errors)}


def export_pack(
    out_dir: str | Path,
    stem: str,
    stack: LayerStack,
    layer_images: dict[str, Image.Image],
    *,
    formats: tuple[str, ...] = ("png", "ora", "psd"),
    merged: Image.Image | None = None,
) -> ExportPackReport:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = ExportPackReport()
    if merged is None:
        from utils.generation.layers import composite_layers

        merged = composite_layers(stack, layer_images)
    for fmt in formats:
        try:
            if fmt == "png":
                path = root / f"{stem}.png"
                merged.convert("RGB").save(path)
                report.written.append(str(path))
                # per-layer pngs
                layer_dir = root / f"{stem}_layers"
                layer_dir.mkdir(exist_ok=True)
                for L in stack.sorted_layers():
                    img = layer_images.get(L.id)
                    if img is None:
                        continue
                    lp = layer_dir / f"{L.id}.png"
                    img.convert("RGBA").save(lp)
                    report.written.append(str(lp))
            elif fmt == "ora":
                from utils.generation.export_ora import write_ora

                path = write_ora(root / f"{stem}.ora", stack, layer_images, merged=merged)
                report.written.append(str(path))
            elif fmt == "psd":
                from utils.generation.export_psd import write_psd

                path = write_psd(root / f"{stem}.psd", stack, layer_images, merged=merged)
                report.written.append(str(path))
            else:
                report.errors.append(f"unknown format {fmt}")
        except Exception as exc:  # noqa: BLE001 — pack continues other formats
            report.errors.append(f"{fmt}: {exc}")
    return report
