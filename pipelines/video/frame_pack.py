"""Video frame pack v0: extract/write numbered frames and rebuild a simple mp4-less zip.

Does not depend on ffmpeg being present for PNG sequences; optional ffmpeg note in report.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass
class FramePackReport:
    frame_count: int
    dir: str
    artifacts: list[str] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_count": self.frame_count,
            "dir": self.dir,
            "artifacts": list(self.artifacts),
            "message": self.message,
        }


def write_frame_sequence(
    frames: list[Image.Image],
    out_dir: str | Path,
    *,
    prefix: str = "frame",
    start: int = 0,
) -> FramePackReport:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for i, fr in enumerate(frames):
        p = root / f"{prefix}_{start + i:05d}.png"
        fr.convert("RGB").save(p)
        paths.append(str(p))
    return FramePackReport(frame_count=len(paths), dir=str(root), artifacts=paths)


def zip_frame_sequence(frame_dir: str | Path, zip_path: str | Path, *, pattern: str = "frame_*.png") -> Path:
    root = Path(frame_dir)
    out = Path(zip_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(root.glob(pattern)):
            zf.write(p, arcname=p.name)
    return out


def load_frame_sequence(frame_dir: str | Path, *, pattern: str = "frame_*.png") -> list[Image.Image]:
    root = Path(frame_dir)
    return [Image.open(p).convert("RGB") for p in sorted(root.glob(pattern))]
