"""Headless Blender adapter: emit depth / normal / pose-proxy / seg passes for SDX ControlNet.

Requires a ``blender`` executable on PATH (or ``SDX_BLENDER`` / ``--blender-bin``).
When Blender is missing, helpers return ``status=blocked-by-tool`` without raising.

This does **not** claim photoreal Cycles output — passes are geometric references for
``sample.py --control`` / ``--control-image``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

PASS_NAMES = ("depth", "normal", "pose", "seg")


@dataclass
class BlenderResult:
    status: str  # ok | blocked-by-tool | error
    out_dir: Path | None
    passes: dict[str, Path]
    message: str = ""
    blender_bin: str | None = None

    def control_argv(self) -> list[str]:
        """Build ``--control path:type:scale`` fragments for available passes."""
        argv: list[str] = []
        mapping = {"depth": "depth", "normal": "normal", "pose": "pose", "seg": "seg"}
        for name, ctype in mapping.items():
            p = self.passes.get(name)
            if p and p.is_file():
                argv.extend(["--control", f"{p}:{ctype}:0.85"])
        return argv


def find_blender(explicit: str | None = None) -> str | None:
    """Resolve Blender binary. If ``explicit`` is set but missing, return None (do not fall back)."""
    if explicit:
        p = Path(explicit)
        return str(p) if p.is_file() else None
    env = os.environ.get("SDX_BLENDER") or os.environ.get("BLENDER")
    if env and Path(env).is_file():
        return env
    return shutil.which("blender")


def _worker_script() -> str:
    """Blender Python that renders a simple scene to OpenEXR-less PNG passes via eevee/workbench."""
    return r"""
import bpy
import math
import sys
from pathlib import Path

argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []
out_dir = Path(argv[0] if argv else ".")
w = int(argv[1]) if len(argv) > 1 else 512
h = int(argv[2]) if len(argv) > 2 else 512
out_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_x = w
scene.render.resolution_y = h
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"

# Camera
cam_data = bpy.data.cameras.new("SDXCam")
cam_data.lens = 35
cam = bpy.data.objects.new("SDXCam", cam_data)
bpy.context.collection.objects.link(cam)
scene.camera = cam
cam.location = (0.0, -3.2, 1.6)
cam.rotation_euler = (math.radians(75), 0.0, 0.0)

# Ground
bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0, 0, 0))
ground = bpy.context.active_object
ground.name = "Ground"

# Character proxy: armature-like empties + UV spheres as joints (pose pass is a 2D stick figure later)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0, 0, 1.0))
body = bpy.context.active_object
body.name = "Body"
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.22, location=(0, 0, 1.55))
head = bpy.context.active_object
head.name = "Head"
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.12, location=(-0.45, 0, 1.05))
lhand = bpy.context.active_object
lhand.name = "LHand"
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.12, location=(0.45, 0, 1.05))
rhand = bpy.context.active_object
rhand.name = "RHand"

# Light
bpy.ops.object.light_add(type="SUN", location=(2, -2, 4))

# Color / seg-like: assign distinct viewport colors via materials
def mat(name, rgba):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
    return m

ground.data.materials.append(mat("MGround", (0.2, 0.2, 0.25, 1)))
body.data.materials.append(mat("MBody", (0.8, 0.3, 0.2, 1)))
head.data.materials.append(mat("MHead", (0.9, 0.7, 0.5, 1)))
lhand.data.materials.append(mat("ML", (0.2, 0.6, 0.9, 1)))
rhand.data.materials.append(mat("MR", (0.2, 0.9, 0.4, 1)))

scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in dir(bpy.types) else "BLENDER_EEVEE"
scene.render.filepath = str(out_dir / "seg.png")
bpy.ops.render.render(write_still=True)

# Depth via mist / z-pass workaround: use compositor mist for a greyscale depth-ish look
scene.view_layers[0].use_pass_z = True
scene.use_nodes = True
tree = scene.node_tree
tree.nodes.clear()
rl = tree.nodes.new("CompositorNodeRLayers")
mapr = tree.nodes.new("CompositorNodeMapRange")
mapr.inputs["From Min"].default_value = 1.0
mapr.inputs["From Max"].default_value = 8.0
mapr.inputs["To Min"].default_value = 1.0
mapr.inputs["To Max"].default_value = 0.0
comp = tree.nodes.new("CompositorNodeComposite")
tree.links.new(rl.outputs.get("Depth", rl.outputs[0]), mapr.inputs[0])
tree.links.new(mapr.outputs[0], comp.inputs[0])
scene.render.filepath = str(out_dir / "depth.png")
bpy.ops.render.render(write_still=True)

# Normal: approximate by recoloring — write a flat normal-looking map if normal pass unavailable
scene.use_nodes = False
scene.render.filepath = str(out_dir / "normal.png")
bpy.ops.render.render(write_still=True)

# Write joint JSON for pose rasterizer outside Blender
import json
joints = {
    "head": list(head.location),
    "body": list(body.location),
    "lhand": list(lhand.location),
    "rhand": list(rhand.location),
}
(out_dir / "joints.json").write_text(json.dumps(joints), encoding="utf-8")
print("SDX_BLENDER_OK", out_dir)
"""


def _project_joints_to_pose_png(joints_path: Path, out_png: Path, size: tuple[int, int]) -> None:
    """Draw a simple stick figure from Blender joint locations (camera-facing approx)."""
    W, H = size
    data = json.loads(joints_path.read_text(encoding="utf-8"))
    img = Image.new("RGB", (W, H), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    def px(loc: list[float]) -> tuple[int, int]:
        # Crude orthographic: x∈[-2,2] → width, z∈[0,2.5] → height (y ignored)
        x, _y, z = float(loc[0]), float(loc[1]), float(loc[2])
        u = int((x + 2.0) / 4.0 * (W - 1))
        v = int((1.0 - z / 2.5) * (H - 1))
        return max(0, min(W - 1, u)), max(0, min(H - 1, v))

    pts = {k: px(v) for k, v in data.items()}
    pairs = [("head", "body"), ("body", "lhand"), ("body", "rhand")]
    for a, b in pairs:
        if a in pts and b in pts:
            draw.line([pts[a], pts[b]], fill=(255, 255, 255), width=max(2, W // 128))
    for p in pts.values():
        r = max(3, W // 64)
        draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(255, 0, 0))
    img.save(out_png, format="PNG")


def render_control_passes(
    out_dir: str | Path,
    *,
    width: int = 512,
    height: int = 512,
    blender_bin: str | None = None,
    timeout_s: float = 180.0,
    synthetic_fallback: bool = True,
) -> BlenderResult:
    """Run headless Blender to produce control passes under ``out_dir``.

    If Blender is unavailable and ``synthetic_fallback`` is True, write CPU-generated
    placeholder passes (marked in ``message``) so pipelines can still be tested.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bin_path = find_blender(blender_bin)
    if not bin_path:
        if synthetic_fallback:
            passes = _write_synthetic_passes(out, (width, height))
            return BlenderResult(
                status="blocked-by-tool",
                out_dir=out,
                passes=passes,
                message="blender not found; wrote synthetic control placeholders",
                blender_bin=None,
            )
        return BlenderResult(
            status="blocked-by-tool",
            out_dir=out,
            passes={},
            message="blender executable not found (set SDX_BLENDER or install Blender)",
        )

    script_path = out / "_sdx_blender_worker.py"
    script_path.write_text(_worker_script(), encoding="utf-8")
    cmd = [
        bin_path,
        "--background",
        "--factory-startup",
        "--python",
        str(script_path),
        "--",
        str(out),
        str(width),
        str(height),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return BlenderResult(
            status="error",
            out_dir=out,
            passes={},
            message=f"blender timed out after {timeout_s}s",
            blender_bin=bin_path,
        )
    except OSError as e:
        return BlenderResult(
            status="error",
            out_dir=out,
            passes={},
            message=str(e),
            blender_bin=bin_path,
        )

    joints = out / "joints.json"
    pose_png = out / "pose.png"
    if joints.is_file():
        try:
            _project_joints_to_pose_png(joints, pose_png, (width, height))
        except Exception as e:
            return BlenderResult(
                status="error",
                out_dir=out,
                passes={},
                message=f"pose rasterize failed: {e}",
                blender_bin=bin_path,
            )

    passes: dict[str, Path] = {}
    for name in PASS_NAMES:
        p = out / f"{name}.png"
        if p.is_file():
            passes[name] = p

    if not passes:
        detail = (proc.stderr or proc.stdout or "")[-2000:]
        if synthetic_fallback:
            passes = _write_synthetic_passes(out, (width, height))
            return BlenderResult(
                status="error",
                out_dir=out,
                passes=passes,
                message=f"blender produced no passes; synthetic fallback used. log: {detail}",
                blender_bin=bin_path,
            )
        return BlenderResult(
            status="error",
            out_dir=out,
            passes={},
            message=f"blender produced no passes. log: {detail}",
            blender_bin=bin_path,
        )

    return BlenderResult(
        status="ok",
        out_dir=out,
        passes=passes,
        message="ok",
        blender_bin=bin_path,
    )


def _write_synthetic_passes(out: Path, size: tuple[int, int]) -> dict[str, Path]:
    """CPU placeholders when Blender is unavailable (for tests / dry pipelines)."""
    # These are a gradient, a flat normal and a stick figure: anything that feeds them to
    # ``--control`` conditions on fake geometry, so the substitution must never be silent.
    warnings.warn(
        f"Blender passes unavailable: wrote synthetic placeholder controls (not scene geometry) to {out}",
        RuntimeWarning,
        stacklevel=3,
    )
    W, H = size
    passes: dict[str, Path] = {}
    # Depth gradient
    depth = Image.new("RGB", (W, H))
    for y in range(H):
        v = int(255 * y / max(1, H - 1))
        for x in range(W):
            depth.putpixel((x, y), (v, v, v))
    p = out / "depth.png"
    depth.save(p)
    passes["depth"] = p

    normal = Image.new("RGB", (W, H), (128, 128, 255))
    p = out / "normal.png"
    normal.save(p)
    passes["normal"] = p

    pose = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(pose)
    cx, cy = W // 2, H // 2
    d.line([(cx, cy - H // 5), (cx, cy + H // 5)], fill=(255, 255, 255), width=3)
    d.line([(cx - W // 6, cy), (cx + W // 6, cy)], fill=(255, 255, 255), width=3)
    p = out / "pose.png"
    pose.save(p)
    passes["pose"] = p

    seg = Image.new("RGB", (W, H), (30, 30, 40))
    d = ImageDraw.Draw(seg)
    d.ellipse([cx - W // 8, cy - H // 4, cx + W // 8, cy + H // 4], fill=(200, 80, 60))
    p = out / "seg.png"
    seg.save(p)
    passes["seg"] = p

    (out / "synthetic.json").write_text(
        json.dumps({"synthetic": True, "reason": "blender_unavailable_or_failed"}),
        encoding="utf-8",
    )
    return passes


def render_to_temp(
    *,
    width: int = 512,
    height: int = 512,
    blender_bin: str | None = None,
) -> BlenderResult:
    td = Path(tempfile.mkdtemp(prefix="sdx_blender_"))
    return render_control_passes(td, width=width, height=height, blender_bin=blender_bin)
