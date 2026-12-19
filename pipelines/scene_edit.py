"""Genesis Challenge B: one world state drives image, geometry and audio; move one object.

Why this exists: ``layers.move_layer`` shifts pixels and refreshes a 2D drop-shadow stub, but
nothing ties that move to where the object is in 3D or to what the scene sounds like, so the
modalities drift apart on the first edit. Here every output is *derived* from one ``WorldState``
(pose in ``WorldObject.meta["pose"]``). An edit is a world change made inside a
``GenerationTransaction``, and only the outputs the layer graph says depend on the edited object
are re-rendered.

The transaction commits only if checks measured from the rendered pixels and samples pass:

* incremental update == full re-render, byte for byte (the dependency map is complete);
* outside the moved object's old and new footprints the composite is byte-identical;
* sprite centroid == camera projection, and the sphere touches its own shadow (image <-> geometry);
* stem arrival delay, level and equal-power pan match distance and azimuth (audio <-> geometry);
* the object is heard on the side it is seen (image <-> audio);
* the moved sphere does not interpenetrate another one (physics).

Deliberately a deterministic renderer: spheres resting on a floor, a pinhole camera, overhead
light, inverse-distance sound. It is the contract and harness a learned renderer must pass, not
a claim about image quality. The full-render audit runs on every move here; a costly renderer
would sample it. Audio is a snapshot per world state: a source moving during the clip
(time-varying pan, Doppler) is not modelled.
"""

from __future__ import annotations

import math
import zlib
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image
from utils.audio.stereo import pan_mono
from utils.generation.conservation import measure_conservation
from utils.generation.layers import composite_layers
from utils.world.schema import Layer, LayerStack, WorldObject, WorldState
from utils.world.transactions import GenerationTransaction, TransactionError

SPEED_OF_SOUND = 343.0  # m/s, dry air at about 20 °C
NEAR_M = 0.5  # closest gap allowed between the camera and the front of a sphere
BURST_S = 0.25  # each sounding object emits one noise burst; broadband keeps the delay unambiguous


@dataclass(frozen=True)
class Camera:
    """Pinhole at ``(0, height_m, 0)`` looking down +z with no tilt. Also the listener."""

    width: int = 256
    height: int = 192
    focal_px: float = 180.0
    height_m: float = 1.0
    sample_rate: int = 16_000
    seconds: float = 0.5

    def project(self, x: float, y: float, z: float) -> tuple[float, float]:
        return self.width / 2 + self.focal_px * x / z, self.height / 2 + self.focal_px * (self.height_m - y) / z


def ball(
    oid: str,
    *,
    x: float,
    z: float,
    radius: float,
    rgb: tuple[int, int, int],
    sound: bool = False,
    y: float | None = None,
) -> WorldObject:
    """A sphere, ``x`` right and ``z`` away in metres. Resting on the floor unless ``y`` (centre height) is given."""
    pose = {"x": x, "z": z, "radius": radius} | ({} if y is None else {"y": y})
    return WorldObject(
        id=oid,
        semantic_class="prop",
        label=f"{oid} sphere",
        meta={"pose": pose, "rgb": list(rgb), "sound": sound},
    )


def demo_world() -> WorldState:
    """Red (sounding) starts far left, behind green's depth; blue sounds too and never moves."""
    return WorldState(
        [
            ball("red", x=-1.2, z=5.0, radius=0.35, rgb=(210, 60, 50), sound=True),
            ball("green", x=0.3, z=4.4, radius=0.45, rgb=(70, 160, 80)),
            ball("blue", x=1.0, z=2.6, radius=0.25, rgb=(60, 90, 200), sound=True),
        ]
    )


def demo_path(steps: int) -> list[tuple[float, float]]:
    """Evenly spaced positions that bring red forward, then right, passing in front of green."""
    pts = np.array([(-1.2, 5.0), (-0.6, 3.4), (0.55, 3.4)])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.linspace(0.0, arc[-1], steps + 1)[1:]
    return [(float(np.interp(v, arc, pts[:, 0])), float(np.interp(v, arc, pts[:, 1]))) for v in s]


@dataclass
class Scene:
    camera: Camera
    world: WorldState
    stack: LayerStack
    images: dict[str, Image.Image] = field(default_factory=dict)
    stems: dict[str, np.ndarray] = field(default_factory=dict)

    def composite(self) -> Image.Image:
        return composite_layers(self.stack, self.images)

    def mix(self) -> np.ndarray:
        out = np.zeros((2, round(self.camera.seconds * self.camera.sample_rate)), dtype=np.float32)
        for oid in sorted(self.stems):
            out += self.stems[oid]
        return out


@dataclass
class EditReport:
    transaction: GenerationTransaction
    rendered: list[str]  # nodes the incremental path re-drew
    full_nodes: int  # nodes a from-scratch render draws

    @property
    def ok(self) -> bool:
        return self.transaction.status == "committed"

    @property
    def checks(self) -> dict[str, dict[str, Any]]:
        return (self.transaction.verification or {}).get("checks", {})


def _obj(world: WorldState, oid: str | None) -> WorldObject:
    obj = world.by_id(oid or "")
    if obj is None:
        raise KeyError(oid)
    return obj


def _pose(obj: WorldObject) -> tuple[float, float, float]:
    p = obj.meta["pose"]
    return float(p["x"]), float(p["z"]), float(p["radius"])


def _centre(obj: WorldObject) -> tuple[float, float, float]:
    """Sphere centre (x, y, z): ``pose["y"]`` when raised off the floor, else resting (y == radius)."""
    x, z, r = _pose(obj)
    return x, float(obj.meta["pose"].get("y", r)), z


def _spread(r: float, y: float) -> float:
    """Shadow growth with height: 1 when resting, wider and fainter as the sphere rises. Illustrative."""
    return 1.0 + (y - r) / (4.0 * r)


def _check_pose(cam: Camera, oid: str, x: float, z: float, r: float, y: float | None = None) -> None:
    """v0 keeps each sphere and its shadow fully in frame, so every check can see all of it."""
    y = r if y is None else y
    if not (r > 0 and z - r >= NEAR_M and y >= r):
        raise ValueError(
            f"{oid}: need radius > 0, the sphere at least {NEAR_M} m in front of the camera and not below the floor"
        )
    u, v = cam.project(x, y, z)
    rho = cam.focal_px * r / z
    contact = cam.project(x, 0.0, z)[1]
    s = _spread(r, y)
    b = cam.focal_px * cam.height_m * r / z**2
    if u - 2 * s * rho < 0 or u + 2 * s * rho > cam.width or v - rho - 1 < 0 or contact + 2 * s * b > cam.height:
        raise ValueError(f"{oid}: sphere or shadow would leave the {cam.width}x{cam.height} frame")
    if math.dist((x, y, z), (0.0, cam.height_m, 0.0)) / SPEED_OF_SOUND + BURST_S > cam.seconds:
        raise ValueError(f"{oid}: too far away for its sound to arrive within the clip")


def _grid(cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0 : cam.height, 0 : cam.width].astype(np.float64) + 0.5  # pixel centres
    return xx, yy


def _rgba(rgb: np.ndarray, alpha: np.ndarray) -> Image.Image:
    px = np.dstack([np.clip(np.round(rgb), 0, 255), np.round(alpha * 255.0)]).astype(np.uint8)
    return Image.fromarray(px, "RGBA")


def background_rgba(cam: Camera) -> Image.Image:
    """Wall above the horizon, floor below it, darkening towards the camera."""
    yy = np.arange(cam.height, dtype=np.float64)[:, None] + 0.5
    t = np.clip((yy - cam.height / 2) / (cam.height / 2), 0.0, 1.0)
    rows = np.where(
        (yy < cam.height / 2)[..., None],
        [206.0, 200.0, 190.0],
        np.array([150.0, 120.0, 92.0]) * (1 - 0.35 * t)[..., None],
    )
    rgb = np.broadcast_to(rows, (cam.height, cam.width, 3))
    return _rgba(rgb, np.ones((cam.height, cam.width)))


def sphere_rgba(cam: Camera, obj: WorldObject) -> Image.Image:
    _, z, r = _pose(obj)
    u, v = cam.project(*_centre(obj))
    rho = cam.focal_px * r / z  # weak perspective: one scale per object
    xx, yy = _grid(cam)
    dx, dy = (xx - u) / rho, (yy - v) / rho
    d = np.hypot(dx, dy)
    alpha = np.clip(rho * (1.0 - d) + 0.5, 0.0, 1.0)  # about one pixel of anti-aliased rim
    nz = np.sqrt(np.clip(1.0 - d * d, 0.0, 1.0))
    # Lambert from the upper left, plus ambient so the far side keeps its colour.
    shade = 0.35 + 0.65 * np.clip(-0.45 * dx - 0.55 * dy + 0.70 * nz, 0.0, 1.0)
    return _rgba(np.asarray(obj.meta["rgb"], dtype=np.float64) * shade[..., None], alpha)


def shadow_rgba(cam: Camera, obj: WorldObject) -> Image.Image:
    """Overhead light: a floor disc of the sphere's radius under it, in perspective.

    A raised sphere's shadow spreads and fades, keeping its total darkening; resting, it is the contact disc.
    """
    x, z, r = _pose(obj)
    spread = _spread(r, _centre(obj)[1])
    u, v = cam.project(x, 0.0, z)
    a = spread * cam.focal_px * r / z
    b = spread * cam.focal_px * cam.height_m * r / z**2  # the floor foreshortens along depth
    xx, yy = _grid(cam)
    alpha = 0.55 / spread**2 * np.exp(-2.0 * (((xx - u) / a) ** 2 + ((yy - v) / b) ** 2))
    return _rgba(np.zeros(xx.shape + (3,)), alpha)


def _render_layer(cam: Camera, world: WorldState, layer: Layer) -> Image.Image:
    if layer.kind == "background":
        return background_rgba(cam)
    return (sphere_rgba if layer.kind == "semantic" else shadow_rgba)(cam, _obj(world, layer.object_id))


def _burst(obj: WorldObject, cam: Camera) -> np.ndarray:
    n = round(BURST_S * cam.sample_rate)
    rng = np.random.default_rng(zlib.crc32(obj.id.encode()))  # stable across processes, unlike hash()
    return 0.25 * rng.standard_normal(n) * np.hanning(n)


def _distance(cam: Camera, obj: WorldObject) -> float:
    return math.dist(_centre(obj), (0.0, cam.height_m, 0.0))


def _stem(cam: Camera, obj: WorldObject) -> np.ndarray | None:
    if not obj.meta.get("sound"):
        return None
    x, z, _ = _pose(obj)
    dist = _distance(cam, obj)
    burst = _burst(obj, cam)
    mono = np.zeros(round(cam.seconds * cam.sample_rate))
    start = round(dist / SPEED_OF_SOUND * cam.sample_rate)
    mono[start : start + burst.size] = burst / max(dist, 1.0)  # inverse distance, clamped inside 1 m
    return pan_mono(mono, pan=x / math.hypot(x, z))  # pan = sin(azimuth)


def _bbox(cam: Camera, obj: WorldObject) -> list[int]:
    _, z, r = _pose(obj)
    u, v = cam.project(*_centre(obj))
    reach = cam.focal_px * r / z + 0.5  # include the anti-aliased rim
    return [math.floor(u - reach), math.floor(v - reach), math.ceil(u + reach), math.ceil(v + reach)]


def _restack(scene: Scene) -> None:
    """Background 0, floor shadows 1, spheres from 2 in painter's order.

    Sorting by power distance (squared distance to the centre minus radius squared) gives a
    correct visibility order for disjoint spheres; plain centre distance does not.
    """
    eye = np.array([0.0, scene.camera.height_m, 0.0])

    def power(o: WorldObject) -> float:
        r = _pose(o)[2]
        return float(np.sum((np.array(_centre(o)) - eye) ** 2) - r * r)

    rank = {o.id: i for i, o in enumerate(sorted(scene.world.objects, key=lambda o: (-power(o), o.id)))}
    for layer in scene.stack.layers:
        if layer.kind == "semantic":
            layer.z_index = 2 + rank[layer.object_id or ""]


def build(world: WorldState, camera: Camera | None = None) -> Scene:
    """Render every output from scratch. Writes each object's 2D ``bbox`` back from its pose."""
    cam = camera or Camera()
    layers = [Layer(id="background", name="Background", kind="background")]
    for o in world.objects:
        _check_pose(cam, o.id, *_pose(o), y=_centre(o)[1])
        o.bbox = _bbox(cam, o)
        layers.append(Layer(id=f"shadow:{o.id}", name=f"{o.label} shadow", kind="shadow", object_id=o.id, z_index=1))
        layers.append(Layer(id=f"sprite:{o.id}", name=o.label, object_id=o.id, deps=[f"shadow:{o.id}"]))
    scene = Scene(cam, world, LayerStack(cam.width, cam.height, layers))
    for layer in layers:
        scene.images[layer.id] = _render_layer(cam, world, layer)
    for o in world.objects:
        stem = _stem(cam, o)
        if stem is not None:
            scene.stems[o.id] = stem
    _restack(scene)
    return scene


def _rerender(scene: Scene, oid: str) -> list[str]:
    """Re-draw the moved object's sprite and whatever the layer graph says depends on it."""
    sprite = f"sprite:{oid}"
    todo = [sprite, *scene.stack.mark_deps_dirty(sprite)]
    by_id = {layer.id: layer for layer in scene.stack.layers}
    for lid in todo:
        scene.images[lid] = _render_layer(scene.camera, scene.world, by_id[lid])
        by_id[lid].dirty_deps = False
    obj = _obj(scene.world, oid)
    obj.bbox = _bbox(scene.camera, obj)
    _restack(scene)
    stem = _stem(scene.camera, obj)
    if stem is not None:
        scene.stems[oid] = stem
        todo.append(f"stem:{oid}")
    return todo


def _alpha(img: Image.Image) -> np.ndarray:
    return np.asarray(img)[..., 3]


def _alpha_stats(img: Image.Image) -> tuple[float, float, float]:
    """Alpha-weighted centroid (pixel-centre coordinates) and covered area, from pixels only."""
    a = _alpha(img).astype(np.float64)
    ys, xs = np.nonzero(a)
    w = a[ys, xs]
    return float(w @ (xs + 0.5) / w.sum()), float(w @ (ys + 0.5) / w.sum()), float(w.sum() / 255.0)


def _heard(stem: np.ndarray, burst: np.ndarray) -> tuple[int, float, float]:
    """Arrival delay, level and pan measured from the stem itself."""
    left, right = stem.astype(np.float64)
    delay = int(np.argmax(np.correlate(left + right, burst, mode="valid")))
    level = math.sqrt(float(np.sum(left**2 + right**2) / np.sum(burst**2)))
    pan = math.atan2(math.sqrt(float(np.sum(right**2))), math.sqrt(float(np.sum(left**2)))) / (math.pi / 4) - 1
    return delay, level, pan


def _collisions(world: WorldState, oid: str) -> list[str]:
    obj = _obj(world, oid)
    r = _pose(obj)[2]
    return [o.id for o in world.objects if o.id != oid and math.dist(_centre(obj), _centre(o)) < r + _pose(o)[2]]


def _mismatches(a: Scene, b: Scene) -> list[str]:
    za = {layer.id: layer.z_index for layer in a.stack.layers}
    zb = {layer.id: layer.z_index for layer in b.stack.layers}
    bad = [lid for lid in za if a.images[lid].tobytes() != b.images[lid].tobytes()]
    bad += [f"zorder:{lid}" for lid in za if za[lid] != zb[lid]]
    bad += [f"bbox:{o.id}" for o in a.world.objects if o.bbox != _obj(b.world, o.id).bbox]
    bad += [
        f"stem:{k}"
        for k in a.stems.keys() | b.stems.keys()
        if k not in a.stems or k not in b.stems or not np.array_equal(a.stems[k], b.stems[k])
    ]
    if a.composite().tobytes() != b.composite().tobytes():
        bad.append("composite")
    return sorted(bad)


def _checks(scene: Scene, oid: str, before: Image.Image, old: dict[str, Image.Image]) -> dict[str, dict[str, Any]]:
    cam, obj = scene.camera, _obj(scene.world, oid)
    x, z, _ = _pose(obj)
    sprite, shadow = scene.images[f"sprite:{oid}"], scene.images[f"shadow:{oid}"]
    u, v, area = _alpha_stats(sprite)
    shadow_v = _alpha_stats(shadow)[1]
    pu, pv = cam.project(*_centre(obj))
    ys, xs = np.nonzero(_alpha(sprite))
    x0, y0, x1, y1 = obj.bbox or (0, 0, 0, 0)
    in_box = bool(x0 <= xs.min() and xs.max() < x1 and y0 <= ys.min() and ys.max() < y1)
    # The sphere's lowest point must sit on the centre of its floor shadow: no floating, no sinking.
    bottom = v + math.sqrt(area / math.pi)
    hits = _collisions(scene.world, oid)
    out: dict[str, dict[str, Any]] = {
        "projection": {
            "ok": abs(u - pu) < 0.25 and abs(v - pv) < 0.25 and in_box,
            "seen": [u, v],
            "projected": [pu, pv],
        },
        "rests_on_shadow": {"ok": abs(bottom - shadow_v) < 0.5, "bottom": bottom, "shadow": shadow_v},
        "no_interpenetration": {"ok": not hits, "hits": hits},
    }
    if oid in scene.stems:
        delay, level, pan = _heard(scene.stems[oid], _burst(obj, cam))
        dist = _distance(cam, obj)
        expect = (round(dist / SPEED_OF_SOUND * cam.sample_rate), 1.0 / max(dist, 1.0), x / math.hypot(x, z))
        out["audio_geometry"] = {
            "ok": delay == expect[0] and abs(level - expect[1]) < 1e-4 and abs(pan - expect[2]) < 1e-4,
            "delay": delay,
            "level": level,
            "pan": pan,
            "expected": list(expect),
        }
        out["heard_where_seen"] = {"ok": abs(pan) < 1e-3 or (u - cam.width / 2) * pan > 0}
    footprint = np.zeros((cam.height, cam.width), dtype=bool)
    for img in (*old.values(), sprite, shadow):
        footprint |= _alpha(img) > 0
    kept = measure_conservation(before, scene.composite(), footprint, threshold=0.0)
    out["conservation"] = {"ok": kept.ok, "protected_mae": kept.protected_mae}
    bad = _mismatches(scene, build(deepcopy(scene.world), cam))
    out["matches_full_render"] = {"ok": not bad, "mismatched": bad}
    return out


def _snapshot(scene: Scene) -> dict[str, Any]:
    return {o.id: o.to_dict() for o in scene.world.objects} | {"camera": asdict(scene.camera)}


def move(scene: Scene, oid: str, x: float, z: float) -> EditReport:
    """Move one sphere along the floor. Commits only if every check passes; otherwise rolls back."""
    obj = _obj(scene.world, oid)
    if "position" in obj.locks:
        raise TransactionError(f"{oid} is position-locked")
    _check_pose(scene.camera, oid, x, z, _pose(obj)[2], y=obj.meta["pose"].get("y"))
    tx = GenerationTransaction(
        target=oid,
        operation="move",
        payload={"x": x, "z": z},
        protected=[o.id for o in scene.world.objects if o.id != oid] + ["camera"],
        expected_effects=[f"sprite:{oid}", f"shadow:{oid}", f"stem:{oid}", "zorder", "composite", "mix"],
    )
    tx.begin(_snapshot(scene))
    # Rollback state. Renders replace images and stems rather than mutating them, so references suffice.
    old_meta, old_bbox, old_stem = deepcopy(obj.meta), obj.bbox, scene.stems.get(oid)
    old_images = {layer.id: scene.images[layer.id] for layer in scene.stack.layers if layer.object_id == oid}
    old_z = {layer.id: layer.z_index for layer in scene.stack.layers}
    before = scene.composite()
    obj.meta = {**obj.meta, "pose": {**obj.meta["pose"], "x": x, "z": z}}
    rendered = _rerender(scene, oid)
    checks = _checks(scene, oid, before, old_images)
    tx.verify(ok=all(c["ok"] for c in checks.values()), details={"checks": checks}, candidate=_snapshot(scene))
    if tx.status == "verified":
        tx.commit()
    else:
        tx.roll_back()
        obj.meta, obj.bbox = old_meta, old_bbox
        scene.images.update(old_images)
        if old_stem is not None:
            scene.stems[oid] = old_stem
        for layer in scene.stack.layers:
            layer.z_index, layer.dirty_deps = old_z[layer.id], False
    return EditReport(tx, rendered, len(scene.stack.layers) + len(scene.stems))


def animate(scene: Scene, oid: str, path: list[tuple[float, float]]) -> tuple[list[Image.Image], list[EditReport]]:
    """Video as a sequence of verified edits: one committed move per frame, stopping at a failure."""
    frames, reports = [], []
    for x, z in path:
        reports.append(move(scene, oid, x, z))
        if not reports[-1].ok:
            break
        frames.append(scene.composite())
    return frames, reports
