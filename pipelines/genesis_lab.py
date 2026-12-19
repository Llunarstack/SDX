"""SDX Genesis lab: is a persistent, editable world a better generator input than a flat caption? (toy scale)

The V15 roadmap proposes treating an image as one rendered observation of a world the model keeps, edits and
re-renders. This lab is the first falsifiable test of that idea; its acceptance criteria were written into
``docs/genesis/GENESIS_POC.md`` before any training. CLI: ``genesis lab make|train|eval``.

* **Scenes.** 2-6 spheres (palette colour, radius, floor position) under one fixed directional light, seen from a
  five-view camera orbit and rendered at 64x64 by the deterministic ``pipelines.scene_edit`` renderer (its shaded
  spheres, soft floor shadows, layer stack and painter's order), with per-sphere and per-shadow masks. Paired
  interventions (recolour one sphere, move one sphere, orbit the camera) are rendered from the same world as ground
  truth. Every scene is a pure function of its seed.
* **Two conditionings, same facts, same compute.** ``entity``: one token per sphere (persistent slot, colour,
  radius, 3D position) plus a camera token. ``caption``: the same facts flattened to one token per attribute and
  bound to their sphere only by sequence position, the way a text caption binds words. Both feed the same token mixer
  and the same ``DiT_Text`` backbone; for a given seed both runs see identical batches, noise and flow times.
* **Measured from pixels.** All images of an intervention pair are generated from the same noise. Edit locality,
  shadow consistency, viewpoint accuracy and counting are read off the generated pixels by a colour segmenter and a
  shadow detector that the tests check against the renderer's own masks.

A win here licenses a larger experiment. It is not evidence about natural images.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from diffusion.flow_matching import flow_matching_per_sample_losses, flow_time_to_index
from models.dit_text import DiT_Text
from scipy.ndimage import binary_dilation
from utils.world.schema import WorldState

from pipelines.scene_edit import Camera, background_rgba, ball, build, shadow_rgba

RES = 64
# scene_edit's pinhole has no tilt and puts the horizon mid-frame. Rendering 160 rows and keeping the 64 just below
# the horizon is the same pinhole with its sensor shifted down: the floor fills the frame and no maths changes.
CAMERA = Camera(width=RES, height=160, focal_px=60.0, height_m=2.2)
TOP = CAMERA.height // 2 - 4  # first kept row: four rows of wall, then floor
PIVOT_Z = 4.2  # the orbit turns about the vertical axis through (0, 0, PIVOT_Z)
DISC_M = 1.4  # sphere centres stay within this distance of that axis
RADIUS_M = (0.3, 0.5)
VIEWS_DEG = (-40, -20, 0, 20, 40)
# Floor offset of a shadow per metre of height, world frame (light from the upper left, behind the scene). Kept
# below 1 so scene_edit's round shadow (one radius across) still covers the contact point: spheres look grounded.
LIGHT = (0.7, -0.35)
PALETTE = ((220, 50, 40), (50, 170, 70), (50, 80, 220), (230, 200, 40), (40, 190, 200), (200, 60, 190), (240, 120, 20))
MAX_SPHERES = 6
GAP_M = 0.05  # floor clearance between spheres
MIN_MOVE_M = 0.6  # a move edit relocates its sphere at least this far
SHADOW_ALPHA = 0.2  # a floor pixel is in shadow when darkened by at least this fraction
MIN_VISIBLE_PX = 16  # every sphere of a valid scene shows this many pixels and at least half its disc
MIN_DETECT_PX = 6  # the segmenter reports a colour from this many pixels up
CHROMA_TOL = 0.1  # chromaticity distance within which a pixel is read as a palette colour
EDIT_TOL_PX = 3.0  # an edited sphere counts as placed when its centroid is this close to the truth
EDITS = ("color", "move", "view")
CONDITIONS = ("base", *EDITS)
CONDITIONINGS = ("entity", "caption")
NUM_TIMESTEPS = 1000
FOURIER = 9  # features per scalar: the value plus sin/cos at four octaves


@dataclass(frozen=True)
class Sphere:
    """One persistent entity in world coordinates (metres): palette index, radius, floor position. It rests on y=0."""

    color: int
    radius: float
    x: float
    z: float


@dataclass(frozen=True)
class LabScene:
    """A world plus the camera observing it. A sphere's index in ``spheres`` is its persistent id."""

    spheres: tuple[Sphere, ...]
    view: int  # index into VIEWS_DEG


@dataclass(frozen=True)
class Render:
    image: np.ndarray  # (RES, RES, 3) uint8
    objects: np.ndarray  # (N, RES, RES) bool: pixels where sphere i is the visible surface
    shadows: (
        np.ndarray
    )  # (N, RES, RES) bool: floor pixels sphere i's shadow darkens >= SHADOW_ALPHA, not under a sphere
    support: np.ndarray  # (N, RES, RES) bool: every pixel sphere i or its shadow touches at all, occluded or not


# ---------------------------------------------------------------------------------------------- scenes and rendering


def _turn(x: float, z: float, view: int, pivot: float = PIVOT_Z) -> tuple[float, float]:
    """World floor coordinates -> camera frame for orbit view ``view`` (``pivot=0`` turns a direction instead)."""
    t = math.radians(VIEWS_DEG[view])
    dz = z - pivot
    return math.cos(t) * x - math.sin(t) * dz, math.sin(t) * x + math.cos(t) * dz + pivot


def _in_frame(x: float, z: float, r: float, sx: float, sz: float) -> bool:
    """Sphere disc and shadow support (its alpha rounds to 0 past 1.7 semi-axes) inside the kept window."""
    f, h = CAMERA.focal_px, CAMERA.height_m
    u, v = CAMERA.project(x, r, z)
    rho = f * r / z + 1
    us, vs = CAMERA.project(sx, 0.0, sz)
    a, b = 1.7 * f * r / sz, 1.7 * f * h * r / sz**2
    sphere_in = rho <= u <= RES - rho and TOP + rho <= v <= TOP + RES - rho
    return sphere_in and a <= us <= RES - a and TOP + b <= vs <= TOP + RES - b


def render(scene: LabScene) -> Render:
    """Ground-truth image and masks. Raises ValueError when a sphere or its shadow would leave the frame."""
    n = len(scene.spheres)
    if not 1 <= n <= MAX_SPHERES or not 0 <= scene.view < len(VIEWS_DEG):
        raise ValueError(f"need 1-{MAX_SPHERES} spheres and a view index below {len(VIEWS_DEG)}")
    lx, lz = _turn(*LIGHT, scene.view, pivot=0.0)  # the light is fixed in the world, so it turns with the view
    objs, shadows = [], []
    for i, s in enumerate(scene.spheres):
        x, z = _turn(s.x, s.z, scene.view)
        sx, sz = x + lx * s.radius, z + lz * s.radius  # where the light drops the centre's shadow
        if not _in_frame(x, z, s.radius, sx, sz):
            raise ValueError(f"sphere {i} or its shadow leaves the {RES}x{RES} frame")
        objs.append(ball(str(i), x=x, z=z, radius=s.radius, rgb=PALETTE[s.color]))
        shadows.append(shadow_rgba(CAMERA, ball(str(i), x=sx, z=sz, radius=s.radius, rgb=(0, 0, 0))))
    world = build(WorldState(objs), CAMERA)  # scene_edit: pose checks, layers, painter's order
    for i, img in enumerate(shadows):
        world.images[f"shadow:{i}"] = img  # scene_edit drops shadows straight down; here they follow the light
    rows = slice(TOP, TOP + RES)
    sprite = np.stack([np.asarray(world.images[f"sprite:{i}"])[rows, :, 3] for i in range(n)])
    shade = np.stack([np.asarray(img)[rows, :, 3] for img in shadows])
    depth = {layer.object_id: layer.z_index for layer in world.stack.layers if layer.kind == "semantic"}
    covered = sprite >= 128
    nearer = [[depth[str(j)] > depth[str(i)] for j in range(n)] for i in range(n)]
    return Render(
        image=np.asarray(world.composite())[rows].copy(),
        objects=np.stack([covered[i] & ~covered[nearer[i]].any(0) for i in range(n)]),
        shadows=(shade >= round(SHADOW_ALPHA * 255)) & ~covered.any(0),
        support=(sprite > 0) | (shade > 0),
    )


def _clear(a: Sphere, b: Sphere) -> bool:
    return math.dist((a.x, a.z), (b.x, b.z)) >= a.radius + b.radius + GAP_M


def _valid(scene: LabScene) -> Render | None:
    """The render, if the spheres keep clear of each other, stay in frame and each shows half its disc or more."""
    s = scene.spheres
    if not all(_clear(a, b) for i, a in enumerate(s) for b in s[i + 1 :]):
        return None
    try:
        out = render(scene)
    except ValueError:
        return None
    for i, sp in enumerate(s):
        disc = math.pi * (CAMERA.focal_px * sp.radius / _turn(sp.x, sp.z, scene.view)[1]) ** 2
        if out.objects[i].sum() < max(MIN_VISIBLE_PX, disc / 2):
            return None
    return out


def _place(rng: np.random.Generator, sphere: Sphere) -> Sphere:
    a, d = rng.uniform(0.0, 2 * math.pi), DISC_M * math.sqrt(rng.uniform())  # uniform over the disc
    return replace(sphere, x=float(d * math.cos(a)), z=float(PIVOT_Z + d * math.sin(a)))


def sample_scene(rng: np.random.Generator, *, n: int | None = None, max_tries: int = 500) -> tuple[LabScene, Render]:
    """A random valid scene and its render. The sphere count (2-6 unless given) is drawn once so rejection cannot
    skew it.

    Spheres are dropped one at a time, each re-placed (up to 50 times) until clear of those already down; the whole
    scene is redrawn when that fails or when the render breaks a frame or visibility rule.
    """
    n = int(rng.integers(2, MAX_SPHERES + 1)) if n is None else n
    if not 1 <= n <= MAX_SPHERES:
        raise ValueError(f"n must be 1-{MAX_SPHERES}, got {n}")
    for _ in range(max_tries):
        spheres: list[Sphere] = []
        for c in rng.choice(len(PALETTE), n, replace=False):
            s = Sphere(int(c), float(rng.uniform(*RADIUS_M)), 0.0, 0.0)
            for _ in range(50):
                s = _place(rng, s)
                if all(_clear(s, o) for o in spheres):
                    spheres.append(s)
                    break
        scene = LabScene(tuple(spheres), int(rng.integers(len(VIEWS_DEG))))
        out = _valid(scene) if len(spheres) == n else None
        if out is not None:
            return scene, out
    raise RuntimeError(f"no valid {n}-sphere scene in {max_tries} tries")


def intervene(
    scene: LabScene, rng: np.random.Generator, *, max_tries: int = 200
) -> dict[str, tuple[int, LabScene, Render]]:
    """One paired edit of each kind, ``edit -> (edited sphere or -1, scene, render)``.

    ``color`` recolours one sphere to an unused palette colour, ``move`` relocates one sphere at least
    ``MIN_MOVE_M`` along the floor, ``view`` moves the camera to another orbit view. Raises RuntimeError when this
    world has no valid move or view (the caller draws another world).
    """
    s = scene.spheres
    k = int(rng.integers(len(s)))
    free = sorted(set(range(len(PALETTE))) - {sp.color for sp in s})
    recoloured = LabScene(s[:k] + (replace(s[k], color=int(rng.choice(free))),) + s[k + 1 :], scene.view)
    out = {"color": (k, recoloured, render(recoloured))}
    k = int(rng.integers(len(s)))
    for _ in range(max_tries):
        new = _place(rng, s[k])
        moved = LabScene(s[:k] + (new,) + s[k + 1 :], scene.view)
        got = _valid(moved) if math.dist((new.x, new.z), (s[k].x, s[k].z)) >= MIN_MOVE_M else None
        if got is not None:
            out["move"] = (k, moved, got)
            break
    else:
        raise RuntimeError(f"no valid move for sphere {k} in {max_tries} tries")
    for v in rng.permutation([v for v in range(len(VIEWS_DEG)) if v != scene.view]):
        turned = LabScene(s, int(v))
        got = _valid(turned)
        if got is not None:
            out["view"] = (-1, turned, got)
            return out
    raise RuntimeError("no other view keeps every sphere visible")


def eval_set(n: int, seed: int = 1, *, attempts: int = 20) -> list[dict[str, tuple[int, LabScene, Render]]]:
    """``n`` held-out worlds, each with its base render and one edit of each kind, all ground truth."""
    items = []
    for i in range(n):
        count = int(np.random.default_rng([seed, i]).integers(2, MAX_SPHERES + 1))  # fixed before retries
        for a in range(attempts):
            rng = np.random.default_rng([seed, i, a])
            scene, base = sample_scene(rng, n=count)
            try:
                items.append({"base": (-1, scene, base), **intervene(scene, rng)})
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"eval world {i}: no editable world in {attempts} attempts")
    return items


def _train_item(key: tuple[int, int]) -> tuple[LabScene, np.ndarray]:
    scene, out = sample_scene(np.random.default_rng(key))
    return scene, out.image


def make_train(n: int, seed: int = 0, *, workers: int = 1) -> dict[str, np.ndarray]:
    """``n`` training scenes (one random view each) as arrays: ``spheres``, ``view`` (see ``scene_rows``), ``image``."""
    if n < 1:
        raise ValueError("n must be at least 1")
    keys = [(seed, i) for i in range(n)]
    if workers > 1:
        from multiprocessing import Pool

        with Pool(workers) as pool:
            pairs = pool.map(_train_item, keys, chunksize=256)
    else:
        pairs = [_train_item(k) for k in keys]
    spheres, view = scene_rows([p[0] for p in pairs])
    return {"spheres": spheres, "view": view, "image": np.stack([p[1] for p in pairs])}


def scene_rows(scenes: list[LabScene]) -> tuple[np.ndarray, np.ndarray]:
    """(B, MAX_SPHERES, 4) rows ``[color, radius, x, z]`` (NaN rows = no sphere) and (B,) view indices."""
    rows = np.full((len(scenes), MAX_SPHERES, 4), np.nan, np.float32)
    for i, sc in enumerate(scenes):
        for j, s in enumerate(sc.spheres):
            rows[i, j] = (s.color, s.radius, s.x, s.z)
    return rows, np.array([sc.view for sc in scenes], np.int64)


# ------------------------------------------------------------------------------------------------- conditioning


def facts(spheres: np.ndarray, view: np.ndarray) -> dict[str, torch.Tensor]:
    """Model inputs from ``scene_rows`` arrays, every fact scaled to about [-1, 1].

    ``objects`` (B, MAX_SPHERES, 7): albedo rgb, radius, centre (x, y, z) in the world frame (y = radius: resting);
    ``present`` (B, MAX_SPHERES) bool; ``camera`` (B, 2): cos and sin of the orbit angle.
    """
    present = ~np.isnan(spheres[..., 0])
    s = np.nan_to_num(spheres)
    mid, half = sum(RADIUS_M) / 2, (RADIUS_M[1] - RADIUS_M[0]) / 2
    rgb = np.asarray(PALETTE, np.float32)[s[..., 0].astype(np.int64)] / 127.5 - 1
    r = (s[..., 1] - mid) / half
    obj = np.concatenate([rgb, np.stack([r, s[..., 2] / DISC_M, r, (s[..., 3] - PIVOT_Z) / DISC_M], -1)], -1)
    t = np.radians(np.asarray(VIEWS_DEG, np.float32)[view])
    return {
        "objects": torch.from_numpy((obj * present[..., None]).astype(np.float32)),
        "present": torch.from_numpy(present),
        "camera": torch.from_numpy(np.stack([np.cos(t), np.sin(t)], -1).astype(np.float32)),
    }


def _fourier(v: torch.Tensor) -> torch.Tensor:
    """(..., k) -> (..., k, FOURIER): the value plus sin/cos at four octaves, so coordinates are easy to read."""
    a = v[..., None] * (math.pi * 2.0 ** torch.arange(4, device=v.device, dtype=v.dtype))
    return torch.cat([v[..., None], a.sin(), a.cos()], -1)


class SceneEncoder(nn.Module):
    """Scene facts -> context tokens for ``DiT_Text`` cross-attention, tokenised one of two ways.

    ``entity``: one token per sphere carrying all its facts, plus a camera token (1 + MAX_SPHERES tokens).
    ``caption``: one token per attribute (colour, radius, position) in sphere order, plus the camera
    (1 + 3 * MAX_SPHERES tokens); which attributes belong together is only implied by sequence position.
    The value projections have the same total size; each token position has a learned embedding (the persistent slot
    id for entities, the word position for the caption); both use the same two-layer transformer mixer.
    """

    def __init__(self, mode: str, width: int, *, heads: int = 4, layers: int = 2):
        super().__init__()
        if mode not in CONDITIONINGS:
            raise ValueError(f"mode must be one of {CONDITIONINGS}, got {mode!r}")
        self.mode = mode
        self.camera = nn.Linear(2 * FOURIER, width)
        if mode == "entity":
            self.sphere = nn.Linear(7 * FOURIER, width)
        else:
            self.color, self.radius, self.position = (nn.Linear(k * FOURIER, width) for k in (3, 1, 3))
        self.slot = nn.Parameter(torch.randn(1 + MAX_SPHERES * (1 if mode == "entity" else 3), width) * 0.02)
        self.absent = nn.Parameter(torch.zeros(width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)

    def forward(self, objects: torch.Tensor, present: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
        f = _fourier(objects)  # (B, S, 7, FOURIER)
        cam = self.camera(_fourier(camera).flatten(1))[:, None]
        if self.mode == "entity":
            tokens = torch.where(present[..., None], self.sphere(f.flatten(2)), self.absent)
        else:
            words = (self.color(f[:, :, :3].flatten(2)), self.radius(f[:, :, 3]), self.position(f[:, :, 4:].flatten(2)))
            tokens = torch.where(present[..., None, None], torch.stack(words, 2), self.absent).flatten(1, 2)
        return self.mix(torch.cat([cam, tokens], 1) + self.slot)


class LabModel(nn.Module):
    """Scene encoder + ``DiT_Text`` predicting flow velocity on 64x64 RGB pixels (no autoencoder)."""

    def __init__(self, mode: str, *, width: int = 256, depth: int = 8, heads: int = 4, patch: int = 4):
        super().__init__()
        self.config = {"mode": mode, "width": width, "depth": depth, "heads": heads, "patch": patch}
        self.encoder = SceneEncoder(mode, width, heads=heads)
        self.dit = DiT_Text(
            input_size=RES,
            patch_size=patch,
            in_channels=3,
            hidden_size=width,
            depth=depth,
            num_heads=heads,
            text_dim=width,
            class_dropout_prob=0.0,  # p(image | scene) is a point mass: no guidance, so no unconditional branch
            learn_sigma=False,
            use_xformers=False,
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, **scene: torch.Tensor) -> torch.Tensor:
        return self.dit(x, t, encoder_hidden_states=self.encoder(**scene))


# ------------------------------------------------------------------------------------------ training and sampling


def train(
    data: Path,
    mode: str,
    out: Path,
    *,
    steps: int = 6000,
    batch: int = 128,
    lr: float = 3e-4,
    seed: int = 0,
    width: int = 256,
    depth: int = 8,
    heads: int = 4,
    patch: int = 4,
    device: str = "cuda",
    max_minutes: float = 25.0,
    log_every: int = 100,
) -> dict[str, Any]:
    """Train one conditioning on ``data/train.npz``; saves a checkpoint to ``out`` and returns its summary.

    Rectified flow (SD3 logit-normal times), AdamW, linear warm-up then cosine decay to 0.1x, bf16 autocast on CUDA.
    For a given seed both conditionings draw identical batches, noise and flow times from one generator, so runs
    differ only in tokenisation and in the initial weights. Stops at ``max_minutes``; ``steps_done`` in the summary
    shows whether a run fell short of ``steps`` (then the pair is not compute-matched).
    """
    if mode not in CONDITIONINGS or min(steps, batch, log_every) < 1 or not lr > 0:
        raise ValueError(f"need mode in {CONDITIONINGS}, positive steps/batch/log_every and lr > 0")
    dev = torch.device(device)
    arrays = np.load(Path(data) / "train.npz")
    images = torch.from_numpy(arrays["image"]).to(dev)  # uint8 on the device: 40k scenes are ~0.5 GB
    scene = {k: v.to(dev) for k, v in facts(arrays["spheres"], arrays["view"]).items()}
    torch.manual_seed(seed)
    model = LabModel(mode, width=width, depth=depth, heads=heads, patch=patch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warm = min(500, steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    )
    gen = torch.Generator(dev).manual_seed(seed)
    curve, running, start, done = [], torch.zeros((), device=dev), time.perf_counter(), 0
    model.train()
    for step in range(steps):
        idx = torch.randint(len(images), (batch,), device=dev, generator=gen)
        x0 = images[idx].permute(0, 3, 1, 2).float() / 127.5 - 1
        eps = torch.randn(x0.shape, device=dev, generator=gen)
        t_idx = flow_time_to_index(torch.sigmoid(torch.randn(batch, device=dev, generator=gen)), NUM_TIMESTEPS)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            kwargs = {k: v[idx] for k, v in scene.items()}
            loss = flow_matching_per_sample_losses(model, x0, eps, NUM_TIMESTEPS, kwargs, t_idx=t_idx).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.detach()
        done = step + 1
        if done % log_every == 0:
            curve.append(float(running) / log_every)  # one host sync per window, not per step
            running.zero_()
        if time.perf_counter() - start > 60 * max_minutes:
            break
    seconds = time.perf_counter() - start
    summary = {
        "mode": mode,
        "seed": seed,
        "steps": steps,
        "steps_done": done,
        "batch": batch,
        "lr": lr,
        "seconds": round(seconds, 1),
        "params": sum(p.numel() for p in model.parameters()),
        "encoder_params": sum(p.numel() for p in model.encoder.parameters()),
        "train_scenes": len(images),
        "loss_curve": curve,
        "loss_every": log_every,
        "config": model.config,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"summary": summary, "state_dict": model.state_dict()}, out)
    return summary


def load(path: Path, device: str = "cpu") -> tuple[LabModel, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = dict(ckpt["summary"]["config"])
    model = LabModel(cfg.pop("mode"), **cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["summary"]


@torch.no_grad()
def generate(model: LabModel, scene: dict[str, torch.Tensor], noise: torch.Tensor, *, steps: int = 32) -> np.ndarray:
    """Euler integration of the learned velocity from noise (s = 1) to an image (s = 0). Returns uint8 (B, H, W, 3)."""
    x = noise
    s = torch.linspace(1.0, 0.0, steps + 1, device=noise.device)
    for i in range(steps):
        t = (s[i] * (NUM_TIMESTEPS - 1)).expand(len(x))
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            v = model(x, t, **scene).float()
        x = x + (s[i + 1] - s[i]) * v  # dx/ds = v = eps - x0
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


# ------------------------------------------------------------------------------------------------------ measuring

_BACKGROUND = np.asarray(background_rgba(CAMERA))[TOP : TOP + RES, :, :3].astype(np.float32)
_BG_CHROMA = _BACKGROUND / _BACKGROUND.sum(-1, keepdims=True)
_PAL_CHROMA = np.asarray(PALETTE, np.float32) / np.asarray(PALETTE, np.float32).sum(-1, keepdims=True)


def segment(image: np.ndarray) -> np.ndarray:
    """(H, W) palette index per pixel, -1 where no sphere is seen. Reads chromaticity, which shading does not change.

    A pixel is a sphere of colour c when its chromaticity is within CHROMA_TOL of c's and closer to c than to the
    floor or wall behind it; near-black pixels carry no reliable chromaticity and are left out.
    """
    rgb = image.astype(np.float32)
    total = rgb.sum(-1, keepdims=True)
    chroma = rgb / np.maximum(total, 1.0)
    d = np.linalg.norm(chroma[..., None, :] - _PAL_CHROMA, axis=-1)
    best, dmin = d.argmin(-1), d.min(-1)
    ok = (dmin < CHROMA_TOL) & (dmin < np.linalg.norm(chroma - _BG_CHROMA, axis=-1)) & (total[..., 0] > 60)
    return np.where(ok, best, -1)


def read_image(image: np.ndarray) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """What an image shows: palette colour -> centroid (row, col) of its pixels, and the shadow mask.

    Shadow = floor darkened by at least SHADOW_ALPHA relative to the empty background, one pixel or more away from any
    sphere (anti-aliased rims are dark and would otherwise read as shadow).
    """
    labels = segment(image)
    centres = {}
    for c in np.unique(labels[labels >= 0]):
        ys, xs = np.nonzero(labels == c)
        if len(ys) >= MIN_DETECT_PX:
            centres[int(c)] = np.array([ys.mean(), xs.mean()])
    dark = image.astype(np.float32).mean(-1) < (1 - SHADOW_ALPHA) * _BACKGROUND.mean(-1)
    return centres, dark & ~binary_dilation(labels >= 0)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 10 * math.log10(255.0**2 / max(mse, 1e-10))


def score(items: list[dict[str, tuple[int, LabScene, Render]]], gen: np.ndarray) -> dict[str, float]:
    """Metrics for one generated image per condition per world; ``gen`` is (worlds, 4, RES, RES, 3) in CONDITIONS order.

    Definitions are in docs/genesis/GENESIS_POC.md. Shadow IoUs are pooled (summed intersections over summed unions)
    so a few tiny shadows cannot dominate; every other metric is a mean over worlds.
    """
    acc: dict[str, list[float]] = defaultdict(list)
    inter: dict[str, float] = defaultdict(float)
    union: dict[str, float] = defaultdict(float)

    def pool(key: str, a: np.ndarray, b: np.ndarray) -> None:
        inter[key] += float((a & b).sum())
        union[key] += float((a | b).sum())

    for it, g in zip(items, gen, strict=True):
        seen = [read_image(g[i]) for i in range(len(CONDITIONS))]
        truth = [read_image(it[c][2].image) for c in CONDITIONS]
        for i, c in enumerate(CONDITIONS):
            acc[f"psnr_{c}"].append(psnr(g[i], it[c][2].image))
            acc["count_acc"].append(float(seen[i][0].keys() == truth[i][0].keys()))
            for colour, centre in truth[i][0].items():
                hit = seen[i][0].get(colour)
                acc[f"miss_{c}"].append(float(hit is None))
                if hit is not None:
                    acc[f"centre_err_{c}"].append(float(np.linalg.norm(hit - centre)))
        pool("shadow_iou", seen[0][1], truth[0][1])
        k, base = it["move"][0], it["base"][2]
        window = binary_dilation(base.support[k] | it["move"][2].support[k])
        pool("move_shadow_iou", seen[2][1] & window, truth[2][1] & window)
        for i, c in ((1, "color"), (2, "move")):
            k, scene, gt = it[c]
            outside = ~binary_dilation(base.support[k] | gt.support[k])
            acc[f"leak_{c}"].append(float(np.abs(g[i].astype(np.float32) - g[0]).mean(-1)[outside].mean()))
            colour = scene.spheres[k].color
            hit, want = seen[i][0].get(colour), truth[i][0].get(colour)
            placed = hit is not None and want is not None and float(np.linalg.norm(hit - want)) <= EDIT_TOL_PX
            if c == "color":
                placed = placed and it["base"][1].spheres[k].color not in seen[i][0]  # the old colour is gone
            acc["edit_success"].append(float(placed))
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    for c in CONDITIONS:
        out.setdefault(f"centre_err_{c}", float("nan"))  # every sphere missed: no distance to average
    out |= {k: inter[k] / union[k] if union[k] else float("nan") for k in inter}
    out["leak"] = (out["leak_color"] + out["leak_move"]) / 2
    return out


def evaluate(
    model: LabModel,
    items: list[dict[str, tuple[int, LabScene, Render]]],
    *,
    noise_seeds: int = 3,
    steps: int = 32,
    batch: int = 256,
    device: str = "cuda",
) -> tuple[dict[str, dict[str, float]], np.ndarray]:
    """Score ``model`` on every condition of every world, once per noise seed.

    All four images of a world share one noise draw (seeded on the CPU, so every model sees the same noise). Returns
    ``metric -> {"mean", "std"}`` over noise seeds, and the first seed's images (worlds, 4, RES, RES, 3).
    """
    rows, views = scene_rows([it[c][1] for it in items for c in CONDITIONS])
    scene = facts(rows, views)
    per_seed, first = [], None
    for ns in range(noise_seeds):
        noise = torch.randn((len(items), 3, RES, RES), generator=torch.Generator().manual_seed(10_000 + ns))
        noise = noise.repeat_interleave(len(CONDITIONS), 0)
        imgs = []
        for i in range(0, len(noise), batch):
            part = {k: v[i : i + batch].to(device) for k, v in scene.items()}
            imgs.append(generate(model, part, noise[i : i + batch].to(device), steps=steps))
        gen = np.concatenate(imgs).reshape(len(items), len(CONDITIONS), RES, RES, 3)
        first = gen if first is None else first
        per_seed.append(score(items, gen))
    keys = per_seed[0].keys()
    stats = {
        k: {"mean": float(np.mean([s[k] for s in per_seed])), "std": float(np.std([s[k] for s in per_seed]))}
        for k in keys
    }
    return stats, first


def empty_floor_psnr(items: list[dict[str, tuple[int, LabScene, Render]]]) -> float:
    """PSNR of the empty background against the base renders: what drawing no spheres at all scores."""
    bg = _BACKGROUND.round().astype(np.uint8)
    return float(np.mean([psnr(bg, it["base"][2].image) for it in items]))


# Pre-registered in docs/genesis/GENESIS_POC.md before any training: criterion -> (comparisons, entity bars).
# A comparison (metric, +1 higher is better / -1 lower is better) passes when every entity run beats every caption
# run. A bar (metric, sign, limit) is an absolute level the mean entity run must reach.
GATE_COUNT_ACC, GATE_PSNR_DB = 0.3, 3.0
CRITERIA: dict[str, tuple[list[tuple[str, int]], list[tuple[str, int, float]]]] = {
    "C1 edit locality": ([("leak", -1)], [("leak", -1, 2.0), ("edit_success", 1, 0.8)]),
    "C2 shadow consistency": ([("move_shadow_iou", 1)], [("move_shadow_iou", 1, 0.5)]),
    "C3 viewpoint": (
        [("psnr_view", 1), ("centre_err_view", -1)],
        [("centre_err_view", -1, 2.0), ("miss_view", -1, 0.1)],
    ),
    "C4 counting": ([("count_acc", 1)], [("count_acc", 1, 0.8)]),
}


def verdict(runs: dict[str, list[dict[str, float]]], empty_psnr: float) -> dict[str, Any]:
    """Go/no-go per criterion from per-run metric means: ``runs = {"entity": [...], "caption": [...]}``.

    GO: entity beats caption on every comparison and meets every bar. PROMISING: beats it but misses a bar. NO-GO:
    does not beat it. INCONCLUSIVE: neither conditioning passed the learnability gate (count accuracy and PSNR above
    an empty floor), so nothing can be judged. NaN fails every test.
    """

    def learned(m: dict[str, float]) -> bool:
        return m["count_acc"] >= GATE_COUNT_ACC and m["psnr_base"] >= empty_psnr + GATE_PSNR_DB

    def beats(key: str, sign: int) -> bool:
        ent, cap = [sign * m[key] for m in runs["entity"]], [sign * m[key] for m in runs["caption"]]
        return not np.isnan(ent + cap).any() and min(ent) > max(cap)  # min/max ignore NaN order-dependently

    gate = {mode: all(learned(m) for m in ms) for mode, ms in runs.items()}
    out: dict[str, Any] = {"gate": gate, "empty_floor_psnr": empty_psnr}
    for name, (comparisons, bars) in CRITERIA.items():
        better = all(beats(k, s) for k, s in comparisons)
        reached = all(s * (float(np.mean([m[k] for m in runs["entity"]])) - lim) >= 0 for k, s, lim in bars)
        if not any(gate.values()):
            out[name] = "INCONCLUSIVE"
        else:
            out[name] = "NO-GO" if not better else "GO" if reached else "PROMISING"
    return out
