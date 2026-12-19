"""Neural VideoDiT sample path — denoise short latent clips without retrieve/interpolate.

Orchestration (scene_graph / stitch) stays outside; this module is the engine for
``ProcessOptions.neural_engine=True`` segments.

End to end, with one image VAE applied per frame as the video codec (:func:`load_video_vae`)::

    python -m pipelines.video.neural_sample encode --video clip.mp4 --out latents/clip.pt --prompt "..."
    python -m scripts.tools trainers video --latents-dir latents/ --out results/video_dit/best.pt --frame-noise 0.3
    python -m pipelines.video.neural_sample --ckpt results/video_dit/best.pt --prompt "..." --out out.mp4

Prompt/image understanding: structured text context + I2V latent/identity proxies
(no more zero context).

Also holds what used to be: prompt_ground_graph, video_text_encode, video_image_cond.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from diffusion.flow_matching import flow_time_to_index
from diffusion.solvers import build_flow_s_grid
from utils.safety.minor_guard import is_sexual, require_encodable, require_image_allowed

from pipelines.video.scene import SegmentAssignment, VideoPlan
from pipelines.video.video_io import extract_frames, ffmpeg_available, save_frame_rgb, write_video_from_frames

# ==================================================================================================
# neural_sample
# ==================================================================================================


def _build_video_dit(model_name: str, context_dim: int, permanent: bool, **arch: Any) -> torch.nn.Module:
    """A preset from ``VideoDiT_models`` / ``PermanentVideoDiT_models``; ``permanent`` picks the permanent twin of
    a plain name. An unknown name raises instead of guessing a shape."""
    from models.video_dit import PermanentVideoDiT_models, VideoDiT_models

    if permanent and model_name in VideoDiT_models:
        model_name = "Permanent" + model_name
    factory = VideoDiT_models.get(model_name) or PermanentVideoDiT_models.get(model_name)
    if factory is None:
        raise ValueError(f"Unknown VideoDiT model: {model_name}")
    return factory(context_dim=context_dim, **arch)


def load_video_dit(
    ckpt: str | Path | None = None,
    *,
    model_name: str | None = None,
    context_dim: int | None = None,
    device: str | torch.device = "cpu",
    permanent: bool = False,
    **arch: Any,
) -> torch.nn.Module:
    """VideoDiT in eval mode, from a checkpoint or freshly initialized (defaults: VideoDiT-S/2, context 768).

    A ``trainers video`` checkpoint defines the model: its recorded ``model_name``, ``context_dim`` and ``arch``
    options win over the arguments (its weights fit nothing else), its EMA weights load (they sample better than
    the live ones), and a checkpoint from another architecture version raises instead of half-loading. A raw state
    dict, or one wrapped in ``state_dict``, loads into the model the arguments describe. Loading is strict and a
    missing file raises: a wrong path must not quietly sample from random weights. ``arch`` (e.g.
    ``temporal_rope=True``) goes to the constructor.
    """
    model_name = model_name or "VideoDiT-S/2"
    context_dim = 768 if context_dim is None else int(context_dim)
    state = None
    if ckpt:
        path = Path(ckpt)
        if not path.is_file():
            raise FileNotFoundError(f"VideoDiT checkpoint not found: {path}")
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(raw, dict):
            raise TypeError(f"Expected a VideoDiT checkpoint dictionary: {path}")
        if "model" in raw or "ema" in raw:
            from models.video_dit import check_arch

            arch = {**check_arch(raw, str(path)), **arch}
            model_name = str(raw.get("model_name") or model_name)
            context_dim = int(raw.get("context_dim", context_dim))
            permanent = False  # the recorded name already says which family it is
            state = raw["ema"] if "ema" in raw else raw["model"]
        else:
            state = raw.get("state_dict", raw)
    model = _build_video_dit(model_name, context_dim, permanent, **arch)
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def video_timestep_grid(steps: int, *, shift: float = 1.0, num_timesteps: int = 1000) -> list[int]:
    """Strictly decreasing integer timestep indices from pure noise (``num_timesteps - 1``) to clean (0).

    The trainer snaps flow time ``s`` to this integer grid, so the sampler uses it too: the step size and the
    timestep the model is told then agree exactly. ``shift > 1`` (SD3 time shift) spends more of the steps at high
    noise, where video layout and motion are decided; use the trainer's ``--shift``.
    """
    if steps < 1 or num_timesteps < 2 or not np.isfinite(shift) or shift <= 0:
        raise ValueError("Expected steps >= 1, num_timesteps >= 2 and positive finite shift")
    grid = build_flow_s_grid("linear", steps, shift=shift)
    return flow_time_to_index(torch.from_numpy(grid), num_timesteps).unique_consecutive().tolist()


@torch.inference_mode()
def sample_video_latents(
    model: torch.nn.Module,
    *,
    frames: int = 8,
    height: int = 32,
    width: int = 32,
    steps: int = 12,
    context: torch.Tensor | None = None,
    first_frame_latent: torch.Tensor | None = None,
    identity: torch.Tensor | None = None,
    seed: int = 0,
    device: str | torch.device = "cpu",
    num_timesteps: int = 1000,
    shift: float = 3.0,
    guidance_scale: float = 1.0,
    guidance_interval: tuple[float, float] = (0.0, 1.0),
    heun: bool = False,
    context_latents: torch.Tensor | None = None,
) -> torch.Tensor:
    """Flow-matching denoise of ``(1, C, T, H, W)`` latents (no VAE decode).

    Matches ``flow_matching_per_sample_losses``: ``x_s = (1 - s) x0 + s eps`` with ``s = t_idx / (num_timesteps - 1)``,
    so sampling starts at pure noise (s=1), steps down to s=0 along ``v = eps - x0`` on :func:`video_timestep_grid`,
    and feeds the model the integer timestep index it saw in training.

    * ``guidance_scale > 1``: classifier-free guidance against a zero context, the trainer's unconditional input
      (``--cond-dropout``); conditional and unconditional rows share one batched forward. It applies only while
      ``s`` lies in ``guidance_interval`` (Kynkaanniemi et al. 2024: guiding the noisiest and cleanest steps adds
      saturation and little adherence).
    * ``heun``: second-order Heun correction on every step but the last (to s=0), about 2x the model calls per
      step for a much smaller discretization error, so fewer steps reach the same quality.
    * ``first_frame_latent``: I2V. The model sees it as a clean frame 0 (as in ``--i2v-prob`` training), and the
      sample's frame 0 is re-locked to it after every step, so the output starts exactly on the given image.
    * ``context_latents``: continuation. ``(1, C, k, H, W)`` clean leading frames (``0 < k < frames``) that the
      model sees at per-frame timestep 0 and that never move; needs a model trained with ``--frame-noise``.
      :func:`extend_video_latents` chains windows of these into clips of any length.
    """
    grid = video_timestep_grid(steps, shift=shift, num_timesteps=num_timesteps)
    if min(frames, height, width) < 1:
        raise ValueError("Expected positive frames, height and width")
    device = torch.device(device)
    c = int(getattr(model, "in_channels", 4))
    g = torch.Generator(device=device if device.type == "cuda" else "cpu")
    g.manual_seed(int(seed))
    x = torch.randn(1, c, frames, height, width, generator=g, device=device)
    if context is not None:
        context = context.to(device)
    if first_frame_latent is not None:
        if first_frame_latent.ndim != 4 or first_frame_latent.shape[0] != 1:
            raise ValueError("Expected first_frame_latent with shape (1, C, H, W)")
        first_frame_latent = first_frame_latent.to(x)
        # Match channel/spatial to noise tensor
        if first_frame_latent.shape[-2:] != (height, width):
            first_frame_latent = torch.nn.functional.interpolate(
                first_frame_latent, size=(height, width), mode="bilinear", align_corners=False
            )
        if first_frame_latent.shape[1] != c:
            if first_frame_latent.shape[1] < c:
                pad = torch.zeros(1, c - first_frame_latent.shape[1], height, width, device=device)
                first_frame_latent = torch.cat([first_frame_latent, pad], dim=1)
            else:
                first_frame_latent = first_frame_latent[:, :c]
        x[:, :, 0] = first_frame_latent
    k = 0
    if context_latents is not None:
        if first_frame_latent is not None:
            raise ValueError("Pass first_frame_latent or context_latents, not both")
        if context_latents.ndim != 5 or context_latents.shape[0] != 1:
            raise ValueError("Expected context_latents with shape (1, C, k, H, W)")
        k = int(context_latents.shape[2])
        if (
            tuple(context_latents.shape[1:2]) + tuple(context_latents.shape[3:]) != (c, height, width)
            or not 0 < k < frames
        ):
            raise ValueError(f"Expected context_latents (1, {c}, k, {height}, {width}) with 0 < k < {frames}")
        x[:, :, :k] = context_latents.to(x)

    kwargs: dict[str, Any] = {"first_frame_latent": first_frame_latent}
    if hasattr(model, "id_bank") and identity is not None:
        kwargs["identity"] = identity.to(device)
    denom = max(int(num_timesteps) - 1, 1)
    lo, hi = (float(v) for v in guidance_interval)
    # Conditional and unconditional (zero) context rows, batched once for every guided step.
    cfg_ctx = None
    if context is not None and float(guidance_scale) != 1.0:
        cfg_ctx = torch.cat([context, torch.zeros_like(context)])

    def timesteps(rows: int, t_idx: int) -> torch.Tensor:
        t = torch.full((rows, frames) if k else (rows,), t_idx, device=device, dtype=torch.long)
        if k:
            t[:, :k] = 0  # given frames are clean
        return t

    def velocity(x_s: torch.Tensor, t_idx: int) -> torch.Tensor:
        if cfg_ctx is not None and lo <= t_idx / denom <= hi:
            both = model(torch.cat([x_s, x_s]), timesteps(2, t_idx), context=cfg_ctx, **kwargs)
            cond, uncond = both.float().chunk(2)
            v = uncond + float(guidance_scale) * (cond - uncond)
        else:
            v = model(x_s, timesteps(1, t_idx), context=context, **kwargs).float()
        v[:, :, :k] = 0.0  # given frames stay exactly as they are, through Heun's corrector too
        return v

    for i0, i1 in zip(grid[:-1], grid[1:], strict=True):
        ds = (i1 - i0) / denom
        v0 = velocity(x, i0)
        x_next = x + ds * v0
        if heun and i1 > 0:
            x_next = x + ds * 0.5 * (v0 + velocity(x_next, i1))
        x = x_next
        if first_frame_latent is not None:
            x[:, :, 0] = first_frame_latent
    return x


def extend_video_latents(
    model: torch.nn.Module,
    latents: torch.Tensor,
    new_frames: int,
    *,
    window: int = 8,
    context_frames: int = 4,
    seed: int = 0,
    **sample_kw: Any,
) -> torch.Tensor:
    """Append ``new_frames`` frames to ``latents`` ``(1, C, T, H, W)`` one window at a time.

    Each window holds the last ``context_frames`` frames as clean context and samples the other
    ``window - context_frames`` (:func:`sample_video_latents` with ``context_latents``; ``sample_kw`` goes there).
    The model only ever sees ``window`` frames, so the clip can grow past the training length. Needs a model trained
    with ``trainers video --frame-noise``.
    """
    if latents.ndim != 5 or latents.shape[0] != 1:
        raise ValueError("Expected latents with shape (1, C, T, H, W)")
    if not 0 < context_frames < window or latents.shape[2] < context_frames or new_frames < 0:
        raise ValueError(
            f"Need 0 < context_frames < window and at least context_frames ({context_frames}) frames of latents"
        )
    target = latents.shape[2] + int(new_frames)
    out = latents
    while out.shape[2] < target:
        clip = sample_video_latents(
            model,
            frames=window,
            height=latents.shape[3],
            width=latents.shape[4],
            context_latents=out[:, :, -context_frames:],
            seed=int(seed) + out.shape[2],
            device=latents.device,
            **sample_kw,
        )
        out = torch.cat([out, clip[:, :, context_frames:].to(out)], dim=2)
    return out[:, :, :target]


# ==================================================================================================
# Video codec: an image VAE applied frame by frame, as ``trainers precompute-latents`` encodes images. The
# ``encode`` command writes ``trainers video --latents-dir`` clips with it; sampling decodes with the same VAE.
# ==================================================================================================

DEFAULT_VIDEO_VAE = "stabilityai/sd-vae-ft-mse"
"""A 4-channel KL VAE. VideoDiT presets take 4 latent channels (``trainers video`` has no channel option), which
rules out SDX's 16-channel image default ``REPA-E/e2e-flux-vae``."""

# ponytail: a fixed number of frames per VAE call bounds decoder activation memory; make it a flag if speed matters.
_CODEC_CHUNK = 4

# The codec functions take any module with diffusers ``AutoencoderKL``'s interface (``config.block_out_channels``
# / ``scaling_factor`` / ``latent_channels``, ``encode(x).latent_dist.mode()``, ``decode(z).sample``), hence ``Any``.


def load_video_vae(
    model_id: str = DEFAULT_VIDEO_VAE, *, subfolder: str = "", device: str | torch.device = "cpu"
) -> torch.nn.Module:
    """The frozen KL VAE ``model_id`` (diffusers ``AutoencoderKL``; a ``shift_factor`` is applied inside), loaded
    the way image training loads it. Raises ImportError without diffusers, and ``from_pretrained``'s error for an
    id or folder it cannot find."""
    from utils.modeling.encoders import load_autoencoder

    return load_autoencoder("kl", model_id, subfolder=subfolder, device=device)


def vae_downscale(vae: Any) -> int:
    """Pixels per latent cell along each axis: every encoder block after the first halves the resolution."""
    return 2 ** (len(vae.config.block_out_channels) - 1)


@torch.inference_mode()
def encode_video_frames(vae: Any, frames: torch.Tensor) -> torch.Tensor:
    """``(T, 3, H, W)`` frames in ``[-1, 1]`` to ``(C, T, H / f, W / f)`` latents times the VAE's ``scaling_factor``:
    the clip format ``trainers video --latents-dir`` reads. The posterior mean, so a frame always encodes the same."""
    from utils.modeling.encoders import latent_spec

    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"Expected frames (T, 3, H, W), got {tuple(frames.shape)}")
    ref = next(vae.parameters())
    scale = latent_spec(vae).scale
    z = [vae.encode(chunk.to(ref)).latent_dist.mode() * scale for chunk in frames.split(_CODEC_CHUNK)]
    return torch.cat(z).float().transpose(0, 1).contiguous()


@torch.inference_mode()
def decode_video_latents(vae: Any, latents: torch.Tensor) -> np.ndarray:
    """``(1, C, T, h, w)`` or ``(C, T, h, w)`` latents to ``(T, H, W, 3)`` uint8 frames, the inverse of
    :func:`encode_video_frames`. Raises unless ``C`` is the VAE's latent channel count."""
    from utils.modeling.encoders import latent_spec

    z = latents[0] if latents.ndim == 5 else latents
    spec = latent_spec(vae)
    if z.ndim != 4 or z.shape[0] != spec.channels:
        raise ValueError(f"Expected ({spec.channels}, T, h, w) latents for this VAE, got {tuple(latents.shape)}")
    ref = next(vae.parameters())
    out = []
    for chunk in z.transpose(0, 1).split(_CODEC_CHUNK):  # (t, C, h, w)
        rgb = vae.decode(chunk.to(ref) / spec.scale).sample.float()
        out.append((rgb * 127.5 + 127.5).clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu())
    return torch.cat(out).numpy()


def _load_frames(paths: Sequence[str | Path], width: int, height: int) -> torch.Tensor:
    """Images center-cropped to the ``width:height`` aspect and resized: ``(T, 3, height, width)`` in ``[-1, 1]``."""
    from PIL import Image, ImageOps

    rgb = []
    for p in paths:
        with Image.open(p) as im:
            rgb.append(np.asarray(ImageOps.fit(im.convert("RGB"), (width, height), Image.Resampling.BICUBIC)))
    return torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).float() / 127.5 - 1.0


def latents_to_frames_placeholder(
    latents: torch.Tensor,
    out_dir: str | Path,
    *,
    width: int = 256,
    height: int = 256,
    anchor_rgb: np.ndarray | None = None,
) -> list[Path]:
    """
    Debug preview, NOT a decoder: grey maps of the latent channel mean, for wiring smoke tests without VAE weights.
    Real frames come from :func:`decode_video_latents` with the VAE the training clips were encoded with.

    When ``anchor_rgb`` is set (I2V), frame 0 is the real image and later frames
    blend latent motion onto it so identity is visibly locked.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    z = latents[0].detach().float().cpu()  # C, T, H, W
    _c, t, _h, _w = z.shape
    from PIL import Image

    paths: list[Path] = []
    anchor = None
    if anchor_rgb is not None:
        anchor = np.asarray(
            Image.fromarray(anchor_rgb.astype(np.uint8)).resize((width, height), Image.Resampling.BILINEAR)
        )
    for i in range(t):
        plane = z[:3, i].mean(dim=0).numpy() if z.shape[0] >= 3 else z[0, i].numpy()
        plane = plane - plane.min()
        plane = plane / (plane.max() + 1e-6)
        motion = (np.stack([plane, plane, plane], axis=-1) * 255).astype(np.float32)
        motion_img = np.asarray(
            Image.fromarray(motion.astype(np.uint8)).resize((width, height), Image.Resampling.BILINEAR)
        ).astype(np.float32)
        if anchor is not None:
            # Frame 0 = pure anchor; later frames = soft latent residual on identity
            alpha = 0.0 if i == 0 else min(0.35, 0.08 + 0.04 * i)
            rgb = ((1.0 - alpha) * anchor.astype(np.float32) + alpha * motion_img).clip(0, 255).astype(np.uint8)
        else:
            rgb = motion_img.astype(np.uint8)
        fp = out / f"neural_{i:04d}.png"
        save_frame_rgb(fp, rgb)
        paths.append(fp)
    return paths


def run_neural_segment(
    assignment: SegmentAssignment,
    plan: VideoPlan,
    work_dir: str | Path,
    *,
    ckpt: str = "",
    target_frames: int = 24,
    width: int = 512,
    height: int = 512,
    steps: int = 12,
    device: str = "cpu",
    permanent: bool = True,
    vae: torch.nn.Module | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    """
    Generate a segment with VideoDiT / PermanentVideoDiT.

    ``vae`` (:func:`load_video_vae`: the VAE the checkpoint's training clips were encoded with) encodes the start
    image and decodes the frames. Without it the frames are :func:`latents_to_frames_placeholder` previews, a wiring
    smoke test rather than video, and ``meta["decoder"]`` says ``latent_preview``.

    Returns frame paths + metadata. Raises on hard failures so the caller can
    fall back to retrieve→edit.
    """

    wd = Path(work_dir)
    neural_dir = wd / "neural"
    neural_dir.mkdir(parents=True, exist_ok=True)

    # Latent spatial size (the VAE's downscale, /8 for the preview); clamp for smoke runs.
    f = vae_downscale(vae) if vae is not None else 8
    lh = max(8, (height // f) // 2 * 2)
    lw = max(8, (width // f) // 2 * 2)
    # Cap temporal length for untrained smoke
    t_lat = max(4, min(16, target_frames // 2))

    model = load_video_dit(ckpt or None, device=device, permanent=permanent)
    permanent = hasattr(model, "id_bank")
    model_name = type(model).__name__
    ctx_dim = int(getattr(model.context_proj, "in_features", 768)) if model.context_proj else 768
    model_dim = int(getattr(model, "dim", 256) or 256)

    raw_prompt = str(assignment.shot.prompt or plan.user_prompt or "").strip()
    graph = parse_prompt_ground(raw_prompt)
    prompt = graph.rewritten or raw_prompt

    # Multimodal @ / identity refs from plan metadata or assignment
    refs: dict[str, str] = {}
    leaders = (plan.metadata or {}).get("leaders") or {}
    for i, p in enumerate(getattr(assignment, "identity_refs", None) or leaders.get("identity_paths") or []):
        if p:
            refs[f"Image{i + 1}"] = f"identity reference {i + 1}"
    if assignment.start_image and Path(assignment.start_image).is_file():
        refs.setdefault("Image1", "first-frame identity lock")
        brief = image_prompt_brief(assignment.start_image)
        if brief.brief:
            prompt = f"{prompt}. {brief.brief}"
    if refs:
        prompt = bind_at_mentions(prompt, refs, graph=graph)

    if assignment.start_image and is_sexual(prompt):
        require_image_allowed(assignment.start_image, sexual=True, conditioning=True)
    context = None
    if model.context_proj is not None:
        context = encode_prompt_context(prompt, context_dim=ctx_dim, device=device)

    first = None
    identity = None
    anchor_rgb = None
    if assignment.start_image and Path(assignment.start_image).is_file():
        if vae is not None:
            first = encode_video_frames(vae, _load_frames([assignment.start_image], lw * f, lh * f))[:, 0][None]
        else:
            first = image_to_latent_proxy(assignment.start_image, height=lh, width=lw, device=device)
        if permanent:
            identity = image_to_identity_tokens(
                assignment.start_image,
                dim=model_dim,
                device=device,
            )
        try:
            from PIL import Image

            anchor_rgb = np.asarray(Image.open(assignment.start_image).convert("RGB"))
        except Exception:
            anchor_rgb = None

    latents = sample_video_latents(
        model,
        frames=t_lat,
        height=lh,
        width=lw,
        steps=steps,
        context=context,
        first_frame_latent=first,
        identity=identity,
        seed=42 + int(assignment.shot.index),
        device=device,
    )
    if vae is not None:
        from PIL import Image

        rgbs = decode_video_latents(vae, latents)
        require_image_allowed(rgbs, sexual=is_sexual(prompt))
        frames = []
        for i, rgb in enumerate(rgbs):
            fp = neural_dir / f"neural_{i:04d}.png"
            save_frame_rgb(fp, np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BICUBIC)))
            frames.append(fp)
    else:
        frames = latents_to_frames_placeholder(latents, neural_dir, width=width, height=height, anchor_rgb=anchor_rgb)
    # Resample to target_frames by holding last
    if len(frames) < target_frames:
        frames = list(frames) + [frames[-1]] * (target_frames - len(frames))
    elif len(frames) > target_frames:
        idx = np.linspace(0, len(frames) - 1, target_frames).astype(int)
        frames = [frames[i] for i in idx]

    meta = {
        "ops": [
            f"neural_sample:t={t_lat}",
            f"steps={steps}",
            f"model={model_name}",
            "prompt_ground=1",
            f"context={'yes' if context is not None else 'no'}",
            f"i2v={'yes' if first is not None else 'no'}",
        ],
        "prompt": prompt,
        "prompt_raw": raw_prompt,
        "negative_extra": graph.negative_extra,
        "ground_entities": len(graph.entities),
        "engine": "permanent_video_dit" if permanent else "video_dit",
        "weights": "checkpoint" if ckpt else "random_init",
        "decoder": "vae" if vae is not None else "latent_preview",
    }
    return frames, meta


# ==================================================================================================
# prompt_ground_graph: Prompt ground graph — accurate structured understanding of T2V prompts.
#
# Seedance-style adherence starts with binding subjects/attributes/counts/negations
# *before* generation. We wrap ``PromptParser`` into a video scene graph and rewrite
# prompts so attributes cannot leak and @-refs bind cleanly to roles.
# ==================================================================================================


@dataclass(slots=True)
class GroundEntity:
    name: str
    attributes: list[str] = field(default_factory=list)
    count: int = 1
    negated: bool = False
    relations: list[str] = field(default_factory=list)
    bind_ref: str = ""  # @Image1 / element id


@dataclass(slots=True)
class PromptGroundGraph:
    raw: str
    entities: list[GroundEntity] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    negations: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    camera: str = ""
    rewritten: str = ""
    negative_extra: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def subject_count(self) -> int:
        return sum(max(1, e.count) for e in self.entities if not e.negated)


_PEOPLE = (
    "woman",
    "man",
    "girl",
    "boy",
    "person",
    "people",
    "child",
    "adult",
    "hero",
    "character",
    "dog",
    "cat",
    "bird",
    "car",
    "robot",
)


def parse_prompt_ground(prompt: str) -> PromptGroundGraph:
    from models.conditioning import PromptParser

    raw = (prompt or "").strip()
    parsed = PromptParser().parse(raw)
    entities: list[GroundEntity] = []
    negations: list[str] = []
    seen: set[str] = set()
    for t in getattr(parsed, "triples", []) or []:
        name = str(getattr(t, "subject", "") or "").strip() or "subject"
        ent = GroundEntity(
            name=name,
            attributes=[str(a) for a in (getattr(t, "attributes", []) or [])],
            count=int(getattr(t, "count", 1) or 1),
            negated=bool(getattr(t, "negated", False)),
            relations=[str(r) for r in (getattr(t, "relations", []) or [])],
        )
        entities.append(ent)
        seen.add(name.lower())
        if ent.negated:
            negations.append(ent.name)
            negations.extend(ent.attributes)
    counts = {str(k): int(v) for k, v in (getattr(parsed, "count_constraints", {}) or {}).items()}

    # People / animate subjects PromptParser may miss (it focuses on clothing/objects).
    words = raw.lower().split()
    attr_words = {
        "red",
        "blue",
        "green",
        "yellow",
        "orange",
        "purple",
        "pink",
        "black",
        "white",
        "brown",
        "tall",
        "short",
        "young",
        "old",
    }
    for i, w in enumerate(words):
        stem = w.rstrip("s.,;:")
        if stem not in _PEOPLE or stem in seen:
            continue
        attrs = [words[j] for j in range(max(0, i - 3), i) if words[j] in attr_words]
        cnt = 1
        if i > 0 and words[i - 1] in ("two", "three", "four", "five"):
            cnt = {"two": 2, "three": 3, "four": 4, "five": 5}[words[i - 1]]
            counts.setdefault(stem, cnt)
        entities.insert(
            0,
            GroundEntity(name=stem, attributes=attrs, count=counts.get(stem, cnt)),
        )
        seen.add(stem)

    # Action verbs (temporal layer)
    actions: list[str] = []
    low = raw.lower()
    for verb in (
        "walk",
        "run",
        "turn",
        "look",
        "speak",
        "sing",
        "dance",
        "sit",
        "stand",
        "open",
        "close",
        "pick",
        "hold",
        "drive",
        "fly",
        "fall",
        "jump",
    ):
        if verb in low or f"{verb}s" in low or f"{verb}ing" in low:
            actions.append(verb)

    camera = ""
    for cam in ("orbit", "dolly", "handheld", "crane", "pan", "close-up", "wide", "tracking"):
        if cam in low:
            camera = cam
            break

    g = PromptGroundGraph(
        raw=raw,
        entities=entities,
        counts=counts,
        negations=negations,
        actions=actions,
        camera=camera,
    )
    g.rewritten, g.negative_extra = rewrite_prompt_for_adherence(g)
    g.notes.append(f"entities={len(entities)}")
    if counts:
        g.notes.append(f"counts={counts}")
    return g


def rewrite_prompt_for_adherence(graph: PromptGroundGraph) -> tuple[str, str]:
    """
    Emit an engineering-style prompt that hard-binds attributes to subjects.

    Example: "a woman in a red dress and a man in a blue suit" stays ordered and
    repeats bindings so the model can't swap colors.
    """
    if not graph.entities and not graph.raw:
        return "cinematic scene", "blurry, deformed"
    bits: list[str] = []
    neg: list[str] = []
    for e in graph.entities:
        if e.negated:
            neg.append(f"{e.name}")
            neg.extend(e.attributes)
            continue
        attr = ", ".join(e.attributes) if e.attributes else ""
        count_w = "" if e.count <= 1 else f"{e.count} "
        if attr:
            # Repeat binding: "red dress on the woman (red, not blue)"
            bound = f"{count_w}{e.name} with {attr} (attributes locked to {e.name} only)"
        else:
            bound = f"{count_w}{e.name}".strip()
        if e.bind_ref:
            bound = f"{bound} bound to {e.bind_ref}"
        if e.relations:
            bound = f"{bound}, {', '.join(e.relations)}"
        bits.append(bound)
    if not bits:
        bits.append(graph.raw)
    if graph.actions:
        bits.append("actions: " + ", ".join(graph.actions))
    if graph.camera:
        bits.append(f"camera: {graph.camera}")
    # Preserve original for coverage of uncovered details
    core = "; ".join(bits)
    if graph.raw and graph.raw.lower() not in core.lower():
        core = f"{core}. Full brief: {graph.raw}"
    for n in graph.negations:
        neg.append(n)
    neg.extend(
        [
            "attribute swap between subjects",
            "wrong object count",
            "ignored negation",
            "identity morph",
            "extra limbs",
        ]
    )
    return core, ", ".join(dict.fromkeys(neg))


def bind_at_mentions(
    prompt: str,
    refs: dict[str, str] | None = None,
    *,
    graph: PromptGroundGraph | None = None,
) -> str:
    """
    Seedance-style @ binding: ``@Image1`` / ``@hero`` → explicit role sentences.

    ``refs`` maps mention → role description, e.g. ``{"Image1": "identity of red-haired woman"}``.
    """
    text = prompt or ""
    mapping = dict(refs or {})
    g = graph or parse_prompt_ground(text)
    # Auto-bind first identity entity to first ImageN if present
    if mapping and g.entities:
        first_key = next(iter(mapping))
        if not g.entities[0].bind_ref:
            g.entities[0].bind_ref = f"@{first_key}"
    out = text
    for key, role in mapping.items():
        token = f"@{key}"
        if token.lower() in out.lower() or key in out:
            clause = f"[{token} = {role}; use only for that role]"
            if clause not in out:
                out = f"{clause} {out}"
        else:
            # Inject if prompt doesn't mention but refs provided
            out = f"[{token} = {role}] {out}"
    rewritten, _ = rewrite_prompt_for_adherence(g)
    # Prefer rewritten structure + @ clauses
    if mapping:
        return f"{out}. Structured: {rewritten}"
    return rewritten


# ==================================================================================================
# video_text_encode: Video text encode — real prompt → context tensors for VideoDiT (no more zeros).
#
# Uses structured hashing from ``PromptGroundGraph`` so different prompts produce
# distinct, adherence-aware embeddings without requiring a heavy T5 download.
# Optionally blends CLIP text features when transformers + weights are available.
# ==================================================================================================


@functools.lru_cache(maxsize=4096)
def _hash_token(token: str, dim: int) -> torch.Tensor:
    """Deterministic unit-ish vector from a string (CPU)."""
    # Python's hash() is salted per interpreter, breaking precomputed contexts across runs.
    token_bytes = token.lower().strip().encode("utf-8")
    h = int.from_bytes(hashlib.sha256(token_bytes).digest()[:4], "big") % (2**31)
    # Expand to dim via LCG
    vals = []
    x = h
    for i in range(dim):
        x = (1103515245 * x + 12345 + i * 9973) % (2**31)
        vals.append((x / 2**31) * 2.0 - 1.0)
    v = torch.tensor(vals, dtype=torch.float32)
    return F.normalize(v, dim=0)


def _structured_sequence(prompt: str, *, dim: int, max_len: int = 32) -> torch.Tensor:

    g = parse_prompt_ground(prompt)
    tokens: list[str] = []
    # Priority order: subjects → attributes → counts → actions → camera → raw words
    for e in g.entities:
        if e.negated:
            tokens.append(f"NEG:{e.name}")
            continue
        tokens.append(f"SUBJ:{e.name}:c{e.count}")
        for a in e.attributes:
            tokens.append(f"ATTR:{e.name}:{a}")
        for r in e.relations:
            tokens.append(f"REL:{e.name}:{r}")
    for k, v in g.counts.items():
        tokens.append(f"COUNT:{k}:{v}")
    for a in g.actions:
        tokens.append(f"ACT:{a}")
    if g.camera:
        tokens.append(f"CAM:{g.camera}")
    # Pad with content words from rewritten prompt
    for w in (g.rewritten or prompt or "scene").lower().replace(",", " ").split():
        if len(w) > 2:
            tokens.append(f"W:{w}")
        if len(tokens) >= max_len:
            break
    if not tokens:
        tokens = ["W:scene"]
    tokens = tokens[:max_len]
    seq = torch.stack([_hash_token(t, dim) for t in tokens], dim=0)  # L, D
    # Adherence modulation: boost ATTR/SUBJ, damp NEG
    for i, t in enumerate(tokens):
        if t.startswith("ATTR:") or t.startswith("SUBJ:"):
            seq[i] = seq[i] * 1.12
        elif t.startswith("NEG:"):
            seq[i] = seq[i] * 0.55
        elif t.startswith("COUNT:"):
            seq[i] = seq[i] * 1.08
    return seq.unsqueeze(0)  # 1, L, D


@functools.lru_cache(maxsize=2)
def _clip_text_model(device: torch.device):
    from transformers import CLIPModel, CLIPTokenizer

    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    return tok, CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()


def _try_clip_text(prompt: str, dim: int, device: torch.device) -> torch.Tensor | None:
    try:
        tok, model = _clip_text_model(device)
        inputs = tok([prompt], return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = model.get_text_features(**inputs)
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                feat = out.pooler_output
            elif isinstance(out, torch.Tensor):
                feat = out
            else:
                return None
            feat = F.normalize(feat.float(), dim=-1)
            if feat.shape[-1] != dim:
                # Project with fixed random orthonormal-ish map seeded
                g = torch.Generator(device="cpu")
                g.manual_seed(42)
                proj = torch.randn(feat.shape[-1], dim, generator=g)
                proj = F.normalize(proj, dim=0)
                feat = feat.cpu() @ proj
            return feat.to(device).unsqueeze(1)  # 1, 1, D
    except Exception:
        return None


def encode_prompt_context(
    prompt: str,
    *,
    context_dim: int = 768,
    max_len: int = 32,
    device: str | torch.device = "cpu",
    use_clip: bool = False,
) -> torch.Tensor:
    """
    Return ``(1, L, D)`` context for VideoDiT.

    Always structured; optionally concatenates a CLIP pooled token when available.
    """
    require_encodable(prompt)
    device = torch.device(device)
    seq = _structured_sequence(prompt or "", dim=int(context_dim), max_len=max_len).to(device)
    if use_clip:
        clip_tok = _try_clip_text(prompt or "", int(context_dim), device)
        if clip_tok is not None:
            seq = torch.cat([clip_tok, seq], dim=1)
    # Also apply still-stack modulation semantics on a synthetic embedding copy
    try:
        from utils.generation.sample_core import modulate_text_for_adherence

        seq = modulate_text_for_adherence(seq, prompt or "")
    except Exception:
        pass
    return seq


# ==================================================================================================
# video_image_cond: Video image condition — accurate I2V / FLF / element image understanding.
#
# Without a VAE we still produce:
#
# 1. A first-frame latent proxy (downsampled RGB → 4-ch latent-shaped tensor).
# 2. Identity tokens for PermanentVideoDiT ``identity=`` pathway.
# 3. An image brief (palette, composition, subject band) injected into the prompt.
# ==================================================================================================


@dataclass(slots=True)
class ImageCondReport:
    brief: str = ""
    palette: list[str] = field(default_factory=list)
    has_file: bool = False
    notes: list[str] = field(default_factory=list)


def _load_rgb(path: str | Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def image_prompt_brief(path: str | Path) -> ImageCondReport:
    """Describe what the model must preserve from the input image."""
    p = Path(path)
    if not p.is_file():
        return ImageCondReport(notes=["missing_image"])
    rgb = _load_rgb(p)
    h, w = rgb.shape[:2]
    # Dominant colors
    small = rgb[:: max(1, h // 32), :: max(1, w // 32)].reshape(-1, 3).astype(np.float32)
    mean = small.mean(axis=0)
    names = []
    # crude name
    r, g, b = mean
    if r > g + 20 and r > b + 20:
        names.append("warm-red dominant")
    elif b > r + 20 and b > g + 10:
        names.append("cool-blue dominant")
    elif g > r + 15 and g > b + 15:
        names.append("green dominant")
    else:
        names.append("neutral palette")
    # Subject band contrast
    cy0, cy1 = int(h * 0.15), int(h * 0.75)
    cx0, cx1 = int(w * 0.2), int(w * 0.8)
    sub = rgb[cy0:cy1, cx0:cx1].astype(np.float32)
    contrast = float(sub.std())
    aspect = "portrait" if h > w * 1.1 else ("landscape" if w > h * 1.1 else "square")
    brief = (
        f"preserve identity and composition from reference image ({aspect} {w}x{h}, "
        f"{names[0]}, subject-band contrast {contrast:.0f}); "
        f"do not invent a different person/product; lock wardrobe colors"
    )
    return ImageCondReport(brief=brief, palette=names, has_file=True, notes=[f"size={w}x{h}"])


def image_to_latent_proxy(
    path: str | Path,
    *,
    height: int = 32,
    width: int = 32,
    channels: int = 4,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    ``(1, C, H, W)`` latent-shaped tensor from an RGB image (VAE stand-in).

    Channel 0–2 = normalized RGB; channel 3 = luminance residual.
    """
    from PIL import Image

    device = torch.device(device)
    p = Path(path)
    if not p.is_file():
        return torch.zeros(1, channels, height, width, device=device)
    im = Image.open(p).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0  # H,W,3
    t = torch.from_numpy(arr).permute(2, 0, 1)  # 3,H,W
    if channels >= 4:
        luma = (0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]).unsqueeze(0)
        # Center to ~N(0,1)-ish for diffusion
        t = torch.cat([t * 2 - 1, luma * 2 - 1], dim=0)
    else:
        t = t[:channels] * 2 - 1
    if t.shape[0] < channels:
        pad = torch.zeros(channels - t.shape[0], height, width)
        t = torch.cat([t, pad], dim=0)
    return t[:channels].unsqueeze(0).to(device)


def image_to_identity_tokens(
    path: str | Path,
    *,
    dim: int = 256,
    num_tokens: int = 4,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """``(1, K, D)`` identity tokens from spatial chroma grid (for PermanentVideoDiT)."""
    device = torch.device(device)
    p = Path(path)
    if not p.is_file():
        return torch.zeros(1, num_tokens, dim, device=device)
    from PIL import Image

    im = Image.open(p).convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    tokens = []
    grid = int(max(1, num_tokens**0.5))
    cell = 32 // grid
    for i in range(num_tokens):
        gy, gx = divmod(i, grid)
        y0, x0 = gy * cell, gx * cell
        patch = arr[y0 : y0 + cell, x0 : x0 + cell].reshape(-1, 3).mean(axis=0)
        # Expand 3-D color to dim via seeded projection
        g = torch.Generator(device="cpu")
        g.manual_seed(1000 + i)
        basis = torch.randn(3, dim, generator=g)
        basis = F.normalize(basis, dim=0)
        tok = torch.from_numpy(patch).float() @ basis
        tokens.append(F.normalize(tok, dim=0))
    return torch.stack(tokens, dim=0).unsqueeze(0).to(device)


def prepare_i2v_conditioning(
    image_path: str | Path,
    prompt: str,
    *,
    latent_h: int = 32,
    latent_w: int = 32,
    context_dim: int = 768,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Bundle text + image understanding for neural I2V."""

    brief = image_prompt_brief(image_path)
    g = parse_prompt_ground(prompt)
    rewritten, neg = rewrite_prompt_for_adherence(g)
    full_prompt = f"{rewritten}. {brief.brief}" if brief.brief else rewritten
    if is_sexual(full_prompt):
        require_image_allowed(image_path, sexual=True, conditioning=True)
    context = encode_prompt_context(full_prompt, context_dim=context_dim, device=device)
    latent = image_to_latent_proxy(image_path, height=latent_h, width=latent_w, device=device)
    identity = image_to_identity_tokens(image_path, dim=context_dim, device=device)
    return {
        "prompt": full_prompt,
        "negative": neg,
        "context": context,
        "first_frame_latent": latent,
        "identity": identity,
        "brief": brief,
    }


# ==================================================================================================
# Restored from b654ae9:pipelines/video/video_text_encode.py
# ==================================================================================================
def encode_prompt_context_batch(
    prompts: list[str],
    *,
    context_dim: int = 768,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    mats = [encode_prompt_context(p, context_dim=context_dim, device=device) for p in prompts]
    # Pad to max L
    max_l = max(m.shape[1] for m in mats)
    dim = mats[0].shape[2]
    out = []
    for m in mats:
        if m.shape[1] < max_l:
            pad = torch.zeros(1, max_l - m.shape[1], dim, device=m.device)
            m = torch.cat([m, pad], dim=1)
        out.append(m)
    return torch.cat(out, dim=0)


def null_context(context_dim: int = 768, *, max_len: int = 8, device: str | torch.device = "cpu") -> torch.Tensor:
    """CFG-style null / empty prompt embedding."""
    return encode_prompt_context("", context_dim=context_dim, max_len=max_len, device=device)


@dataclass(frozen=True, slots=True)
class VideoFoundation:
    name: str
    path_or_id: str
    role: str  # t2v | i2v
    notes: str = ""


def list_video_foundations() -> list[VideoFoundation]:
    from utils.modeling.model_paths import (
        default_cogvideox_i2v_path,
        default_cogvideox_path,
        default_flf2v_foundation_path,
        default_hunyuan_i2v_path,
        default_hunyuan_video_path,
        default_live_portrait_path,
        default_ltx_video_path,
        default_mochi_path,
        default_open_sora_path,
        default_svd_path,
        default_v2v_path,
        default_vace_path,
        default_video_foundation_path,
        default_wan_animate_path,
        default_wan_i2v_path,
        default_wan_t2v_path,
    )

    return [
        VideoFoundation("default", default_video_foundation_path(), "t2v", "Wan TI2V prefer"),
        VideoFoundation("wan_t2v", default_wan_t2v_path(), "t2v"),
        VideoFoundation("wan_i2v", default_wan_i2v_path(), "i2v"),
        VideoFoundation("ltx", default_ltx_video_path(), "t2v", "LTX-2.3 prefer"),
        VideoFoundation("cogvideox", default_cogvideox_path(), "t2v", "STDiT twin to VideoDiT"),
        VideoFoundation("cogvideox_i2v", default_cogvideox_i2v_path(), "i2v"),
        VideoFoundation("hunyuan", default_hunyuan_video_path(), "t2v"),
        VideoFoundation("hunyuan_i2v", default_hunyuan_i2v_path(), "i2v"),
        VideoFoundation("mochi", default_mochi_path(), "t2v"),
        VideoFoundation("open_sora", default_open_sora_path(), "t2v"),
        VideoFoundation("svd", default_svd_path(), "i2v"),
        VideoFoundation("vace", default_vace_path(), "video_edit", "All-in-one edit / V2V control"),
        VideoFoundation("v2v", default_v2v_path(), "v2v", "SkyReels / VACE restyle"),
        VideoFoundation("flf2v", default_flf2v_foundation_path(), "flf2v", "First–last-frame Wan"),
        VideoFoundation("animate", default_wan_animate_path(), "video_animate"),
        VideoFoundation("portrait", default_live_portrait_path(), "video_portrait"),
    ]


def resolve_video_foundation(prefer: str = "default") -> VideoFoundation:
    """Pick a foundation by short name (``wan``, ``ltx``, ``vace``, ``v2v``, …)."""
    key = (prefer or "default").strip().lower().replace("-", "_")
    aliases = {
        "": "default",
        "auto": "default",
        "wan": "wan_t2v",
        "wan2": "wan_t2v",
        "wan2.2": "wan_t2v",
        "i2v": "wan_i2v",
        "cogvideo": "cogvideox",
        "cogvideox5b": "cogvideox",
        "opensora": "open_sora",
        "stable_video": "svd",
        "svd_xt": "svd",
        "edit": "vace",
        "video_edit": "vace",
        "vid2vid": "v2v",
        "video2video": "v2v",
        "first_last": "flf2v",
        "flf": "flf2v",
        "liveportrait": "portrait",
        "reenact": "portrait",
    }
    key = aliases.get(key, key)
    for f in list_video_foundations():
        if f.name == key:
            return f
    return list_video_foundations()[0]


def foundation_sample_hint(prefer: str = "default") -> dict[str, Any]:
    """Metadata for VIDEOMAX / neural_sample logs (no Diffusers load here)."""
    f = resolve_video_foundation(prefer)
    return {"foundation": f.name, "path_or_id": f.path_or_id, "role": f.role, "notes": f.notes}


# ==================================================================================================
# CLI: ``python -m pipelines.video.neural_sample [encode] ...``
# ==================================================================================================

_PROG = "python -m pipelines.video.neural_sample"


def _load_clip_latents(path: str | Path) -> torch.Tensor:
    """A latent clip file, ``(C, T, H, W)`` as ``trainers video`` reads them or ``(1, C, T, H, W)``, returned as
    ``(1, C, T, H, W)``; anything else raises naming the file."""
    clip = torch.load(path, map_location="cpu", weights_only=True)
    ok = isinstance(clip, torch.Tensor) and clip.is_floating_point() and clip.ndim in (4, 5)
    if not ok or (clip.ndim == 5 and clip.shape[0] != 1):
        got = tuple(clip.shape) if isinstance(clip, torch.Tensor) else type(clip).__name__
        raise ValueError(f"{path}: expected a (C, T, H, W) latent clip, got {got}")
    if not torch.isfinite(clip).all():
        raise ValueError(f"{path}: non-finite latents")
    return (clip if clip.ndim == 5 else clip[None]).float()


def _sample_main(argv: list[str]) -> int:
    """Sample a clip from a ``trainers video`` checkpoint (its EMA weights) and decode it with the VAE its training
    clips were encoded with. Writes PNG frames and ``latents.pt`` (a ``(C, T, H, W)`` clip that
    ``--context-latents`` continues), plus an mp4 when ffmpeg or OpenCV can encode one."""
    p = argparse.ArgumentParser(prog=_PROG, description=_sample_main.__doc__)
    p.add_argument("--ckpt", required=True, help="trainers video checkpoint")
    p.add_argument("--out", required=True, help="out.mp4 (frames go to out/) or a directory (adds video.mp4)")
    p.add_argument("--vae", default=DEFAULT_VIDEO_VAE, help="The VAE in the latents dir's latent_spec.json")
    p.add_argument("--vae-subfolder", default="")
    p.add_argument("--prompt", default="", help="Text context (as encode writes it); empty = unconditional")
    p.add_argument("--frames", type=int, default=8, help="Frames per window: the trainer's --frames")
    p.add_argument("--height", type=int, default=256, help="Pixels; a --context-latents clip sets its own size")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--cfg", type=float, default=1.0, help="Classifier-free guidance scale (needs --prompt)")
    p.add_argument("--shift", type=float, default=3.0, help="Flow-time shift: the trainer's --shift")
    p.add_argument("--solver", choices=("euler", "heun"), default="euler")
    p.add_argument("--first-frame", default=None, help="Image the clip starts on (image-to-video)")
    p.add_argument(
        "--context-latents", default=None, help="(C, T, H, W) latent clip to continue; needs --extend-frames"
    )
    p.add_argument("--extend-frames", type=int, default=0, help="Append this many frames, one window at a time")
    p.add_argument("--context-frames", type=int, default=None, help="Given frames per extension window (--frames // 2)")
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    k = args.frames // 2 if args.context_frames is None else args.context_frames
    if args.first_frame and args.context_latents:
        p.error("--first-frame and --context-latents are exclusive")
    if args.context_latents and args.extend_frames < 1:
        p.error("--context-latents needs --extend-frames N > 0 (how many frames to add)")
    if args.frames < 1 or args.extend_frames < 0 or not args.fps > 0:
        p.error("--frames and --fps must be positive and --extend-frames nonnegative")
    if (args.extend_frames or args.context_latents) and not 0 < k < args.frames:
        p.error("--context-frames must be between 1 and --frames - 1")
    for name in ("first_frame", "context_latents"):
        if getattr(args, name) and not Path(getattr(args, name)).is_file():
            p.error(f"--{name.replace('_', '-')} not found: {getattr(args, name)}")
    prompt = args.prompt.strip()
    if args.cfg != 1.0 and not prompt:
        p.error("--cfg needs --prompt (guidance contrasts it with the unconditional context)")
    sexual = is_sexual(prompt)
    if args.first_frame:
        require_image_allowed(args.first_frame, sexual=sexual, conditioning=True)

    device = torch.device(args.device)
    model = load_video_dit(args.ckpt, device=device)
    vae = load_video_vae(args.vae, subfolder=args.vae_subfolder, device=device)
    from utils.modeling.encoders import latent_spec

    channels, model_channels = latent_spec(vae).channels, int(getattr(model, "in_channels", 4))
    if channels != model_channels:
        raise ValueError(f"{args.vae} makes {channels}-channel latents; this checkpoint takes {model_channels}")
    f = vae_downscale(vae)
    ctx_proj = getattr(model, "context_proj", None)
    context = None
    if ctx_proj is not None:
        dim = int(ctx_proj.in_features)
        # No prompt is the trainer's unconditional input, a zero context (what a missing .ctx.pt trains).
        if prompt:
            context = encode_prompt_context(prompt, context_dim=dim, device=device)
        else:
            context = torch.zeros(1, dim, device=device)
    kw: dict[str, Any] = {
        "steps": args.steps,
        "context": context,
        "guidance_scale": args.cfg,
        "shift": args.shift,
        "heun": args.solver == "heun",
    }
    if args.context_latents:
        clip = _load_clip_latents(args.context_latents).to(device)
        if sexual:  # the clip conditions the output the way a first frame does
            require_image_allowed(decode_video_latents(vae, clip), sexual=True, conditioning=True)
        k = min(k, clip.shape[2])
        latents = extend_video_latents(
            model, clip, args.extend_frames, window=args.frames, context_frames=k, seed=args.seed, **kw
        )
    else:
        cell = f * int(getattr(model, "patch_size", 2))
        if args.height % cell or args.width % cell or min(args.height, args.width) < cell:
            p.error(f"--height and --width must be positive multiples of {cell} (VAE downscale x patch size)")
        first = None
        if args.first_frame:
            first = encode_video_frames(vae, _load_frames([args.first_frame], args.width, args.height))[:, 0][None]
        latents = sample_video_latents(
            model,
            frames=args.frames,
            height=args.height // f,
            width=args.width // f,
            first_frame_latent=first,
            seed=args.seed,
            device=device,
            **kw,
        )
        if args.extend_frames:
            latents = extend_video_latents(
                model, latents, args.extend_frames, window=args.frames, context_frames=k, seed=args.seed, **kw
            )

    frames = decode_video_latents(vae, latents)
    require_image_allowed(frames, sexual=sexual)
    out = Path(args.out)
    to_mp4 = out.suffix.lower() == ".mp4"
    frame_dir = out.with_suffix("") if to_mp4 else out
    paths: list[str | Path] = []
    for i, rgb in enumerate(frames):
        paths.append(frame_dir / f"frame_{i:04d}.png")
        save_frame_rgb(paths[-1], rgb)
    torch.save(latents[0].cpu(), frame_dir / "latents.pt")
    mp4 = out if to_mp4 else frame_dir / "video.mp4"
    if to_mp4 or ffmpeg_available() or importlib.util.find_spec("cv2") is not None:
        write_video_from_frames(paths, mp4, fps=args.fps)  # an explicit .mp4 without an encoder raises here
    else:
        mp4 = None
    size = f"{frames.shape[2]}x{frames.shape[1]}"
    print(f"Wrote {len(paths)} frames ({size}) and latents.pt to {frame_dir}" + (f", video {mp4}" if mp4 else ""))
    return 0


def _encode_main(argv: list[str]) -> int:
    """Encode a video into a ``(C, T, H, W)`` latent clip for ``trainers video --latents-dir``, with the caption's
    ``<stem>.ctx.pt`` context and the folder's ``latent_spec.json`` (the VAE to sample with). One folder holds one
    latent space: a different VAE than its ``latent_spec.json`` records is refused."""
    p = argparse.ArgumentParser(prog=f"{_PROG} encode", description=_encode_main.__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True, help="Clip file (.pt) in the latents dir you will train on")
    p.add_argument("--prompt", default="", help="Caption, saved as <stem>.ctx.pt")
    p.add_argument("--context-dim", type=int, default=768, help="The trainer's --context-dim")
    p.add_argument("--vae", default=DEFAULT_VIDEO_VAE)
    p.add_argument("--vae-subfolder", default="")
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--fps", type=float, default=None, help="Resample to this frame rate first")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    out = Path(args.out)
    if out.suffix != ".pt" or out.name.endswith(".ctx.pt"):
        p.error("--out must be a .pt file (and not .ctx.pt, the trainer's context files)")
    if not Path(args.video).is_file():
        p.error(f"--video not found: {args.video}")
    prompt = args.prompt.strip()
    # The text guard runs before any video is read.
    context = encode_prompt_context(prompt, context_dim=args.context_dim)[0] if prompt else None
    vae = load_video_vae(args.vae, subfolder=args.vae_subfolder, device=args.device)
    f = vae_downscale(vae)
    if args.height % f or args.width % f or min(args.height, args.width) < f:
        p.error(f"--height and --width must be positive multiples of the VAE downscale {f}")
    from utils.modeling.encoders import latent_spec

    s = latent_spec(vae)
    spec = {"vae": args.vae, "subfolder": args.vae_subfolder, "autoencoder_type": "kl"}
    spec.update(channels=s.channels, scale=s.scale, shift=s.shift)  # what precompute-latents records
    spec_path = out.parent / "latent_spec.json"
    if spec_path.is_file() and json.loads(spec_path.read_text(encoding="utf-8")) != spec:
        raise ValueError(f"{spec_path} records another latent space than {spec}; use one VAE per latents dir")
    with tempfile.TemporaryDirectory() as tmp:
        paths = extract_frames(args.video, tmp, max_frames=args.max_frames, fps=args.fps)
        if not paths:
            raise ValueError(f"{args.video}: no frames decoded")
        require_image_allowed(paths, sexual=is_sexual(prompt), conditioning=True)
        latents = encode_video_frames(vae, _load_frames(paths, args.width, args.height))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(latents.cpu(), out)
    if context is not None:
        torch.save(context.cpu(), out.with_name(out.stem + ".ctx.pt"))
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"Wrote {out} {tuple(latents.shape)}" + (" and its .ctx.pt" if context is not None else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    """``encode ...`` turns a video into a training clip; anything else samples. ``--help`` on each lists options."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["encode"]:
        return _encode_main(argv[1:])
    return _sample_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
