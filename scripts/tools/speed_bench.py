#!/usr/bin/env python3
"""Speed harness for the SDX denoisers: training step, sampling latency, data loading and peak VRAM.

    python -m scripts.tools speed_bench --out results/speed/baseline.json                # every model, CUDA
    python -m scripts.tools speed_bench --models video --adamw fused --compile-blocks     # one change at a time
    python -m scripts.tools speed_bench --models image --profile results/speed/prof       # torch.profiler tables
    python -m scripts.tools speed_bench --tiny --device cpu                               # smoke run (tests)

Inputs are synthetic, at the fixed configurations each ``_*_case`` documents (``config`` in the output), so runs
compare across commits. How the numbers are taken (docs/v15/audit/velocity.md):

* a training step is the trainer's: loss under bf16 autocast (CUDA), backward, grad-norm clip at 1, AdamW, EMA.
  Every timed step is bracketed by ``torch.cuda.synchronize``; the ``--warmup`` steps before them (cold: CUDA
  context, cuDNN autotuning, torch.compile) are reported apart from the warm median and interquartile range.
* ``pipelined_ms`` is ``--iters`` steps behind one synchronize: the throughput of a trainer with no host sync.
* peak memory is ``max_memory_allocated`` / ``max_memory_reserved`` over the warm steps.
* ``phases_median_ms`` splits a step into forward / backward / clip / optimizer / EMA, each ended by a synchronize
  (so CPU launch time is not hidden); ``--nvtx`` marks the same phases for Nsight Systems.
* sampling runs the real sampler (video, audio) or a model-only Euler + CFG loop (image) end to end.
* data loading times ``next()`` on the trainer's own Dataset + DataLoader over synthetic files in its layout:
  the first epoch (files just written: first touch) apart from the steady state after it.
* run it alone on the GPU: another process's kernels and memory skew both time and memory.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODELS = ("image", "video", "video-perm", "audio")
PHASES = ("forward", "backward", "clip", "optimizer", "ema")  # one training step, in order
Batch = tuple[Tensor, ...]


@dataclass
class Case:
    """One model at one fixed configuration; every callable mirrors what its trainer or sampler does."""

    name: str
    config: str
    batch: int
    build: Callable[[torch.device], nn.Module]
    inputs: Callable[[torch.device], Batch]
    loss: Callable[[nn.Module, Batch], Tensor]
    ema: Callable[[nn.Module, nn.Module, int], None]
    sample: Callable[[nn.Module, torch.device], Tensor]
    loader: Callable[[Path, int, torch.device], DataLoader[Any]] | None = None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize(ms: list[float]) -> dict[str, float]:
    """Median and interquartile range of millisecond timings; raises ValueError on an empty list."""
    if not ms:
        raise ValueError("no timings to summarize")
    q1, _, q3 = statistics.quantiles(ms, n=4, method="inclusive") if len(ms) > 1 else (ms[0],) * 3
    return {"median_ms": statistics.median(ms), "p25_ms": q1, "p75_ms": q3, "iqr_ms": q3 - q1, "n": float(len(ms))}


def _timed(fn: Callable[[], object], n: int, device: torch.device) -> list[float]:
    out: list[float] = []
    for _ in range(n):
        _sync(device)
        t0 = time.perf_counter()
        _ = fn()
        _sync(device)
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def _forever(loader: Iterable[object]) -> Iterator[object]:
    """Endless batches, a fresh pass (and reshuffle) per epoch, as the trainers loop."""
    while True:
        yield from loader


# --- cases -----------------------------------------------------------------------------------------------------------


def _image_case(tiny: bool, batch: int | None = None) -> Case:
    """DiT-S/2-Text at 256 px (latent 4x32x32 = 256 tokens), T5-XXL-shaped text (300 x 4096), batch 8,
    learn_sigma (8 output channels) as ``train.py`` builds it; flow-matching loss via the shared helper."""
    from diffusion.flow_matching import flow_matching_per_sample_losses
    from models.dit_text import DiT_Text
    from training.loop import ema_decay_at, update_ema
    from utils.modeling.architecture import instantiate_dit_text

    b, side, text_len, text_dim, steps = (2, 8, 8, 32, 2) if tiny else (8, 32, 300, 4096, 20)
    b = batch or b

    def build(device: torch.device) -> nn.Module:
        # train.py drops captions to "" before encoding, so its models carry no in-model caption dropout.
        if tiny:
            model = DiT_Text(input_size=side, depth=2, hidden_size=64, num_heads=4, text_dim=text_dim,
                             class_dropout_prob=0.0)  # fmt: skip
        else:
            kw = {"class_dropout_prob": 0.0}
            model = instantiate_dit_text("DiT-S/2-Text", image_size=side * 8, text_dim=text_dim, extra_kwargs=kw)
        return model.to(device)

    def inputs(device: torch.device) -> Batch:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32  # train.py's train_dtype
        x0 = torch.randn(b, 4, side, side, device=device).to(dtype)
        return x0, torch.randn(b, text_len, text_dim, device=device).to(dtype)

    def loss(model: nn.Module, batch: Batch) -> Tensor:
        x0, text = batch
        kw = {"encoder_hidden_states": text}
        return flow_matching_per_sample_losses(model, x0, torch.randn_like(x0), 1000, kw, logit_normal=True).mean()

    @torch.inference_mode()
    def sample(model: nn.Module, device: torch.device) -> Tensor:
        x = torch.randn(1, 4, side, side, device=device)
        text = torch.randn(2, text_len, text_dim, device=device)  # conditional + unconditional rows
        grid: list[float] = torch.linspace(1.0, 0.0, steps + 1).tolist()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):  # sample.py amp "auto"
            for s, s_next in zip(grid[:-1], grid[1:], strict=True):
                t = torch.full((2,), round(s * 999), device=device, dtype=torch.long)
                out: Tensor = model(torch.cat([x, x]), t, encoder_hidden_states=text)
                vc, vu = out[:, :4].float().chunk(2)
                x = x + (s_next - s) * (vu + 4.5 * (vc - vu))
        return x

    return Case(
        name="image",
        config=f"{'tiny DiT_Text' if tiny else 'DiT-S/2-Text'} latent 4x{side}x{side}, text {text_len}x{text_dim}, "
        f"batch {b}; sample: {steps} Euler steps, CFG batch 2, bf16 autocast",
        batch=b,
        build=build,
        inputs=inputs,
        loss=loss,
        ema=lambda ema, model, step: update_ema(ema, model, ema_decay_at(step, 0.9999)),
        sample=sample,
    )


def _video_case(permanent: bool, tiny: bool, batch: int | None = None) -> Case:
    """VideoDiT-S/2 (or PermanentVideoDiT-S/2, the trainer default) on 8 frames of 4x32x32 latents (256 px), batch 2,
    a 32-token 768-d context; the ``trainers video`` loss (shift 3, slot permanence 0.1) and sampler (12 steps)."""
    from diffusion.flow_matching import flow_time_to_index, sample_flow_time
    from models.video_dit import permanence_consistency_loss
    from pipelines.video.neural_sample import load_video_dit, sample_video_latents
    from training.loop import ema_decay_at, update_ema

    from scripts.tools.trainers import _collate_video, _VideoLatentClips  # pyright: ignore[reportPrivateUsage]

    prefix = "PermanentVideoDiT" if permanent else "VideoDiT"
    name = f"{prefix}-{'XS' if tiny else 'S'}/2"
    b, frames, side, ctx_len, ctx_dim, steps = (1, 2, 8, 4, 16, 2) if tiny else (2, 8, 32, 32, 768, 12)
    b = batch or b

    def build(device: torch.device) -> nn.Module:
        return load_video_dit(None, model_name=name, context_dim=ctx_dim, device=device).train()

    def inputs(device: torch.device) -> Batch:
        return torch.randn(b, 4, frames, side, side, device=device), torch.randn(b, ctx_len, ctx_dim, device=device)

    def loss(model: nn.Module, batch: Batch) -> Tensor:  # the body of ``_video_main``'s step (no i2v / frame noise)
        x0, ctx = batch
        eps = torch.randn_like(x0)
        t_idx = flow_time_to_index(sample_flow_time(b, logit_normal=True, shift=3.0, device=x0.device), 1000)
        s = (t_idx.float() / 999.0).view(b, 1, 1, 1, 1)
        kw: dict[str, Any] = {"context": ctx, **({"return_slots": True} if permanent else {})}
        out: Tensor | tuple[Tensor, Tensor] = model((1.0 - s) * x0 + s * eps, t_idx, **kw)
        slots = None
        if isinstance(out, tuple):
            out, slots = out
        weight = torch.ones(b, 1, frames, 1, 1, device=x0.device)
        se = (out.float() - (eps - x0)).pow(2) * weight
        fm = se.sum() / weight.expand_as(se).sum()
        return fm if slots is None else fm + 0.1 * permanence_consistency_loss(slots.float())

    def sample(model: nn.Module, device: torch.device) -> Tensor:
        ctx = torch.randn(1, ctx_len, ctx_dim, device=device)
        return sample_video_latents(model.eval(), frames=frames, height=side, width=side, steps=steps, context=ctx,
                                    device=device)  # fmt: skip

    def loader(root: Path, workers: int, device: torch.device) -> DataLoader[Any]:
        g = torch.Generator().manual_seed(0)
        for i in range(32 * b):  # clips twice the window, as the trainer crops random windows
            torch.save(torch.randn(4, 2 * frames, side, side, generator=g), root / f"clip{i:04d}.pt")
            torch.save(torch.randn(ctx_len, ctx_dim, generator=g), root / f"clip{i:04d}.ctx.pt")
        ds = _VideoLatentClips(sorted(root.glob("clip????.pt")), frames, ctx_dim, cond_dropout=0.1)
        return DataLoader(ds, batch_size=b, shuffle=True, num_workers=workers, collate_fn=_collate_video,
                          pin_memory=device.type == "cuda", persistent_workers=workers > 0)  # fmt: skip

    return Case(
        name="video-perm" if permanent else "video",
        config=f"{name} {frames} frames 4x{side}x{side}, context {ctx_len}x{ctx_dim}, batch {b}; "
        f"sample: {steps} steps, CFG off, fp32 (sampler default)",
        batch=b,
        build=build,
        inputs=inputs,
        loss=loss,
        ema=lambda ema, model, step: update_ema(ema, model, ema_decay_at(step, 0.999)),
        sample=sample,
        loader=loader,
    )


def _audio_case(tiny: bool, batch: int | None = None) -> Case:
    """AudioDiT-S on 5 s of 24 kHz mono (STFT 1024/256: 469 frames of 1026 values), batch 8, a 32-token 768-d
    context; ``trainers audio`` loss (flow only) and EMA, ``generate_audio`` (50 Euler steps, CFG 3, fp32)."""
    from models.audio_dit import audio_flow_loss
    from pipelines.audio.audio_dit import WavClipDataset, build_model, collate_audio, generate_audio
    from utils.audio.wav import write_wav
    from utils.modeling.audio_stft import STFTRepr

    rep = STFTRepr(8000, 256, 64, 1) if tiny else STFTRepr(24000, 1024, 256, 1)
    b, seconds, ctx_len, ctx_dim, steps = (2, 0.25, 4, 16, 2) if tiny else (8, 5.0, 32, 768, 50)
    b = batch or b
    clip = rep.num_samples(rep.num_frames(int(seconds * rep.sample_rate)))

    def build(device: torch.device) -> nn.Module:
        return build_model("AudioDiT-tiny" if tiny else "AudioDiT-S", rep, ctx_dim).to(device).train()

    def inputs(device: torch.device) -> Batch:
        return 0.1 * torch.randn(b, 1, clip, device=device), torch.randn(b, ctx_len, ctx_dim, device=device)

    def loss(model: nn.Module, batch: Batch) -> Tensor:  # train_main's step: encode, condition dropout, flow loss
        wav, ctx = batch
        x0 = rep.encode(wav)
        keep = (torch.rand(ctx.shape[0], 1, 1, device=ctx.device) >= 0.1).to(ctx.dtype)
        return audio_flow_loss(model, x0, context=ctx * keep, repr=rep)[0]

    @torch.no_grad()
    def ema(ema_model: nn.Module, model: nn.Module, step: int) -> None:  # train_main's per-parameter lerp
        decay = min(0.999, (1.0 + step) / (10.0 + step))
        for e, q in zip(ema_model.parameters(), model.parameters(), strict=True):
            _ = e.lerp_(q, 1.0 - decay)

    def sample(model: nn.Module, device: torch.device) -> Tensor:
        ctx = torch.randn(ctx_len, ctx_dim)
        return generate_audio(model.eval(), rep, seconds, context=ctx, steps=steps, cfg_scale=3.0, device=device)

    def loader(root: Path, workers: int, device: torch.device) -> DataLoader[Any]:
        del device  # train_main's DataLoader does not pin memory
        g = torch.Generator().manual_seed(0)
        for i in range(4 * b):
            _ = write_wav(
                root / f"clip{i:04d}.wav", 0.1 * torch.randn(1, 2 * clip, generator=g).numpy(), rep.sample_rate
            )
            torch.save(torch.randn(ctx_len, ctx_dim, generator=g), root / f"clip{i:04d}.ctx.pt")
        ds = WavClipDataset(root, rep, clip, ctx_dim)
        return DataLoader(ds, batch_size=b, shuffle=True, drop_last=True, num_workers=workers,
                          collate_fn=collate_audio, persistent_workers=workers > 0)  # fmt: skip

    return Case(
        name="audio",
        config=f"{'AudioDiT-tiny' if tiny else 'AudioDiT-S'} {seconds:g} s @ {rep.sample_rate} Hz "
        f"({rep.num_frames(clip)} frames x {rep.repr_channels * rep.freq_bins}), context {ctx_len}x{ctx_dim}, "
        f"batch {b}; sample: {steps} Euler steps, CFG 3, fp32",
        batch=b,
        build=build,
        inputs=inputs,
        loss=loss,
        ema=ema,
        sample=sample,
        loader=loader,
    )


def make_case(name: str, tiny: bool = False, batch: int | None = None) -> Case:
    """The benchmark case called ``name`` (one of :data:`MODELS`), at its documented training batch unless ``batch``
    is given; raises ValueError for an unknown name."""
    if name == "image":
        return _image_case(tiny, batch)
    if name in ("video", "video-perm"):
        return _video_case(name == "video-perm", tiny, batch)
    if name == "audio":
        return _audio_case(tiny, batch)
    raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODELS)}")


# --- measurement -----------------------------------------------------------------------------------------------------


def _optimizer(model: nn.Module, kind: str) -> torch.optim.Optimizer:
    """AdamW as the trainers build it: ``default`` lets torch pick (foreach on CUDA), or force one implementation."""
    if kind == "fused":
        return torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    if kind == "foreach":
        return torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)
    return torch.optim.AdamW(model.parameters(), lr=1e-4)


def bench_case(case: Case, device: torch.device, args: argparse.Namespace) -> dict[str, Any]:
    """Train-step, sampling and data-loading numbers for one case (see the module docstring for the method)."""
    torch.manual_seed(0)
    model = case.build(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if args.compile_blocks:
        for block in model.get_submodule("blocks").children():
            block.compile()  # in place, as ``trainers video --compile``
    opt = _optimizer(model, args.adamw)
    batch = case.inputs(device)
    amp = device.type == "cuda"
    step = 0
    nvtx = args.nvtx and device.type == "cuda"

    def train_step(phase_ms: dict[str, list[float]] | None = None) -> None:
        """One step; with ``phase_ms`` every phase ends in a synchronize and its wall time is appended there."""
        nonlocal step
        last = time.perf_counter()

        def mark(phase: str) -> None:
            """Close ``phase`` and open the next one."""
            nonlocal last
            if nvtx:
                torch.cuda.nvtx.range_pop()
            if phase_ms is not None:
                _sync(device)
                now = time.perf_counter()
                phase_ms.setdefault(phase, []).append((now - last) * 1e3)
                last = now
            if nvtx and phase != PHASES[-1]:
                _ = torch.cuda.nvtx.range_push(f"{case.name}/{PHASES[PHASES.index(phase) + 1]}")

        if nvtx:
            _ = torch.cuda.nvtx.range_push(f"{case.name}/{PHASES[0]}")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = case.loss(model, batch)
        mark("forward")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        mark("backward")
        _ = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        mark("clip")
        _ = opt.step()
        mark("optimizer")
        case.ema(ema, model, step)
        mark("ema")
        step += 1

    out: dict[str, Any] = {"model": case.name, "config": case.config}
    out["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
    cold = _timed(train_step, args.warmup, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    warm = summarize(_timed(train_step, args.iters, device))
    train: dict[str, Any] = {"cold_first_ms": cold[0], "cold_ms": cold, **warm}
    train["samples_per_s"] = case.batch / (warm["median_ms"] / 1e3)
    if device.type == "cuda":
        train["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        train["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        train_step()
    _sync(device)
    train["pipelined_ms"] = (time.perf_counter() - t0) * 1e3 / args.iters
    phase_ms: dict[str, list[float]] = {}
    for _ in range(args.iters):
        train_step(phase_ms)
    train["phases_median_ms"] = {k: statistics.median(v) for k, v in phase_ms.items()}
    out["train"] = train

    if args.profile:
        out["profile"] = _profile(train_step, device, Path(args.profile) / f"{case.name}_train", args.profile_steps)

    if args.sample_runs > 0:
        _ = model.eval()
        sampler_model: nn.Module = model
        if args.compile_sample:
            sampler_model = cast(nn.Module, torch.compile(model, mode="reduce-overhead"))

        def run() -> Tensor:
            if not nvtx:
                return case.sample(sampler_model, device)
            with torch.cuda.nvtx.range(f"{case.name}/sample"):
                return case.sample(sampler_model, device)

        cold_s = _timed(run, 1, device)
        out["sample"] = {"cold_ms": cold_s[0], **summarize(_timed(run, args.sample_runs, device))}
        if args.profile:
            out["sample_profile"] = _profile(run, device, Path(args.profile) / f"{case.name}_sample", 1)

    if args.data_batches > 0 and case.loader is not None:
        with tempfile.TemporaryDirectory() as tmp:
            loader = case.loader(Path(tmp), args.num_workers, device)
            it = _forever(loader)
            # The first epoch reads files just written (first touch: an antivirus scan and a cold page cache on
            # Windows); later epochs are the steady state of a long run over the same files.
            first = _timed(lambda: next(it), len(loader), torch.device("cpu"))
            warm_data = summarize(_timed(lambda: next(it), args.data_batches, torch.device("cpu")))
            out["data"] = {"num_workers": args.num_workers, "first_epoch": summarize(first), **warm_data}
            del it, loader  # stop persistent workers before the directory goes
    return out


def _profile(fn: Callable[[], object], device: torch.device, path: Path, steps: int) -> dict[str, Any]:
    """``steps`` calls of ``fn`` under torch.profiler: the top operators by self device (else CPU) time, written to
    ``<path>.txt``, plus the device-busy fraction of the wall time (low = launch / host bound)."""
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    _sync(device)
    t0 = time.perf_counter()
    with profile(activities=acts) as prof:
        for _ in range(steps):
            _ = fn()
        _sync(device)
    wall_ms = (time.perf_counter() - t0) * 1e3
    events = prof.key_averages()
    times = {e.key: float(e.self_device_time_total) for e in events}
    timer = "device"
    if sum(times.values()) <= 0:  # CPU run, or CUPTI unavailable (it fails on sm_120 with torch 2.11+cu128)
        times, timer = {e.key: float(e.self_cpu_time_total) for e in events}, "cpu"
    sort = "self_cuda_time_total" if timer == "device" else "self_cpu_time_total"
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.with_suffix(".txt").write_text(events.table(sort_by=sort, row_limit=40), encoding="utf-8")
    total_us = max(sum(times.values()), 1e-9)
    top = sorted(times.items(), key=lambda kv: kv[1], reverse=True)[:12]
    return {
        "timer": timer,
        "wall_ms_per_call": wall_ms / steps,
        "self_ms_per_call": total_us / 1e3 / steps,
        "top_ops": [{"op": k, "self_ms_per_call": v / 1e3 / steps, "share": v / total_us} for k, v in top],
    }


def environment() -> dict[str, Any]:
    """Versions and hardware the numbers came from."""
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    for mod in ("triton", "xformers"):
        try:
            env[mod] = str(__import__(mod).__version__)
        except ImportError:
            env[mod] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu=p.name, sm=f"{p.major}.{p.minor}", sms=p.multi_processor_count, vram_gib=p.total_memory / 2**30)
        try:
            q = "--query-gpu=driver_version,memory.used,utilization.gpu"
            smi = subprocess.run(["nvidia-smi", q, "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
            env["nvidia_smi_before"] = smi.stdout.strip()  # driver, memory other processes hold, utilization
        except (OSError, subprocess.SubprocessError) as exc:
            env["nvidia_smi_before"] = f"unavailable: {exc}"
    return env


def _row(r: dict[str, Any]) -> str:
    t, s, d = r["train"], r.get("sample", {}), r.get("data", {})
    mem = f"{t['peak_allocated_mib']:.0f}/{t['peak_reserved_mib']:.0f}" if "peak_allocated_mib" in t else "-"
    smp = f"{s['median_ms']:.1f} (IQR {s['iqr_ms']:.1f})" if s else "-"
    dat = f"{d['median_ms']:.2f}" if d else "-"
    return (
        f"| {r['model']} | {t['median_ms']:.2f} (IQR {t['iqr_ms']:.2f}) | {t['pipelined_ms']:.2f} | "
        f"{t['samples_per_s']:.1f} | {t['cold_first_ms']:.0f} | {mem} | {smp} | {dat} |"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m scripts.tools speed_bench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    _ = p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    _ = p.add_argument("--device", default="cuda")
    _ = p.add_argument("--tiny", action="store_true", help="Smallest configurations (CPU smoke runs)")
    _ = p.add_argument("--warmup", type=int, default=5, help="Cold steps before timing")
    _ = p.add_argument("--iters", type=int, default=20, help="Timed training steps")
    _ = p.add_argument("--sample-runs", type=int, default=3, help="Timed sampling runs after one cold run (0 = skip)")
    _ = p.add_argument("--data-batches", type=int, default=20, help="Timed DataLoader batches (0 = skip)")
    _ = p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers for the data-loading timing")
    _ = p.add_argument("--adamw", choices=("default", "foreach", "fused"), default="default")
    _ = p.add_argument("--batch", type=int, default=None, help="Training batch for every model (default: each case's)")
    _ = p.add_argument("--compile-blocks", action="store_true", help="torch.compile every block in place")
    _ = p.add_argument(
        "--compile-sample",
        action="store_true",
        help="Sample with torch.compile(model, mode='reduce-overhead') (CUDA graphs), as sample.py --compile-inference",
    )
    _ = p.add_argument("--profile", type=str, default="", help="Directory for torch.profiler tables (adds time)")
    _ = p.add_argument("--profile-steps", type=int, default=3)
    _ = p.add_argument("--nvtx", action="store_true", help="NVTX ranges per training phase (for nsys)")
    _ = p.add_argument("--out", type=str, default="", help="Write the JSON record here")
    args = p.parse_args(argv)
    if args.warmup < 1 or args.iters < 2 or args.profile_steps < 1:
        p.error("--warmup and --profile-steps must be >= 1 and --iters >= 2")
    if min(args.sample_runs, args.data_batches, args.num_workers) < 0:
        p.error("--sample-runs, --data-batches and --num-workers must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is not available; pass --device cpu")

    results: list[dict[str, Any]] = []
    record = {"env": environment(), "settings": vars(args), "results": results}
    print("| model | train step ms (warm median) | pipelined ms | samples/s | cold 1st ms | peak alloc/reserved MiB "
          "| sample ms | data ms/batch |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for name in args.models:
        results.append(bench_case(make_case(name, args.tiny, args.batch), device, args))
        print(_row(results[-1]), flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        _ = Path(args.out).write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
