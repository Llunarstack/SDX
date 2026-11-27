"""Train and sample AudioDiT (``models.audio_dit``) on WAV clips.

    python -m scripts.tools trainers audio --data-dir data/audio --out results/audio_dit/last.pt --steps 20000
    python -m scripts.tools audio_generate --ckpt results/audio_dit/last.pt --out out.wav --seconds 5 --cfg 3

Data: a directory (searched recursively) of WAV clips, each optionally with a sibling ``<stem>.ctx.pt`` text context,
``(Dc,)`` pooled or ``(L, Dc)`` sequence (e.g. cached T5 states). Missing context = zeros, which is also the
classifier-free-guidance null that ``--cond-drop`` trains. Clips are resampled to the representation's rate, randomly
cropped (zero-padded if short). With no WAVs the trainer runs on a synthetic tone/chirp/impulse smoke batch.

Checkpoints hold the live and EMA weights, the optimizer, the step and the ``STFTRepr`` settings, so ``--resume``
continues a run and sampling decodes with exactly the transform the model was trained on.
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from pathlib import Path

import torch
from models.audio_dit import AudioDiT_models, audio_flow_loss, euler_sample
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from utils.modeling.audio_stft import STFTRepr, read_wav, write_wav

_TRAIN_PROG = "python -m scripts.tools trainers audio"
_SAMPLE_PROG = "python -m scripts.tools audio_generate"


def _context_2d(ctx: Tensor) -> Tensor:
    return ctx[None] if ctx.ndim == 1 else ctx


def collate_audio(batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    """Stack waveforms; pad sequence contexts to the longest ``L`` with zeros.

    ponytail: no attention mask, so padding dilutes cross-attention / mean pooling for short prompts; add a key mask
    when prompts vary a lot in length.
    """
    wavs = torch.stack([w for w, _ in batch])
    ctxs = [c for _, c in batch]
    length = max(c.shape[0] for c in ctxs)
    return wavs, torch.stack([torch.cat([c, c.new_zeros(length - c.shape[0], c.shape[1])]) for c in ctxs])


class WavClipDataset(Dataset):
    """Random ``clip_samples`` crops of every ``*.wav`` under ``root`` plus their ``<stem>.ctx.pt`` contexts."""

    def __init__(self, root: str | Path, rep: STFTRepr, clip_samples: int, context_dim: int | None) -> None:
        self.paths = sorted(Path(root).rglob("*.wav")) if root and Path(root).is_dir() else []
        self.rep, self.clip, self.context_dim = rep, int(clip_samples), context_dim

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        path = self.paths[idx]
        wav = torch.from_numpy(read_wav(path, self.rep.sample_rate, self.rep.channels))
        if wav.shape[-1] > self.clip:
            start = random.randint(0, wav.shape[-1] - self.clip)
            wav = wav[:, start : start + self.clip]
        else:
            wav = torch.nn.functional.pad(wav, (0, self.clip - wav.shape[-1]))
        ctx_path = path.with_suffix(".ctx.pt")
        if self.context_dim and ctx_path.is_file():
            ctx = _context_2d(torch.load(ctx_path, map_location="cpu", weights_only=True).float())
        else:
            ctx = torch.zeros(1, self.context_dim or 1)
        return wav, ctx


def synthetic_batch(batch: int, rep: STFTRepr, clip_samples: int, seed: int = 0) -> Tensor:
    """Smoke-test audio ``(B, C, N)``: decaying harmonic tones with a sharp attack, a chirp and a click train, so the
    batch exercises attacks, decay tails and wideband detail."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(clip_samples) / rep.sample_rate
    out = []
    for i in range(batch):
        kind = i % 3
        f0 = 110.0 * 2 ** (float(torch.rand(1, generator=g)) * 3)
        if kind == 0:
            x = sum(torch.sin(2 * math.pi * f0 * k * t) / k for k in range(1, 6)) * torch.exp(-3.0 * t)
        elif kind == 1:
            x = torch.sin(2 * math.pi * (f0 * t + 0.5 * 2000.0 * t**2 / t[-1].clamp_min(1e-3)))
        else:
            x = torch.zeros_like(t)
            x[:: rep.sample_rate // 4] = 1.0
        out.append(0.3 * x / x.abs().max().clamp_min(1e-6))
    return torch.stack(out)[:, None].repeat(1, rep.channels, 1)


def _pick_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available; using CPU.", file=sys.stderr)
        return torch.device("cpu")
    return torch.device(name)


def build_model(model_name: str, rep: STFTRepr, context_dim: int | None) -> torch.nn.Module:
    if model_name not in AudioDiT_models:
        raise ValueError(f"unknown --model {model_name!r}; choose from {', '.join(AudioDiT_models)}")
    return AudioDiT_models[model_name](
        in_channels=rep.repr_channels, freq_bins=rep.freq_bins, context_dim=context_dim or None
    )


def train_main(argv: list[str] | None = None) -> int:
    """Train AudioDiT with flow matching (+ optional multi-resolution STFT loss) on a directory of WAV clips."""
    p = argparse.ArgumentParser(prog=_TRAIN_PROG, description=train_main.__doc__)
    p.add_argument("--data-dir", type=str, default="", help="WAV clips (recursive); empty -> synthetic smoke batch")
    p.add_argument("--out", type=str, default="results/audio_dit/last.pt")
    p.add_argument("--model", type=str, default="AudioDiT-S", choices=sorted(AudioDiT_models))
    p.add_argument("--sample-rate", type=int, default=24000)
    p.add_argument("--channels", type=int, default=1, choices=(1, 2))
    p.add_argument("--n-fft", type=int, default=1024)
    p.add_argument("--hop", type=int, default=256)
    p.add_argument("--stft-scale", type=float, default=1.0, help="Representation gain; aim for std ~1 (logged)")
    p.add_argument("--clip-seconds", type=float, default=5.0)
    p.add_argument("--context-dim", type=int, default=768, help="Text context width; 0 = unconditional model")
    p.add_argument("--cond-drop", type=float, default=0.1, help="Context dropout to zeros (CFG null)")
    p.add_argument("--spectral-weight", type=float, default=0.0, help="Multi-resolution STFT loss weight (0 = off)")
    p.add_argument("--shift", type=float, default=1.0, help="SD3 time shift for training-time sampling of s")
    p.add_argument("--steps", type=int, default=1000, help="Total optimizer steps (resume continues to this)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--resume", type=str, default="", help="Checkpoint to continue (model, EMA, optimizer, step)")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _pick_device(args.device)
    resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume is not None:  # the transform and architecture come from the checkpoint, not the flags
        rep = STFTRepr(**resume["repr"])
        args.model, args.context_dim = resume["model_name"], int(resume["context_dim"] or 0)
    else:
        rep = STFTRepr(args.sample_rate, args.n_fft, args.hop, args.channels, scale=args.stft_scale)
    clip = rep.num_samples(rep.num_frames(int(args.clip_seconds * rep.sample_rate)))
    ctx_dim = int(args.context_dim) or None

    model = build_model(args.model, rep, ctx_dim).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    step = 0
    if resume is not None:
        model.load_state_dict(resume["model"])
        ema.load_state_dict(resume["ema"])
        opt.load_state_dict(resume["opt"])
        step = int(resume["step"])
        print(f"Resumed {args.resume} at step {step}")
    print(f"{args.model}: {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M params, repr {rep.to_dict()}")

    data = WavClipDataset(args.data_dir, rep, clip, ctx_dim)
    if len(data):
        loader = DataLoader(
            data, batch_size=args.batch, shuffle=True, drop_last=len(data) >= args.batch,
            num_workers=args.num_workers, collate_fn=collate_audio,
        )  # fmt: skip
        print(f"{len(data)} clips under {args.data_dir}")
    else:
        smoke = synthetic_batch(args.batch, rep, clip, seed=args.seed)
        loader = [(smoke, torch.zeros(args.batch, 1, ctx_dim or 1))]
        print("No WAV clips found; training on the synthetic smoke batch.")

    def save(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step}
        meta = {"model_name": args.model, "context_dim": ctx_dim, "repr": rep.to_dict(), "args": vars(args)}
        torch.save({**state, **meta}, path)

    out = Path(args.out)
    use_bf16 = device.type == "cuda"
    model.train()
    while step < args.steps:
        for wav, ctx in loader:
            if step >= args.steps:
                break
            x0 = rep.encode(wav.to(device))
            if step == 0:
                print(f"representation std {float(x0.std()):.3f} (tune --stft-scale toward ~1)")
            context = None
            if ctx_dim:
                context = ctx.to(device)
                keep = (torch.rand(context.shape[0], 1, 1, device=device) >= args.cond_drop).to(context.dtype)
                context = context * keep
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, logs = audio_flow_loss(
                    model, x0, context=context, repr=rep, spectral_weight=args.spectral_weight, shift=args.shift
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            decay = min(float(args.ema_decay), (1.0 + step) / (10.0 + step))  # warmup, as training.loop.ema_decay_at
            with torch.no_grad():
                for e, q in zip(ema.parameters(), model.parameters(), strict=True):
                    e.lerp_(q, 1.0 - decay)
            if step % args.log_every == 0 or step == 1:
                print(
                    f"step={step} loss={float(loss.detach()):.5f} " + " ".join(f"{k}={v:.5f}" for k, v in logs.items())
                )
            if args.save_every and step % args.save_every == 0:
                save(out)
    save(out)
    print(f"Wrote {out} (step {step})")
    return 0


def load_audio_dit(ckpt: str | Path, device: str | torch.device = "cpu", *, use_ema: bool = True):
    """``(model, STFTRepr, context_dim)`` from a :func:`train_main` checkpoint, in eval mode."""
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    rep = STFTRepr(**state["repr"])
    model = build_model(state["model_name"], rep, state["context_dim"])
    model.load_state_dict(state["ema" if use_ema else "model"])
    return model.to(device).eval(), rep, state["context_dim"]


def generate_audio(
    model: torch.nn.Module,
    rep: STFTRepr,
    seconds: float,
    *,
    context: Tensor | None = None,
    steps: int = 50,
    cfg_scale: float = 3.0,
    shift: float = 1.0,
    seed: int = 0,
    peak: float = 0.95,
    device: str | torch.device = "cpu",
) -> Tensor:
    """``(C, N)`` waveform of ``round(seconds * sr)`` samples; scaled down (never up) so ``|x| <= peak``.

    ``context`` ``(Dc,)`` or ``(L, Dc)``; a conditional model without one gets the zero (null) context."""
    n = int(round(seconds * rep.sample_rate))
    frames = rep.num_frames(n)
    ctx_dim = getattr(model, "context_dim", None)
    if ctx_dim and context is None:
        context = torch.zeros(1, ctx_dim)
    ctx = _context_2d(context.float())[None].to(device) if ctx_dim and context is not None else None
    shape = (1, rep.repr_channels, rep.freq_bins, frames)
    x0 = euler_sample(
        model, shape, context=ctx, steps=steps, cfg_scale=cfg_scale, shift=shift,
        generator=torch.Generator().manual_seed(seed), device=device,
    )  # fmt: skip
    wav = rep.decode(x0, n)[0]
    top = float(wav.abs().max())
    return wav * (peak / top) if top > peak else wav


def sample_main(argv: list[str] | None = None) -> int:
    """Generate a WAV from an AudioDiT checkpoint (Euler flow sampling + CFG, exact inverse STFT)."""
    p = argparse.ArgumentParser(prog=_SAMPLE_PROG, description=sample_main.__doc__)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out", type=str, default="out.wav")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--context", type=str, default="", help="Text context .pt, (Dc,) or (L, Dc); omit = null")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=3.0)
    p.add_argument("--shift", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--peak", type=float, default=0.95, help="Peak ceiling after decoding (only scales down)")
    p.add_argument("--no-ema", action="store_true", help="Use live weights instead of the EMA")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args(argv)

    device = _pick_device(args.device)
    model, rep, _ = load_audio_dit(args.ckpt, device, use_ema=not args.no_ema)
    context = torch.load(args.context, map_location="cpu", weights_only=True) if args.context else None
    wav = generate_audio(
        model, rep, args.seconds, context=context, steps=args.steps, cfg_scale=args.cfg, shift=args.shift,
        seed=args.seed, peak=args.peak, device=device,
    )  # fmt: skip
    out = write_wav(args.out, wav, rep.sample_rate)
    print(f"Wrote {out} ({wav.shape[-1] / rep.sample_rate:.2f} s, {rep.channels} ch, {rep.sample_rate} Hz)")
    return 0


if __name__ == "__main__":
    commands = {"train": train_main, "sample": sample_main}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print(__doc__)
        print("Commands: train, sample")
        raise SystemExit(2)
    raise SystemExit(commands[sys.argv[1]](sys.argv[2:]))
