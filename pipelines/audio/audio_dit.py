"""Train and sample AudioDiT (``models.audio_dit``) on WAV clips, optionally retrieval-augmented.

    python -m scripts.tools trainers audio --data-dir data/audio --out results/audio_dit/last.pt --steps 20000
    python -m scripts.tools trainers audio --data-dir data/audio --num-refs 2 --library data/sfx   # with references
    python -m scripts.tools audio_generate --ckpt results/audio_dit/last.pt --out out.wav --seconds 5 --cfg 3
    python -m scripts.tools audio_generate --ckpt last.pt --library data/sfx --lookup "rain on a tin roof" --out r.wav

Data: a directory (searched recursively) of WAV clips, each optionally with a sibling ``<stem>.ctx.pt`` text context,
``(Dc,)`` pooled or ``(L, Dc)`` sequence (e.g. cached T5 states). Missing context = zeros, which is also the
classifier-free-guidance null that ``--cond-drop`` trains. Clips are resampled to the representation's rate, randomly
cropped (zero-padded if short). With no WAVs the trainer runs on a synthetic tone/chirp/impulse smoke batch.

References (``--num-refs R``): each training clip gets its top-R neighbours from a ``utils.audio.sound_library``
index (``--library``, default the data dir), never itself nor a clip with the same stem or source, cropped to
``--ref-seconds`` and dropped together with probability ``--ref-drop`` so the model also works without them. At
sampling, ``--lookup`` text and/or ``--like`` audio retrieve the references, and their license/attribution is printed.

Checkpoints hold the live and EMA weights, the optimizer, the step, the ``STFTRepr`` and reference settings, so
``--resume`` continues a run and sampling decodes with exactly the transform the model was trained on.
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from pathlib import Path

import torch
from models.audio_dit import AudioDiT_models, audio_flow_loss, flow_sample
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from utils.audio.sound_library import Hit, SoundLibrary
from utils.modeling.audio_stft import STFTRepr, read_wav, write_wav
from utils.modeling.checkpoints import atomic_torch_save

_TRAIN_PROG = "python -m scripts.tools trainers audio"
_SAMPLE_PROG = "python -m scripts.tools audio_generate"


def _context_2d(ctx: Tensor) -> Tensor:
    return ctx[None] if ctx.ndim == 1 else ctx


def _fit(wav: Tensor, n: int, *, random_crop: bool) -> Tensor:
    """Crop ``(C, N)`` to ``n`` samples (random offset or from the start), zero-padding when short."""
    if wav.shape[-1] > n:
        start = random.randint(0, wav.shape[-1] - n) if random_crop else 0
        return wav[:, start : start + n]
    return torch.nn.functional.pad(wav, (0, n - wav.shape[-1]))


def collate_audio(batch: list[tuple]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(wavs, contexts, refs (B, R, C, Nr), ref_keep (B, R))``; sequence contexts are zero-padded to the longest.

    ponytail: no attention mask, so padding dilutes cross-attention / mean pooling for short prompts; add a key mask
    when prompts vary a lot in length.
    """
    wavs, ctxs, refs, keeps = zip(*batch, strict=True)
    length = max(c.shape[0] for c in ctxs)
    ctx = torch.stack([torch.cat([c, c.new_zeros(length - c.shape[0], c.shape[1])]) for c in ctxs])
    return torch.stack(wavs), ctx, torch.stack(refs), torch.stack(keeps)


class WavClipDataset(Dataset):
    """Random ``clip_samples`` crops of every ``*.wav`` under ``root``, their ``<stem>.ctx.pt`` contexts and, with a
    ``library`` and ``num_refs``, ``ref_samples`` crops of each clip's retrieved references."""

    def __init__(
        self,
        root: str | Path,
        rep: STFTRepr,
        clip_samples: int,
        context_dim: int | None,
        *,
        library: SoundLibrary | None = None,
        num_refs: int = 0,
        ref_samples: int = 0,
    ) -> None:
        self.paths = sorted(Path(root).rglob("*.wav")) if root and Path(root).is_dir() else []
        self.rep, self.clip, self.context_dim = rep, int(clip_samples), context_dim
        self.num_refs, self.ref_samples = int(num_refs), int(ref_samples)
        # Retrieved once up front; ponytail: O(N^2) BM25/cosine over the library, fine to ~1e4 clips.
        self.refs: list[list[Path]] = [
            [library.abspath(h.record) for h in library.references_for(p, self.num_refs)]
            if library is not None and self.num_refs
            else []
            for p in self.paths
        ]

    def __len__(self) -> int:
        return len(self.paths)

    def _load(self, path: Path, n: int) -> Tensor:
        return _fit(torch.from_numpy(read_wav(path, self.rep.sample_rate, self.rep.channels)), n, random_crop=True)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        path = self.paths[idx]
        wav = self._load(path, self.clip)
        ctx_path = path.with_suffix(".ctx.pt")
        if self.context_dim and ctx_path.is_file():
            ctx = _context_2d(torch.load(ctx_path, map_location="cpu", weights_only=True).float())
        else:
            ctx = torch.zeros(1, self.context_dim or 1)
        refs = torch.zeros(self.num_refs, self.rep.channels, max(self.ref_samples, 1))
        keep = torch.zeros(self.num_refs)
        for j, ref_path in enumerate(self.refs[idx]):
            refs[j], keep[j] = self._load(ref_path, self.ref_samples), 1.0
        return wav, ctx, refs, keep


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


def build_model(
    model_name: str, rep: STFTRepr, context_dim: int | None, num_refs: int = 0, ref_tokens: int = 8
) -> torch.nn.Module:
    if model_name not in AudioDiT_models:
        raise ValueError(f"unknown --model {model_name!r}; choose from {', '.join(AudioDiT_models)}")
    return AudioDiT_models[model_name](
        in_channels=rep.repr_channels,
        freq_bins=rep.freq_bins,
        context_dim=context_dim or None,
        num_refs=int(num_refs),
        ref_tokens=int(ref_tokens),
    )


def encode_references(rep: STFTRepr, refs: Tensor) -> Tensor:
    """Waveforms ``(B, R, C, Nr)`` -> representations ``(B, R, 2C, F, Tr)``."""
    b, r, c, n = refs.shape
    y = rep.encode(refs.reshape(b * r, c, n))
    return y.reshape(b, r, *y.shape[1:])


def _print_refs(hits: list[Hit], lib: SoundLibrary | None) -> None:
    for i, h in enumerate(hits, 1):
        r = h.record
        where = lib.abspath(r) if lib is not None else r.path
        print(f"  ref {i}: {where} (score {h.score:.3f}) license: {r.license} | attribution: {r.attribution}")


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
    p.add_argument("--num-refs", type=int, default=0, help="Retrieved reference clips per sample (0 = no RAG)")
    p.add_argument("--ref-tokens", type=int, default=8, help="Cross-attention tokens per reference clip")
    p.add_argument("--ref-seconds", type=float, default=2.0)
    p.add_argument("--ref-drop", type=float, default=0.3, help="Probability of dropping all references of a sample")
    p.add_argument("--library", type=str, default="", help="Sound library for references (default: --data-dir)")
    p.add_argument("--spectral-weight", type=float, default=0.0, help="Multi-resolution STFT loss weight (0 = off)")
    p.add_argument("--shift", type=float, default=1.0, help="SD3 time shift for training-time sampling of s")
    p.add_argument(
        "--frame-noise",
        type=float,
        default=0.0,
        help="Per-clip probability of a continuation / infill row (frames outside a random hole are given clean); "
        "needed for sample --keep-wav. 0.5 is a reasonable mix",
    )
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
    if not 0.0 <= args.frame_noise <= 1.0:
        p.error("--frame-noise must be in [0, 1]")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _pick_device(args.device)
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if resume is not None:  # the transform and architecture come from the checkpoint, not the flags
        rep = STFTRepr(**resume["repr"])
        args.model, args.context_dim = resume["model_name"], int(resume["context_dim"] or 0)
        args.num_refs, args.ref_tokens = int(resume.get("num_refs", 0)), int(resume.get("ref_tokens", 8))
        args.ref_seconds = float(resume.get("ref_seconds", args.ref_seconds))
    else:
        rep = STFTRepr(args.sample_rate, args.n_fft, args.hop, args.channels, scale=args.stft_scale)
    clip = rep.num_samples(rep.num_frames(int(args.clip_seconds * rep.sample_rate)))
    ref_samples = rep.num_samples(rep.num_frames(int(args.ref_seconds * rep.sample_rate)))
    ctx_dim = int(args.context_dim) or None
    num_refs = int(args.num_refs)

    model = build_model(args.model, rep, ctx_dim, num_refs, args.ref_tokens).to(device)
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

    library = None
    if num_refs and (args.library or args.data_dir):
        library = SoundLibrary.build(args.library or args.data_dir)
        print(f"References: {num_refs} per clip from {library.index_path} ({len(library)} clips)")
    data = WavClipDataset(
        args.data_dir, rep, clip, ctx_dim, library=library, num_refs=num_refs, ref_samples=ref_samples
    )
    if len(data):
        loader = DataLoader(
            data, batch_size=args.batch, shuffle=True, drop_last=len(data) >= args.batch,
            num_workers=args.num_workers, collate_fn=collate_audio,
        )  # fmt: skip
        print(f"{len(data)} clips under {args.data_dir}")
        if num_refs:
            print(f"  e.g. {data.paths[0].name} -> {[r.name for r in data.refs[0]]}")
    else:
        smoke = synthetic_batch(args.batch, rep, clip, seed=args.seed)
        refs = torch.zeros(args.batch, 0, rep.channels, 1)
        if num_refs:  # smoke references: the other smoke clips (row i gets rows i+1..i+R), cropped
            refs = torch.stack([smoke.roll(-(j + 1), dims=0)[..., :ref_samples] for j in range(num_refs)], dim=1)
        loader = [(smoke, torch.zeros(args.batch, 1, ctx_dim or 1), refs, torch.ones(args.batch, num_refs))]
        print("No WAV clips found; training on the synthetic smoke batch.")

    def save(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step}
        meta = {"model_name": args.model, "context_dim": ctx_dim, "repr": rep.to_dict(), "args": vars(args)}
        meta.update(num_refs=num_refs, ref_tokens=int(args.ref_tokens), ref_seconds=float(args.ref_seconds))
        atomic_torch_save({**state, **meta}, path)

    out = Path(args.out)
    use_bf16 = device.type == "cuda"
    model.train()
    while step < args.steps:
        for wav, ctx, refs, ref_keep in loader:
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
            reference = reference_keep = None
            if num_refs:
                reference = encode_references(rep, refs.to(device))
                dropped = torch.rand(ref_keep.shape[0], 1) < args.ref_drop
                reference_keep = (ref_keep * ~dropped).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, logs = audio_flow_loss(
                    model, x0, context=context, reference=reference, reference_keep=reference_keep, repr=rep,
                    spectral_weight=args.spectral_weight, shift=args.shift, frame_noise=args.frame_noise,
                )  # fmt: skip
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
    """``(model, STFTRepr, meta)`` from a :func:`train_main` checkpoint, in eval mode; ``meta`` has
    ``context_dim``, ``num_refs``, ``ref_tokens``, ``ref_seconds``, and the training ``args`` dict."""
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    rep = STFTRepr(**state["repr"])
    saved_args = state.get("args")
    meta = {
        "context_dim": state["context_dim"],
        "num_refs": int(state.get("num_refs", 0)),
        "ref_tokens": int(state.get("ref_tokens", 8)),
        "ref_seconds": float(state.get("ref_seconds", 2.0)),
        "args": saved_args if isinstance(saved_args, dict) else {},
    }
    model = build_model(state["model_name"], rep, meta["context_dim"], meta["num_refs"], meta["ref_tokens"])
    model.load_state_dict(state["ema" if use_ema else "model"])
    return model.to(device).eval(), rep, meta


def keep_frames(
    rep: STFTRepr, keep: Tensor, num_samples: int, regen: tuple[float, float] | None = None
) -> tuple[Tensor, Tensor]:
    """``(known, known_mask)`` for :func:`flow_sample` from audio ``keep`` ``(C, Nk)`` placed at the start of a
    ``num_samples`` output, minus the ``regen`` range in seconds. A frame is given only if its whole STFT window
    holds kept samples, so nothing of the audio being replaced leaks into the frames around the hole."""
    n = int(num_samples)
    kept = torch.zeros(n, dtype=torch.bool)
    m = min(n, keep.shape[-1])
    kept[:m] = True
    if regen is not None:
        a, b = (max(0, min(n, round(float(v) * rep.sample_rate))) for v in regen)
        kept[a:b] = False
    wav = torch.zeros(rep.channels, n)
    wav[:, :m] = keep[:, :m].float()
    centers = torch.arange(rep.num_frames(n)) * rep.hop
    lo, hi = (centers - rep.n_fft // 2).clamp(0, n), (centers + rep.n_fft // 2).clamp(0, n)
    free = torch.cat([torch.zeros(1), torch.cumsum((~kept).float(), 0)])  # free samples in [lo, hi) by prefix sums
    return rep.encode(wav[None]), free[hi] == free[lo]


def generate_audio(
    model: torch.nn.Module,
    rep: STFTRepr,
    seconds: float,
    *,
    context: Tensor | None = None,
    reference: Tensor | None = None,
    keep: Tensor | None = None,
    regen: tuple[float, float] | None = None,
    steps: int = 50,
    cfg_scale: float = 3.0,
    shift: float = 1.0,
    seed: int = 0,
    peak: float = 0.95,
    device: str | torch.device = "cpu",
) -> Tensor:
    """``(C, N)`` waveform of ``round(seconds * sr)`` samples; scaled down (never up) so ``|x| <= peak``.

    ``context`` ``(Dc,)`` or ``(L, Dc)``; a conditional model without one gets the zero (null) context.
    ``reference`` ``(R, C, Nr)`` waveforms for a model trained with references. ``keep`` ``(C, Nk)``: audio the
    output starts with, continued to ``seconds`` or, with ``regen=(start, end)`` seconds, infilled
    (:func:`keep_frames`; needs a model trained with ``--frame-noise``)."""
    n = int(round(seconds * rep.sample_rate))
    frames = rep.num_frames(n)
    ctx_dim = getattr(model, "context_dim", None)
    if ctx_dim and context is None:
        context = torch.zeros(1, ctx_dim)
    ctx = _context_2d(context.float())[None].to(device) if ctx_dim and context is not None else None
    ref = None
    if reference is not None and len(reference):
        if not getattr(model, "num_refs", 0):
            raise ValueError("this checkpoint was trained without references (train with --num-refs)")
        ref = encode_references(rep, reference.float()[None].to(device))
    shape = (1, rep.repr_channels, rep.freq_bins, frames)
    known = known_mask = None
    if keep is not None:
        known, known_mask = keep_frames(rep, keep, n, regen)
        if bool(known_mask.all()):
            raise ValueError("the kept audio covers the whole output: lengthen seconds or pass regen")
        known = known.to(device)
    x0 = flow_sample(
        model, shape, context=ctx, reference=ref, steps=steps, cfg_scale=cfg_scale, shift=shift,
        generator=torch.Generator().manual_seed(seed), device=device, known=known, known_mask=known_mask,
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
    p.add_argument("--library", type=str, default="", help="Sound library to retrieve references from")
    p.add_argument("--lookup", type=str, default="", help="Text query for references (needs --library)")
    p.add_argument("--like", type=str, default="", help="Example WAV: retrieve similar references (or use it)")
    p.add_argument("--refs", type=int, default=0, help="References to use (default: as many as the model holds)")
    p.add_argument("--text-weight", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=3.0)
    p.add_argument("--shift", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--peak", type=float, default=0.95, help="Peak ceiling after decoding (only scales down)")
    p.add_argument(
        "--keep-wav",
        type=str,
        default="",
        help="Audio the output starts with: continued to --seconds, or with --regen partly regenerated "
        "(needs a checkpoint trained with --frame-noise)",
    )
    p.add_argument("--regen", type=str, default="", help="START:END seconds of --keep-wav to regenerate (infill)")
    p.add_argument("--no-ema", action="store_true", help="Use live weights instead of the EMA")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args(argv)
    if args.lookup and not args.library:
        p.error("--lookup needs --library")
    regen = None
    if args.regen:
        try:
            regen = tuple(float(v) for v in args.regen.split(":"))
        except ValueError:
            regen = ()
        if not args.keep_wav or len(regen) != 2 or not 0.0 <= regen[0] < regen[1]:
            p.error("--regen takes START:END seconds (0 <= START < END) and needs --keep-wav")

    device = _pick_device(args.device)
    model, rep, meta = load_audio_dit(args.ckpt, device, use_ema=not args.no_ema)
    context = torch.load(args.context, map_location="cpu", weights_only=True) if args.context else None

    reference = None
    if args.lookup or args.like:
        if not meta["num_refs"]:
            p.error("this checkpoint was trained without references (train with --num-refs)")
        k = min(args.refs or meta["num_refs"], meta["num_refs"])
        ref_n = rep.num_samples(rep.num_frames(int(meta["ref_seconds"] * rep.sample_rate)))
        if args.library:
            lib = SoundLibrary.build(args.library)
            hits = lib.search(args.lookup or None, args.like or None, k, text_weight=args.text_weight)
            paths = [lib.abspath(h.record) for h in hits]
            print(f"References ({len(hits)} of {len(lib)} clips in {args.library}):")
            _print_refs(hits, lib)
        else:
            paths = [Path(args.like)]
            print(f"References: {args.like} (user-supplied; provenance is yours to track)")
        if paths:
            clips = [_fit(torch.from_numpy(read_wav(q, rep.sample_rate, rep.channels)), ref_n, random_crop=False)
                     for q in paths]  # fmt: skip
            reference = torch.stack(clips)
        else:
            print("No references found; generating without them.")
    keep = None
    if args.keep_wav:
        keep = torch.from_numpy(read_wav(args.keep_wav, rep.sample_rate, rep.channels))
        if not float((meta.get("args") or {}).get("frame_noise", 0.0) or 0.0):
            print("Warning: this checkpoint was trained without --frame-noise; it was never taught to use kept audio.")
    wav = generate_audio(
        model, rep, args.seconds, context=context, reference=reference, steps=args.steps, cfg_scale=args.cfg,
        shift=args.shift, seed=args.seed, peak=args.peak, device=device, keep=keep, regen=regen,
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
