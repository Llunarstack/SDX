"""AudioDiT: a text-conditioned flow-matching DiT over the complex STFT (``utils.modeling.audio_stft.STFTRepr``).

Each STFT frame is one token: its ``2*C*F`` real/imag values are projected to the model width, a 1-D transformer runs
over time, and a zero-initialized head projects back. Because the target is the exact, invertible STFT, the decoded
output is a waveform via ``torch.istft`` with no neural vocoder.

  * Time positions are RoPE (relative, so any clip length works, and longer clips than seen in training degrade
    gracefully); QK-RMSNorm keeps attention logits bounded in bf16.
  * Flow time enters through adaLN-Zero (the ``models.dit`` / ``models.video_dit`` pattern), one value per clip or
    one per STFT frame: frames at time 0 are given audio, which is how :func:`flow_sample` continues, infills and
    loops a clip (``known``); :func:`audio_flow_loss` teaches it with ``frame_noise``.
  * Optional text context: pooled ``(B, Dc)`` shifts the conditioning vector; a sequence ``(B, L, Dc)`` additionally
    feeds a zero-initialized cross-attention in every block (as in ``VideoDiT``). All-zero context is the
    classifier-free-guidance null, which the trainer's condition dropout teaches.

The network predicts the clean ``x0`` (x-prediction, JiT: Li & He 2025, "Back to Basics: Let Denoising Generative
Models Denoise"), not the velocity. A token carries ``2*C*F`` = 1026+ values but the model is only a few hundred wide,
so it cannot carry the full-rank noise in ``eps - x0`` through itself; clean spectra lie on a low-dimensional manifold
and pass through fine. Velocity follows in closed form, ``v = (x_t - x0_hat) / s`` (:func:`predict_velocity`): the
noise reaches it from ``x_t`` directly instead of going through the network.

Objective (spec 14.2, ``L_flow + lambda L_spectral``): :func:`audio_flow_loss` is the rectified-flow velocity MSE on the
representation plus an opt-in multi-resolution STFT loss (:func:`mr_stft_loss`) on the waveform decoded from the
predicted ``x0``, which guards transients and high-frequency detail that a plain MSE on compressed bins under-weights.
:func:`flow_sample` integrates the velocity (Euler or Heun) with interval-limited CFG.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .dit import timestep_embedding
from .triton_ops import GELU, LayerNorm, RMSNorm, SiLU


def _rope(x: Tensor, pos: Tensor) -> Tensor:
    """Rotary embedding over the last dim of ``x`` ``(B, H, T, Dh)`` for integer positions ``pos`` ``(T,)``."""
    half = x.shape[-1] // 2
    freqs = 10000.0 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = pos.float()[:, None] * freqs[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    from .triton_ops import triton_apply_rope

    cos_full = torch.cat([cos, cos], dim=-1)
    sin_full = torch.cat([sin, sin], dim=-1)
    fast = triton_apply_rope(x, cos_full, sin_full)
    if fast is not None:
        return fast
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class _Attention(nn.Module):
    """Multi-head attention with QK-RMSNorm; RoPE on self-attention, none on cross-attention."""

    def __init__(self, dim: int, num_heads: int, kv_dim: int | None = None) -> None:
        super().__init__()
        self.h = num_heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(kv_dim or dim, 2 * dim)
        self.q_norm = RMSNorm(dim // num_heads)
        self.k_norm = RMSNorm(dim // num_heads)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: Tensor, kv: Tensor | None = None, pos: Tensor | None = None) -> Tensor:
        b, t, d = x.shape
        src = x if kv is None else kv
        q = self.q(x).view(b, t, self.h, -1).transpose(1, 2)
        k, v = self.kv(src).view(b, src.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        # Norms in fp32 (fp32 weights; under bf16 autocast a mixed call falls off the fused kernel), back to v's dtype.
        q, k = self.q_norm(q.float()).to(v.dtype), self.k_norm(k.float()).to(v.dtype)
        if pos is not None:
            q, k = _rope(q, pos), _rope(k, pos)
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d))


class AudioDiTBlock(nn.Module):
    """adaLN-Zero self-attention + MLP over frame tokens ``(B, T, D)``, plus optional context cross-attention."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, context: bool = False) -> None:
        super().__init__()
        self.norm1 = LayerNorm(dim, elementwise_affine=False)
        self.attn = _Attention(dim, num_heads)
        self.norm2 = LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        self.cross = _Attention(dim, num_heads) if context else None
        self.norm_c = LayerNorm(dim) if context else nn.Identity()
        if self.cross is not None:  # starts as identity so the unconditional path trains first
            nn.init.zeros_(self.cross.out.weight)
            nn.init.zeros_(self.cross.out.bias)
        self.ada = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: Tensor, cond: Tensor, pos: Tensor, ctx: Tensor | None = None) -> Tensor:
        """``cond`` ``(B, 1, D)`` for the whole clip or ``(B, T, D)`` per frame."""
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + sc1) + sh1, pos=pos)
        if ctx is not None and self.cross is not None:
            x = x + self.cross(self.norm_c(x), kv=ctx)
        return x + g2 * self.mlp(self.norm2(x) * (1 + sc2) + sh2)


class ReferenceEncoder(nn.Module):
    """Retrieved reference clips ``(B, R, 2C, F, Tr)`` (same ``STFTRepr`` as the target, any length) -> ``(B,
    num_refs * num_tokens, D)`` cross-attention tokens.

    Per clip: frame tokens, two stride-2 1-D convs (local texture over ~4 frames each), then ``num_tokens`` learned
    queries attention-pool the clip. Slots beyond ``R`` and slots with ``keep = 0`` (reference dropout, the CFG
    null) are zero tokens, so the context length is fixed and "no reference" is one learned state.
    """

    def __init__(self, token_dim: int, dim: int, num_refs: int, num_tokens: int, num_heads: int) -> None:
        super().__init__()
        self.num_refs, self.num_tokens = num_refs, num_tokens
        self.proj = nn.Linear(token_dim, dim)
        self.convs = nn.Sequential(
            nn.Conv1d(dim, dim, 5, stride=2, padding=2),
            GELU(),
            nn.Conv1d(dim, dim, 5, stride=2, padding=2),
            GELU(),
        )
        self.queries = nn.Parameter(torch.randn(num_tokens, dim) * 0.02)
        self.pool = _Attention(dim, num_heads)
        self.norm = LayerNorm(dim)

    def forward(self, reference: Tensor | None, keep: Tensor | None, like: Tensor) -> Tensor:
        """``keep`` ``(B, R)`` 0/1 per slot; ``like`` supplies batch size, dtype and device."""
        b, d = like.shape[0], like.shape[-1]
        out = like.new_zeros(b, self.num_refs, self.num_tokens, d)
        if reference is not None:
            _, r, c, f, tr = reference.shape
            if r > self.num_refs:
                raise ValueError(f"got {r} references, model holds {self.num_refs}")
            h = self.proj(reference.reshape(b * r, c * f, tr).transpose(1, 2).to(like.dtype))
            h = self.convs(h.transpose(1, 2)).transpose(1, 2)
            tok = self.norm(self.pool(self.queries[None].expand(b * r, -1, -1).to(h.dtype), kv=h))
            tok = tok.view(b, r, self.num_tokens, d)
            if keep is not None:
                tok = tok * keep[:, :r, None, None].to(tok.dtype)
            out = torch.cat([tok.to(out.dtype), out[:, r:]], dim=1)
        return out.reshape(b, self.num_refs * self.num_tokens, d)


class AudioDiT(nn.Module):
    """x0 predictor over ``(B, 2C, F, T)`` complex-STFT representations; output has the input's shape.

    ``num_refs > 0`` adds a :class:`ReferenceEncoder`: up to ``num_refs`` retrieved clips become ``ref_tokens`` tokens
    each, appended to the cross-attention context (retrieval-augmented generation: timbre, texture and room sound
    borrowed from real recordings)."""

    def __init__(
        self,
        in_channels: int = 2,
        freq_bins: int = 513,
        dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        context_dim: int | None = None,
        mlp_ratio: float = 4.0,
        num_refs: int = 0,
        ref_tokens: int = 8,
    ) -> None:
        super().__init__()
        self.in_channels, self.freq_bins, self.context_dim = in_channels, freq_bins, context_dim
        self.num_refs = int(num_refs)
        token_dim = in_channels * freq_bins
        self.proj_in = nn.Linear(token_dim, dim)
        self.t_embed = nn.Sequential(nn.Linear(dim, dim), SiLU(), nn.Linear(dim, dim))
        self.context_proj = nn.Linear(context_dim, dim) if context_dim else None
        self.ref_encoder = ReferenceEncoder(token_dim, dim, num_refs, ref_tokens, num_heads) if num_refs else None
        cross = bool(context_dim) or bool(num_refs)
        self.blocks = nn.ModuleList([AudioDiTBlock(dim, num_heads, mlp_ratio, context=cross) for _ in range(depth)])
        self.norm_out = LayerNorm(dim, elementwise_affine=False)
        self.ada_out = nn.Linear(dim, 2 * dim)
        self.proj_out = nn.Linear(dim, token_dim)
        for layer in (self.ada_out, self.proj_out):  # DiT final-layer zero init: the model starts predicting 0
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        *,
        context: Tensor | None = None,
        reference: Tensor | None = None,
        reference_keep: Tensor | None = None,
    ) -> Tensor:
        """Predicted clean ``x0`` for noisy ``x`` ``(B, 2C, F, T)``; ``t`` flow-time indices on the 0..999 grid,
        ``(B,)`` or per frame ``(B, T)``; ``context`` pooled ``(B, Dc)`` or sequence ``(B, L, Dc)``; ``reference``
        ``(B, R, 2C, F, Tr)`` encoded reference clips with optional ``reference_keep`` ``(B, R)`` (0 = absent /
        dropped)."""
        b, c, f, frames = x.shape
        if t.shape not in ((b,), (b, frames)):
            raise ValueError(f"Expected t of shape ({b},) or ({b}, {frames}), got {tuple(t.shape)}")
        tokens = self.proj_in(x.reshape(b, c * f, frames).transpose(1, 2))
        cond = self.t_embed(timestep_embedding(t, tokens.shape[-1]).to(tokens.dtype)).view(b, -1, tokens.shape[-1])
        ctx = None
        if context is not None and self.context_proj is not None:
            cond = cond + self.context_proj(context.mean(dim=1) if context.ndim == 3 else context)[:, None]
            ctx = self.context_proj(context) if context.ndim == 3 else None
        if self.ref_encoder is not None:
            ref = self.ref_encoder(reference, reference_keep, tokens)
            ctx = ref if ctx is None else torch.cat([ctx, ref.to(ctx.dtype)], dim=1)
        pos = torch.arange(frames, device=x.device)
        for block in self.blocks:
            tokens = block(tokens, cond, pos, ctx)
        sh, sc = self.ada_out(cond).chunk(2, dim=-1)
        out = self.proj_out(self.norm_out(tokens) * (1 + sc) + sh)
        return out.transpose(1, 2).reshape(b, c, f, frames)


def AudioDiT_S(**kwargs) -> AudioDiT:
    """~41M params with a 768-d context (~33M unconditional) at the default 24 kHz / n_fft 1024 representation."""
    return AudioDiT(**{"dim": 384, "depth": 12, "num_heads": 6, **kwargs})


def AudioDiT_tiny(**kwargs) -> AudioDiT:
    """Test / smoke size."""
    return AudioDiT(**{"dim": 64, "depth": 2, "num_heads": 4, **kwargs})


AudioDiT_models = {"AudioDiT-S": AudioDiT_S, "AudioDiT-tiny": AudioDiT_tiny}


# --- losses --------------------------------------------------------------------------------------------------------


def mr_stft_loss(pred: Tensor, target: Tensor, fft_sizes: tuple[int, ...] = (512, 1024, 2048)) -> Tensor:
    """Multi-resolution STFT loss on waveforms ``(B, C, N)`` -> ``(B,)``: spectral convergence + mean absolute log
    magnitude difference, averaged over ``fft_sizes`` (hop n/4). Short windows see attacks, long ones pitch and tails.
    Exactly 0 for identical audio."""
    p, q = pred.float().flatten(0, 1), target.float().flatten(0, 1)
    b = pred.shape[0]
    total = pred.new_zeros(b, dtype=torch.float32)
    for n in fft_sizes:
        win = torch.hann_window(n, device=pred.device)
        sp = torch.stft(p, n, n // 4, window=win, return_complex=True).abs().clamp_min(1e-7)
        sq = torch.stft(q, n, n // 4, window=win, return_complex=True).abs().clamp_min(1e-7)
        sp, sq = sp.reshape(b, -1), sq.reshape(b, -1)
        sc = (sp - sq).norm(dim=1) / sq.norm(dim=1).clamp_min(1e-7)
        total = total + sc + (sp.log() - sq.log()).abs().mean(dim=1)
    return total / len(fft_sizes)


def predict_velocity(
    model: nn.Module, x_t: Tensor, t_idx: Tensor, num_timesteps: int = 1000, **cond
) -> tuple[Tensor, Tensor]:
    """``(v, x0_hat)`` in float32: ``v = (x_t - x0_hat) / s`` with ``s`` floored at 0.05 (JiT's clip), which keeps
    the near-clean end, where ``v`` is pure noise and unpredictable, from dominating the loss by ``1/s^2``. ``cond``
    goes to the model (``context``, ``reference``, ``reference_keep``)."""
    x0_hat = model(x_t, t_idx, **cond).float()
    return _velocity_from_x0(x_t, x0_hat, t_idx, num_timesteps), x0_hat


def _velocity_from_x0(x_t: Tensor, x0_hat: Tensor, t_idx: Tensor, num_timesteps: int) -> Tensor:
    """``(x_t - x0_hat) / s`` in float32, ``s`` floored at 0.05; ``t_idx`` per sample ``(B,)`` or per frame ``(B, T)``."""
    s = (t_idx.float() / float(num_timesteps - 1)).clamp_min(0.05)
    s = s.view(s.shape[0], *([1] * (x_t.dim() - 2)), -1)  # (B, 1, 1, 1), or (B, 1, 1, T) per frame
    return (x_t.float() - x0_hat) / s


def given_frame_mask(batch: int, frames: int, prob: float, device: torch.device | str | None = None) -> Tensor:
    """``(B, T)`` True where a frame is given clean (training for continuation, lead-ins and infill).

    Each row, with probability ``prob``, keeps everything outside one hole of 1..T-1 frames; the hole runs to the end
    (continuation), starts at frame 0 (lead-in) or sits anywhere (infill), a third each. Other rows are all False.
    """
    out = torch.zeros(batch, frames, dtype=torch.bool, device=device)
    if prob <= 0.0 or frames < 2:
        return out
    rows = torch.rand(batch, device=device) < float(prob)
    length = torch.randint(1, frames, (batch,), device=device)
    kind = torch.randint(0, 3, (batch,), device=device)
    anywhere = (torch.rand(batch, device=device) * (frames - length + 1)).long()
    start = torch.where(kind == 0, frames - length, torch.where(kind == 1, torch.zeros_like(length), anywhere))
    j = torch.arange(frames, device=device)
    hole = (j >= start[:, None]) & (j < (start + length)[:, None])
    return rows[:, None] & ~hole


def audio_flow_loss(
    model: nn.Module,
    x0: Tensor,
    *,
    context: Tensor | None = None,
    reference: Tensor | None = None,
    reference_keep: Tensor | None = None,
    repr=None,
    spectral_weight: float = 0.0,
    num_timesteps: int = 1000,
    shift: float = 1.0,
    frame_noise: float = 0.0,
) -> tuple[Tensor, dict[str, float]]:
    """``L_flow + spectral_weight * L_spectral`` on representations ``x0`` ``(B, 2C, F, T)``.

    ``L_flow`` is the rectified-flow velocity MSE (``x_t = (1-s) x0 + s eps``, target ``eps - x0``; logit-normal
    ``s`` snapped to the index grid, as ``diffusion.flow_matching``), with ``v`` from :func:`predict_velocity`. With
    ``spectral_weight > 0`` (needs ``repr``) the predicted ``x0_hat`` is decoded by ``repr`` and compared with the
    clean waveform by :func:`mr_stft_loss`, weighted per sample by ``1 - s``: near pure noise ``x0_hat`` is a blur
    either way.

    ``frame_noise``: per-row probability of a :func:`given_frame_mask` row. Its given frames enter clean at per-frame
    time 0 and carry no loss (the spectral term decodes them as the clean audio, as sampling will keep them).
    """
    from diffusion.flow_matching import flow_time_to_index, sample_flow_time

    s = sample_flow_time(x0.shape[0], logit_normal=True, shift=shift, device=x0.device)
    t_idx = flow_time_to_index(s, num_timesteps)
    st = (t_idx.float() / float(num_timesteps - 1)).view(-1, 1, 1, 1)
    eps = torch.randn_like(x0)
    x_t = (1.0 - st) * x0 + st * eps
    cond = {"context": context, "reference": reference, "reference_keep": reference_keep}
    given = given_frame_mask(x0.shape[0], x0.shape[-1], frame_noise, x0.device)
    t_model = t_idx
    if bool(given.any()):
        t_model = t_idx[:, None].expand_as(given).masked_fill(given, 0)
        x_t = torch.where(given[:, None, None], x0, x_t)
    v, x0_hat = predict_velocity(model, x_t, t_model, num_timesteps, **cond)
    err = (v - (eps - x0).float()).pow(2)
    if bool(given.any()):
        free = (~given)[:, None, None].to(err.dtype)
        flow = (err * free).sum() / free.expand_as(err).sum()
        x0_hat = torch.where(given[:, None, None], x0.float(), x0_hat)
    else:
        flow = err.flatten(1).mean(dim=1).mean()
    logs = {"flow": float(flow.detach())}
    loss = flow
    if spectral_weight > 0:
        if repr is None:
            raise ValueError("spectral_weight > 0 needs the STFTRepr to decode waveforms")
        n = repr.num_samples(x0.shape[-1])
        spec = ((1.0 - st.flatten()) * mr_stft_loss(repr.decode(x0_hat, n), repr.decode(x0.float(), n))).mean()
        logs["spectral"] = float(spec.detach())
        loss = loss + float(spectral_weight) * spec
    return loss, logs


@torch.no_grad()
def flow_sample(
    model: nn.Module,
    shape: tuple[int, ...],
    *,
    context: Tensor | None = None,
    reference: Tensor | None = None,
    steps: int = 50,
    solver: str = "euler",
    cfg_scale: float = 1.0,
    cfg_interval: tuple[float, float] = (0.0, 1.0),
    apg_eta: float = -1.0,
    cfg_rescale: float = 0.0,
    shift: float = 1.0,
    num_timesteps: int = 1000,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    known: Tensor | None = None,
    known_mask: Tensor | None = None,
) -> Tensor:
    """Integrate ``dx/ds = v`` from noise (``s = 1``) to data (``s = 0``) on the SD3-shifted grid; returns ``x0``.

    * ``solver``: ``"euler"`` (1 model call per step) or ``"heun"`` (2 per step, second-order: about the same
      quality in fewer steps; the last step stays Euler because ``s = 0`` is the data itself).
    * ``shift``: use the value the model was trained with so the step grid matches the times it saw most.
    * ``cfg_scale > 1`` mixes ``v_uncond + w (v_cond - v_uncond)``; the unconditional branch drops both the text
      context (zeros) and the references (``reference_keep = 0``), the nulls the trainer's dropout teaches.
    * ``cfg_interval = (lo, hi)``: guide only while ``lo <= s <= hi`` (Kynkaanniemi et al. 2024, "Applying
      guidance in a limited interval"): guidance at high noise mostly collapses variety and at low noise adds
      artifacts; outside the interval the conditional prediction is used alone, at half the cost.
    * ``apg_eta >= 0`` (APG, Sadat et al. 2024) and ``cfg_rescale`` in ``(0, 1]`` (Lin et al. 2024) reshape the guided
      estimate in x0 space with :func:`utils.generation.guidance.combine_guided_prediction`, the image sampler's
      combiner. High ``cfg_scale`` distorts mostly through the part of ``x0_cond - x0_uncond`` parallel to ``x0_cond``
      (it inflates level and saturates); APG keeps the orthogonal part plus ``eta`` times the parallel one. Rescale
      pulls the guided estimate's spread back to the conditional one's. Both off (the defaults) is plain CFG, bit for bit.
    * ``known`` (``shape``) with ``known_mask`` ``(T,)`` or ``(B, T)``: continuation / infill. Frames where the mask
      is True are given: the model sees them clean at per-frame time 0 and they never change, so the output keeps
      them exactly. Needs a model trained with ``frame_noise``.
    """
    from diffusion.schedules import time_shift

    if solver not in ("euler", "heun"):
        raise ValueError(f"solver must be 'euler' or 'heun', got {solver!r}")
    if not 0.0 <= float(cfg_rescale) <= 1.0:
        raise ValueError(f"cfg_rescale must be in [0, 1], got {cfg_rescale}")
    if float(apg_eta) > 1.0:
        raise ValueError(f"apg_eta must be <= 1 (negative turns APG off), got {apg_eta}")
    x = torch.randn(shape, generator=generator, device="cpu").to(device)
    mask = None
    if (known is None) != (known_mask is None):
        raise ValueError("known and known_mask go together")
    if known is not None:
        mask = known_mask.to(device=device, dtype=torch.bool)
        mask = mask.expand(shape[0], -1) if mask.ndim == 1 else mask
        if tuple(known.shape) != tuple(shape) or tuple(mask.shape) != (shape[0], shape[-1]) or bool(mask.all()):
            raise ValueError(f"known must have shape {tuple(shape)} and known_mask ({shape[-1]},) with a frame free")
        x = torch.where(mask[:, None, None], known.to(x), x)
    grid = torch.linspace(1.0, 0.0, int(steps) + 1)
    if float(shift) != 1.0:
        grid = time_shift(grid, float(shift))
    b = shape[0]
    cond = {"context": context, "reference": reference}
    guidable = (context is not None or reference is not None) and float(cfg_scale) != 1.0
    if guidable:  # batch [conditional, unconditional]
        keep = torch.ones(b, reference.shape[1], device=device) if reference is not None else None
        both = {
            "context": torch.cat([context, torch.zeros_like(context)]) if context is not None else None,
            "reference": torch.cat([reference, reference]) if reference is not None else None,
            "reference_keep": torch.cat([keep, torch.zeros_like(keep)]) if keep is not None else None,
        }
    shaped = guidable and (float(apg_eta) >= 0.0 or float(cfg_rescale) > 0.0)
    if shaped:
        from utils.generation.guidance import GuidanceConfig, GuidanceState, combine_guided_prediction

        g_config = GuidanceConfig(apg_eta=float(apg_eta), rescale=float(cfg_rescale))
        g_state = GuidanceState()

    def velocity(x: Tensor, s: float) -> Tensor:
        t_idx = torch.full((b,), round(s * (num_timesteps - 1)), device=device, dtype=torch.long)
        if mask is not None:
            t_idx = t_idx[:, None].expand_as(mask).masked_fill(mask, 0)
        if guidable and cfg_interval[0] <= s <= cfg_interval[1]:
            xx, tt = torch.cat([x, x]), torch.cat([t_idx, t_idx])
            v_both, x0_both = predict_velocity(model, xx, tt, num_timesteps, **both)
            if shaped:  # guide the denoised estimates, then turn the result back into a velocity
                x0_c, x0_u = x0_both.chunk(2)
                x0 = combine_guided_prediction(
                    x0_c, x0_u, x.float(), cfg_scale=float(cfg_scale), config=g_config, x0_affine=(0.0, 1.0),
                    state=g_state,
                )  # fmt: skip
                v = _velocity_from_x0(x, x0, t_idx, num_timesteps)
            else:
                v_c, v_u = v_both.chunk(2)
                v = v_u + float(cfg_scale) * (v_c - v_u)
        else:
            v = predict_velocity(model, x, t_idx, num_timesteps, **cond)[0]
        return v if mask is None else v.masked_fill(mask[:, None, None], 0.0)

    for i in range(int(steps)):
        s, s_next = float(grid[i]), float(grid[i + 1])
        v = velocity(x, s)
        x_next = x + (s_next - s) * v
        if solver == "heun" and s_next > 0:
            x_next = x + (s_next - s) * 0.5 * (v + velocity(x_next, s_next))
        x = x_next
    return x
