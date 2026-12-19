"""Video denoiser for ``pipelines/video``: a factorized spatiotemporal DiT (STDiT, as in CogVideoX / Open-Sora).

Instead of full 3D attention over every (frame, position) pair, O((T*N)^2), each block attends

  * **spatially** within each frame (composition, layout), then
  * **temporally** across frames at the same spatial location (motion, consistency),

which is O(T*N^2 + N*T^2). Timestep and optional text/context enter through adaLN-Zero; a sequence context is
also cross-attended after every block. ``causal_temporal`` restricts each frame to past frames for autoregressive /
streaming generation. The timestep may differ per frame (``t`` of shape ``(B, T)``, as in diffusion forcing, Chen
et al. 2024): frames given at timestep 0 are context, which is how ``extend_video_latents`` continues a clip.

Every attention is :class:`Attention`: ``F.scaled_dot_product_attention`` (flash / memory-efficient kernels) with
QK-norm. Frame order comes from a fixed additive sin/cos table, or with ``temporal_rope=True`` from rotary
embeddings in the temporal attention only (relative positions, so clip length can grow past what training saw).
``grad_checkpointing = True`` recomputes blocks in backward to trade compute for activation memory.

``PermanentVideoDiT`` adds slot memory for object permanence: K learnable slots read each frame's patch tokens,
write back into that frame and attend across time among themselves; ``permanence_consistency_loss``
penalizes slot features that jump between adjacent frames.

Checkpoints written by ``trainers video`` record :data:`ARCH_VERSION`; :func:`check_arch` refuses a mismatch.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from .dit import sincos_pos_table, timestep_embedding
from .triton_ops import GELU, LayerNorm, RMSNorm, SiLU

ARCH_VERSION = 2
"""Bumped whenever parameter names or their meaning change, so a stale checkpoint fails loudly instead of loading
into the wrong layers. v1: ``nn.MultiheadAttention``. v2: :class:`Attention` (SDPA + QK-norm), optional temporal
RoPE, value projections of normalized slot / frame tokens."""


def check_arch(state: dict, source: str = "checkpoint") -> dict:
    """The architecture kwargs (``arch``) a trainer checkpoint was built with; raises if it predates this code."""
    version = int(state.get("arch_version", 1))
    if version != ARCH_VERSION:
        raise ValueError(
            f"{source} holds VideoDiT architecture v{version}, but this code builds v{ARCH_VERSION}; "
            "retrain it, or load it from the commit that wrote it."
        )
    return dict(state.get("arch") or {})


def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    # x: (B, T, N, D); shift/scale: (B, 1 or T, 1, D)
    return x * (1.0 + scale) + shift


def temporal_rope_tables(frames: int, head_dim: int, device: torch.device, base: float = 10000.0):
    """RoPE ``(cos, sin)`` tables shaped ``(frames, 1, head_dim // 2)``: channel pair ``i`` turns by
    ``frame * base^(-2i / head_dim)``, so a query-key dot product depends only on their frame offset."""
    inv_freq = base ** (-torch.arange(0, head_dim // 2, device=device, dtype=torch.float32) * 2.0 / head_dim)
    angles = torch.arange(frames, device=device, dtype=torch.float32)[:, None] * inv_freq
    return angles.cos()[:, None], angles.sin()[:, None]


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate interleaved channel pairs of ``x`` ``(B, T, H, Dh)`` by the per-frame angles."""
    x1, x2 = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    """Multi-head attention on ``F.scaled_dot_product_attention`` with QK-norm.

    Self-attention (fused ``qkv`` projection) by default; ``cross=True`` takes keys and values from a second
    sequence of the same width. QK-norm (per-head RMSNorm on queries and keys, as in SD3 and ViT-22B) bounds the
    attention logits, which keeps bf16 training stable as width and depth grow.
    """

    def __init__(self, dim: int, num_heads: int, *, cross: bool = False) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} is not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = None if cross else nn.Linear(dim, 3 * dim)
        self.q = nn.Linear(dim, dim) if cross else None
        self.kv = nn.Linear(dim, 2 * dim) if cross else None
        self.q_norm = RMSNorm(head_dim, eps=1e-6)
        self.k_norm = RMSNorm(head_dim, eps=1e-6)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self, x: Tensor, kv: Tensor | None = None, *, rope: tuple[Tensor, Tensor] | None = None, causal: bool = False
    ) -> Tensor:
        """``x`` ``(B, N, D)``; ``kv`` ``(B, M, D)`` for cross-attention; ``rope`` from :func:`temporal_rope_tables`
        (self-attention over frames); ``causal``: position ``i`` attends to positions ``<= i``."""
        b, n, d = x.shape
        h = self.num_heads
        if self.qkv is not None:
            q, k, v = self.qkv(x).view(b, n, 3, h, d // h).unbind(2)
        else:
            if kv is None:
                raise ValueError("cross-attention needs kv")
            q = self.q(x).view(b, n, h, d // h)
            k, v = self.kv(kv).view(b, kv.shape[1], 2, h, d // h).unbind(2)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = _apply_rope(q, *rope), _apply_rope(k, *rope)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class FactorizedSpatioTemporalBlock(nn.Module):
    """One STDiT block: spatial attention, temporal attention, then MLP.

    Operates on tokens shaped ``(B, T, N, D)`` (T frames, N spatial tokens each).
    """

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm_s = LayerNorm(dim, elementwise_affine=False)
        self.norm_t = LayerNorm(dim, elementwise_affine=False)
        self.norm_m = LayerNorm(dim, elementwise_affine=False)
        self.spatial_attn = Attention(dim, num_heads)
        self.temporal_attn = Attention(dim, num_heads)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), GELU(), nn.Linear(hidden, dim))
        # adaLN-Zero: 3 sublayers x (shift, scale, gate) = 9 modulation vectors; zero init = identity block.
        self.ada = nn.Linear(dim, 9 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        *,
        causal_temporal: bool = False,
        rope: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        b, t, n, d = x.shape
        # cond (B, D) or per-frame (B, 1 or T, D) -> nine (B, 1 or T, 1, D) modulations.
        mods = self.ada(cond).view(b, -1, 9, 1, d)
        sh_s, sc_s, g_s, sh_t, sc_t, g_t, sh_m, sc_m, g_m = mods.unbind(dim=2)

        # Spatial: attend within each frame (over N tokens).
        h = self.spatial_attn(_modulate(self.norm_s(x), sh_s, sc_s).reshape(b * t, n, d))
        x = x + g_s * h.reshape(b, t, n, d)

        # Temporal: each spatial location attends across frames (over T).
        h = _modulate(self.norm_t(x), sh_t, sc_t).permute(0, 2, 1, 3).reshape(b * n, t, d)
        h = self.temporal_attn(h, rope=rope, causal=causal_temporal)
        x = x + g_t * h.reshape(b, n, t, d).permute(0, 2, 1, 3)
        return x + g_m * self.mlp(_modulate(self.norm_m(x), sh_m, sc_m))


class VideoDiT(nn.Module):
    """Compact factorized-spatiotemporal DiT over video latents.

    Input/output are video latents ``(B, C, T, H, W)``; internally they are
    patch-embedded per frame, processed by STDiT blocks, and unpatchified.
    """

    def __init__(
        self,
        in_channels: int = 4,
        dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        patch_size: int = 2,
        context_dim: int | None = None,
        temporal_rope: bool = False,
    ) -> None:
        super().__init__()
        if temporal_rope and (dim // num_heads) % 2:
            raise ValueError("temporal_rope needs an even head dim")
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.dim = dim
        self.num_heads = num_heads
        self.temporal_rope = bool(temporal_rope)
        self.grad_checkpointing = False  # runtime switch, not part of the weights
        self.patch_embed = nn.Conv2d(in_channels, dim, patch_size, stride=patch_size)
        self.t_embed = nn.Sequential(nn.Linear(dim, dim), SiLU(), nn.Linear(dim, dim))
        self.context_proj = nn.Linear(context_dim, dim) if context_dim else None
        # Cross-attention to (B, L, context_dim) sequences; a pooled (B, context_dim) context only shifts ``cond``.
        self.context_cross = Attention(dim, num_heads, cross=True) if context_dim else None
        self.context_norm = LayerNorm(dim) if context_dim else None
        self.blocks = nn.ModuleList([FactorizedSpatioTemporalBlock(dim, num_heads) for _ in range(depth)])
        self.norm_out = LayerNorm(dim, elementwise_affine=False)
        self.ada_out = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.ada_out.weight)
        nn.init.zeros_(self.ada_out.bias)
        self.proj_out = nn.Linear(dim, patch_size * patch_size * in_channels)

    @property
    def arch(self) -> dict:
        """Constructor options that change behaviour without changing parameter shapes; trainer checkpoints
        record them so a loader rebuilds the same model."""
        return {"temporal_rope": self.temporal_rope}

    def _embed(self, x: Tensor, t: Tensor, context: Tensor | None, first_frame_latent: Tensor | None):
        """Patch tokens ``(B, T, N, D)`` with positions, conditioning ``(B, 1 or T, D)``, context tokens (or None),
        grid, and the temporal RoPE tables (or None)."""
        b, c, frames, h, w = x.shape
        if frames < 1 or min(h, w) < 1 or h % self.patch_size or w % self.patch_size:
            raise ValueError(f"Expected nonempty frames with height and width divisible by {self.patch_size}")
        if t.shape not in ((b,), (b, frames)):
            raise ValueError(f"Expected t of shape ({b},) or ({b}, {frames}), got {tuple(t.shape)}")
        if first_frame_latent is not None:
            x = x.clone()
            x[:, :, 0] = first_frame_latent
        # (B, C, T, H, W) -> (B*T, C, H, W): move frames next to batch first, or reshape mixes channels across frames.
        tokens = self.patch_embed(x.transpose(1, 2).reshape(b * frames, c, h, w))
        _, d, hp, wp = tokens.shape
        tokens = tokens.flatten(2).transpose(1, 2).reshape(b, frames, hp * wp, d)
        # Fixed sin/cos positions: valid for any clip length and resolution, with nothing to train or lose on load.
        tokens = tokens + sincos_pos_table(d, hp, wp, 0, tokens.device, tokens.dtype)[:, None]
        rope = None
        if self.temporal_rope:
            rope = temporal_rope_tables(frames, d // self.num_heads, x.device)
        else:
            tokens = (
                tokens + timestep_embedding(torch.arange(frames, device=x.device), d).to(tokens.dtype)[None, :, None]
            )
        # (B,) shares one noise level across the clip; (B, T) gives every frame its own.
        cond = self.t_embed(timestep_embedding(t, d)).view(b, -1, d)
        ctx_tokens = None
        if context is not None and self.context_proj is not None:
            pooled = context
            if context.ndim == 3:
                pooled = context.mean(dim=1)
                ctx_tokens = self.context_proj(context)
            cond = cond + self.context_proj(pooled)[:, None]
        return tokens, cond, ctx_tokens, (hp, wp), rope

    def _attend_context(self, tokens: Tensor, ctx_tokens: Tensor | None) -> Tensor:
        """Every frame's tokens cross-attend to the ``(B, L, D)`` context sequence (one call over all frames:
        queries are independent, so this equals per-frame attention without copying the context per frame)."""
        if ctx_tokens is None or self.context_cross is None:
            return tokens
        b, frames, n, d = tokens.shape
        flat = tokens.reshape(b, frames * n, d)
        return (flat + self.context_cross(self.context_norm(flat), ctx_tokens)).reshape(b, frames, n, d)

    def _run_block(self, i: int, tokens: Tensor, cond: Tensor, ctx_tokens, causal: bool, rope) -> Tensor:
        """Block ``i`` plus context cross-attention, recomputed in backward when ``grad_checkpointing`` is on."""

        def run(tok: Tensor) -> Tensor:
            return self._attend_context(self.blocks[i](tok, cond, causal_temporal=causal, rope=rope), ctx_tokens)

        if self.grad_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(run, tokens, use_reentrant=False)
        return run(tokens)

    def _unpatchify(self, tokens: Tensor, cond: Tensor, hp: int, wp: int) -> Tensor:
        b, frames, _, d = tokens.shape
        p, c = self.patch_size, self.in_channels
        sh, sc = self.ada_out(cond).view(b, -1, 2, 1, d).unbind(dim=2)
        out = self.proj_out(_modulate(self.norm_out(tokens), sh, sc)).reshape(b, frames, hp, wp, p, p, c)
        return out.permute(0, 6, 1, 2, 4, 3, 5).reshape(b, c, frames, hp * p, wp * p)

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        *,
        context: Tensor | None = None,
        causal_temporal: bool = False,
        first_frame_latent: Tensor | None = None,
    ) -> Tensor:
        """
        ``x``: ``(B, C, T, H, W)`` noisy latents; ``t``: ``(B,)`` timestep indices, or ``(B, T)`` per frame
        (0 marks a given, clean frame; train with ``trainers video --frame-noise``).
        ``context``: pooled ``(B, context_dim)`` or sequence ``(B, L, context_dim)``.
        ``first_frame_latent``: optional I2V lock ``(B or 1, C, H, W)`` — replaces frame 0 of ``x`` before embed.
        Returns the predicted velocity, shaped like ``x``.
        """
        tokens, cond, ctx_tokens, (hp, wp), rope = self._embed(x, t, context, first_frame_latent)
        for i in range(len(self.blocks)):
            tokens = self._run_block(i, tokens, cond, ctx_tokens, causal_temporal, rope)
        return self._unpatchify(tokens, cond, hp, wp)


def VideoDiT_B_2(**kwargs) -> VideoDiT:
    """Base VideoDiT preset (patch 2)."""
    return VideoDiT(dim=384, depth=12, num_heads=6, patch_size=2, **kwargs)


def VideoDiT_S_2(**kwargs) -> VideoDiT:
    """Small VideoDiT for smoke tests / short clips."""
    return VideoDiT(dim=256, depth=6, num_heads=4, patch_size=2, **kwargs)


def VideoDiT_XS_2(**kwargs) -> VideoDiT:
    """Small enough for a complete training and sampling pass on CPU."""
    return VideoDiT(dim=64, depth=2, num_heads=4, patch_size=2, **kwargs)


VideoDiT_models = {
    "VideoDiT-B/2": VideoDiT_B_2,
    "VideoDiT-S/2": VideoDiT_S_2,
    "VideoDiT-XS/2": VideoDiT_XS_2,
}


class SlotMemoryBank(nn.Module):
    """Discrete entity memory carried frame by frame through the clip.

    Slots read each frame in order (the recurrence that carries an entity across occlusions), then every frame's
    patches read back the slot state of their own frame (one batched call: those reads are independent).
    """

    def __init__(self, dim: int, num_slots: int = 8, num_heads: int = 4) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slots = nn.Parameter(torch.randn(num_slots, dim) * 0.02)
        self.read = Attention(dim, num_heads, cross=True)
        self.write = Attention(dim, num_heads, cross=True)
        self.temporal = Attention(dim, num_heads)
        self.norm_q = LayerNorm(dim)
        self.norm_s = LayerNorm(dim)
        self.norm_w = LayerNorm(dim)

    def forward(self, tokens: Tensor, *, causal_temporal: bool = False) -> tuple[Tensor, Tensor]:
        """``tokens`` ``(B, T, N, D)`` -> updated tokens and temporally attended slot states ``(B, T, K, D)``."""
        b, t, n, d = tokens.shape
        slots = self.slots[None].expand(b, -1, -1)  # (B, K, D)
        slot_traj: list[Tensor] = []
        for ti in range(t):
            slots = slots + self.read(self.norm_s(slots), self.norm_q(tokens[:, ti]))
            slot_traj.append(slots)
        traj = torch.stack(slot_traj, dim=1)  # (B, T, K, D)
        written = self.write(self.norm_w(tokens).reshape(b * t, n, d), self.norm_s(traj).reshape(b * t, -1, d))
        out_frames = tokens + written.reshape(b, t, n, d)
        # Each slot attends over its own trajectory; the per-frame mean of the result is a light residual.
        # Causal: a slot at frame i sees only its states up to i, or a streaming model would read the future.
        st = traj.permute(0, 2, 1, 3).reshape(b * self.num_slots, t, d)
        st = st + self.temporal(st, causal=causal_temporal)
        stacked = st.reshape(b, self.num_slots, t, d).permute(0, 2, 1, 3)
        return out_frames + 0.15 * stacked.mean(dim=2, keepdim=True), stacked


class IdentityTokenBank(nn.Module):
    """Phantom / VACE-style identity pathway: reference tokens outside the denoised latent that every frame
    cross-attends to (zero-initialized output projection)."""

    def __init__(self, dim: int, num_tokens: int = 4, num_heads: int = 4) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.tokens = nn.Parameter(torch.randn(num_tokens, dim) * 0.02)
        self.cross = Attention(dim, num_heads, cross=True)
        self.norm = LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, tokens: Tensor, identity: Tensor | None = None) -> Tensor:
        """``tokens`` ``(B, T, N, D)``; ``identity``: external refs ``(B or 1, L, D)`` / ``(B or 1, D)``, else the
        learned bank. All frames attend in one call (queries are independent)."""
        b, t, n, d = tokens.shape
        if identity is None:
            id_tok = self.tokens[None]
        else:
            id_tok = identity.unsqueeze(1) if identity.ndim == 2 else identity
        flat = tokens.reshape(b, t * n, d)
        out = self.cross(self.norm(flat), id_tok.expand(b, -1, -1))
        return (flat + self.proj(out)).reshape(b, t, n, d)


class PermanentVideoDiT(VideoDiT):
    """VideoDiT with slot-memory permanence + identity token binding."""

    def __init__(
        self,
        in_channels: int = 4,
        dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        patch_size: int = 2,
        context_dim: int | None = None,
        num_slots: int = 8,
        permanence_every: int = 2,
        num_id_tokens: int = 4,
        temporal_rope: bool = False,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            dim=dim,
            depth=depth,
            num_heads=num_heads,
            patch_size=patch_size,
            context_dim=context_dim,
            temporal_rope=temporal_rope,
        )
        self.num_slots = num_slots
        self.permanence_every = max(1, int(permanence_every))
        self.slot_banks = nn.ModuleList(
            [
                SlotMemoryBank(dim, num_slots=num_slots, num_heads=max(1, num_heads // 2))
                for _ in range(math.ceil(depth / self.permanence_every))
            ]
        )
        self.id_bank = IdentityTokenBank(dim, num_tokens=num_id_tokens, num_heads=max(1, num_heads // 2))

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        *,
        context: Tensor | None = None,
        identity: Tensor | None = None,
        causal_temporal: bool = False,
        first_frame_latent: Tensor | None = None,
        return_slots: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """As :meth:`VideoDiT.forward`; ``identity`` feeds the identity bank, and ``return_slots`` also returns the
        last slot bank's states ``(B, T, K, D)`` for ``permanence_consistency_loss``."""
        tokens, cond, ctx_tokens, (hp, wp), rope = self._embed(x, t, context, first_frame_latent)
        tokens = self.id_bank(tokens, identity=identity)
        slot_states = None
        for i in range(len(self.blocks)):
            tokens = self._run_block(i, tokens, cond, ctx_tokens, causal_temporal, rope)
            bank = (i + 1) // self.permanence_every - 1
            if (i + 1) % self.permanence_every == 0 and bank < len(self.slot_banks):
                tokens, slot_states = self.slot_banks[bank](tokens, causal_temporal=causal_temporal)
        out = self._unpatchify(tokens, cond, hp, wp)
        if not return_slots:
            return out
        if slot_states is None:
            b, frames, _, d = tokens.shape
            slot_states = tokens.new_zeros(b, frames, self.num_slots, d)
        return out, slot_states


def permanence_consistency_loss(slot_states: Tensor) -> Tensor:
    """Mean ``1 - cos`` between each slot's features in adjacent frames; ``slot_states`` is ``(B, T, K, D)``."""
    if slot_states.shape[1] < 2:
        return slot_states.new_zeros(())
    return (1.0 - F.cosine_similarity(slot_states[:, 1:], slot_states[:, :-1], dim=-1, eps=1e-12)).mean()


def PermanentVideoDiT_S_2(**kwargs) -> PermanentVideoDiT:
    return PermanentVideoDiT(dim=256, depth=6, num_heads=4, patch_size=2, num_slots=8, **kwargs)


def PermanentVideoDiT_B_2(**kwargs) -> PermanentVideoDiT:
    return PermanentVideoDiT(dim=384, depth=12, num_heads=6, patch_size=2, num_slots=12, **kwargs)


def PermanentVideoDiT_XS_2(**kwargs) -> PermanentVideoDiT:
    """Tiny PermanentVideoDiT for CPU tests of the training loop."""
    return PermanentVideoDiT(dim=64, depth=2, num_heads=4, patch_size=2, num_slots=4, permanence_every=1, **kwargs)


PermanentVideoDiT_models = {
    "PermanentVideoDiT-XS/2": PermanentVideoDiT_XS_2,
    "PermanentVideoDiT-S/2": PermanentVideoDiT_S_2,
    "PermanentVideoDiT-B/2": PermanentVideoDiT_B_2,
}


__all__ = [
    "ARCH_VERSION",
    "Attention",
    "check_arch",
    "VideoDiT",
    "VideoDiT_models",
    "SlotMemoryBank",
    "IdentityTokenBank",
    "PermanentVideoDiT",
    "permanence_consistency_loss",
    "PermanentVideoDiT_S_2",
    "PermanentVideoDiT_XS_2",
    "PermanentVideoDiT_B_2",
    "PermanentVideoDiT_models",
]
