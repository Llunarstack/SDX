"""``sample_video_latents``: timestep grid, exactness on straight flows, Heun on curved flows, CFG, I2V lock and
continuation from clean context frames (``context_latents``, ``extend_video_latents``)."""

from __future__ import annotations

import pytest
import torch
from pipelines.video.neural_sample import extend_video_latents, sample_video_latents, video_timestep_grid

SHAPE = (1, 4, 3, 4, 4)


class _Oracle(torch.nn.Module):
    """Exact flow-matching velocity ``(x_s - E[x0 | x_s]) / s`` for data that is one of ``points`` (equal odds).

    One point gives straight paths; two give curved ones (the posterior mean moves as ``s`` falls)."""

    in_channels = 4

    def __init__(self, *points: torch.Tensor) -> None:
        super().__init__()
        self.points = torch.stack(points)  # (P, 1, C, T, H, W)
        self.calls: list[tuple[int, int]] = []  # (batch, timestep index) per forward

    def forward(self, x, t, **_):
        self.calls.append((x.shape[0], int(t[0])))
        s = (t.float() / 999.0).clamp_min(1e-6).view(-1, 1, 1, 1, 1)
        sq = ((x[None] - (1 - s)[None] * self.points).pow(2)).flatten(2).sum(-1)  # (P, B)
        w = torch.softmax(-sq / (2 * s.view(1, -1) ** 2), dim=0)
        mean = (w.view(*w.shape, 1, 1, 1, 1) * self.points).sum(0)
        return (x - mean) / s


def _point(seed: int) -> torch.Tensor:
    return torch.randn(SHAPE, generator=torch.Generator().manual_seed(seed))


def test_grid_runs_noise_to_clean_and_shift_favors_high_noise():
    plain = video_timestep_grid(10, shift=1.0)
    shifted = video_timestep_grid(10, shift=3.0)
    for grid in (plain, shifted):
        assert grid[0] == 999 and grid[-1] == 0 and len(grid) == 11
        assert all(a > b for a, b in zip(grid, grid[1:], strict=False))
    assert sum(i > 500 for i in shifted) > sum(i > 500 for i in plain)
    assert video_timestep_grid(5000)[-1] == 0 and len(set(video_timestep_grid(5000))) == 1000  # no zero steps


def test_sampler_lands_on_x0_with_training_timesteps():
    """Straight flow (one data point): any grid is exact, and the model only ever sees integer indices."""
    x0 = _point(1)
    oracle = _Oracle(x0)
    out = sample_video_latents(oracle, frames=3, height=4, width=4, steps=6)
    torch.testing.assert_close(out, x0, atol=1e-5, rtol=0)
    assert [t for _, t in oracle.calls][0] == 999 and len(oracle.calls) == 6


class _GaussianOracle(torch.nn.Module):
    """Exact velocity for data ``x0 ~ N(0, sigma^2 I)``: ``E[x0 | x_s] = (1-s) sigma^2 / ((1-s)^2 sigma^2 + s^2) x_s``.
    Its paths curve (the shrink factor changes with s), and the exact sample is ``sigma * noise``, so discretization error is measurable without a reference run."""

    in_channels = 4

    def __init__(self, sigma: float) -> None:
        super().__init__()
        self.sigma = sigma
        self.calls = 0

    def forward(self, x, t, **_):
        self.calls += 1
        s = (t.float() / 999.0).clamp_min(1e-6).view(-1, 1, 1, 1, 1)
        mean = (1 - s) * self.sigma**2 / ((1 - s) ** 2 * self.sigma**2 + s**2) * x
        return (x - mean) / s


def test_heun_beats_euler_at_equal_model_calls():
    """Unit-variance data, shift 1: Heun with 4 steps (7 calls) is ~3x closer to the exact sample than Euler with 8
    (8 calls); measured 0.14 vs 0.42 max error. (With sigma 0.1 or shift 3 on this toy the gap shrinks or reverses:
    the field is stiff near s = 0, where Heun's last step is plain Euler.)"""
    kw = {"frames": 3, "height": 4, "width": 4, "shift": 1.0, "seed": 3}
    exact = torch.randn(SHAPE[:2] + (3, 4, 4), generator=torch.Generator().manual_seed(3))
    euler_model, heun_model = _GaussianOracle(1.0), _GaussianOracle(1.0)
    err_euler = float((sample_video_latents(euler_model, steps=8, **kw) - exact).abs().max())
    err_heun = float((sample_video_latents(heun_model, steps=4, heun=True, **kw) - exact).abs().max())
    assert heun_model.calls == 7 < euler_model.calls == 8
    assert err_heun < 0.5 * err_euler


class _ContextEcho(torch.nn.Module):
    """Velocity = the context's first value everywhere, so CFG's combination is visible in the output."""

    in_channels = 4

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[int] = []

    def forward(self, x, t, *, context=None, **_):
        self.batches.append(x.shape[0])
        if context is None:
            return torch.zeros_like(x)
        return context[:, :1].view(-1, 1, 1, 1, 1).expand_as(x)


def test_cfg_is_one_batched_forward_against_zero_context():
    model = _ContextEcho()
    ctx = torch.full((1, 8), 2.0)
    base = sample_video_latents(model, frames=2, height=4, width=4, steps=4, seed=0)  # no context: v = 0
    out = sample_video_latents(model, frames=2, height=4, width=4, steps=4, context=ctx, guidance_scale=3.0, seed=0)
    assert model.batches[-4:] == [2, 2, 2, 2]  # cond + uncond in one call per step
    # v = uncond + 3 (cond - uncond) = 0 + 3 * 2 = 6 for the whole s = 1 -> 0 path, so x moves by -6.
    torch.testing.assert_close(out, base - 6.0)


def test_guidance_interval_limits_cfg_to_mid_noise():
    model = _ContextEcho()
    sample_video_latents(
        model,
        frames=2,
        height=4,
        width=4,
        steps=10,
        shift=1.0,
        context=torch.ones(1, 8),
        guidance_scale=4.0,
        guidance_interval=(0.3, 0.7),
    )
    assert model.batches.count(2) == 5 and model.batches.count(1) == 5  # s = 0.7 .. 0.3 guided


def test_i2v_output_frame0_is_exactly_the_given_latent():
    lock = torch.randn(1, 4, 4, 4)
    for heun in (False, True):
        out = sample_video_latents(
            _Oracle(_point(1), _point(2)), frames=3, height=4, width=4, steps=3, heun=heun, first_frame_latent=lock
        )
        assert torch.equal(out[:, :, 0], lock)


class _FrameSpy(torch.nn.Module):
    """Unit velocity everywhere; records each forward's timesteps and input."""

    in_channels = 4

    def __init__(self) -> None:
        super().__init__()
        self.ts: list[torch.Tensor] = []
        self.xs: list[torch.Tensor] = []

    def forward(self, x, t, **_):
        self.ts.append(t.clone())
        self.xs.append(x.clone())
        return torch.ones_like(x)


def test_context_latents_are_given_at_timestep_zero_and_never_move():
    ctx = torch.randn(1, 4, 2, 4, 4)
    free = sample_video_latents(_FrameSpy(), frames=5, height=4, width=4, steps=3, seed=0)
    for heun in (False, True):
        spy = _FrameSpy()
        out = sample_video_latents(spy, frames=5, height=4, width=4, steps=3, heun=heun, context_latents=ctx, seed=0)
        assert torch.equal(out[:, :, :2], ctx)
        torch.testing.assert_close(out[:, :, 2:], free[:, :, 2:])  # the other frames denoise as without context
        for t in spy.ts:
            assert t.shape == (1, 5) and (t[:, :2] == 0).all() and (t[:, 2:] == t[0, 2]).all() and t[0, 2] > 0
    with pytest.raises(ValueError, match="not both"):
        sample_video_latents(
            _FrameSpy(), frames=5, height=4, width=4, context_latents=ctx, first_frame_latent=ctx[:, :, 0]
        )
    with pytest.raises(ValueError, match="0 < k < 2"):
        sample_video_latents(_FrameSpy(), frames=2, height=4, width=4, context_latents=ctx)


def test_extend_chains_windows_from_the_latest_frames():
    spy = _FrameSpy()
    clip = torch.randn(1, 4, 3, 4, 4)
    out = extend_video_latents(spy, clip, 5, window=4, context_frames=2, steps=2)
    assert out.shape == (1, 4, 8, 4, 4) and torch.equal(out[:, :, :3], clip)
    firsts = spy.xs[::2]  # two Euler evaluations per window; the first sees the window's starting context
    assert len(spy.xs) == 6 and len(firsts) == 3
    for w, x in enumerate(firsts):
        torch.testing.assert_close(x[:, :, :2], out[:, :, 1 + 2 * w : 3 + 2 * w])
    with pytest.raises(ValueError, match="context_frames"):
        extend_video_latents(spy, clip, 2, window=4, context_frames=4)


# --- architecture (models/video_dit.py) ------------------------------------------------------------------------


def test_per_frame_timesteps_equal_shared_ones_and_flag_given_frames():
    from models.video_dit import PermanentVideoDiT_XS_2

    torch.manual_seed(0)
    model = PermanentVideoDiT_XS_2(context_dim=8).eval()
    for p in model.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    x, ctx, t = torch.randn(2, 4, 3, 8, 8), torch.randn(2, 5, 8), torch.tensor([100, 800])
    with torch.no_grad():
        shared = model(x, t, context=ctx)
        torch.testing.assert_close(model(x, t[:, None].expand(2, 3), context=ctx), shared)
        given = t[:, None].expand(2, 3).clone()
        given[:, 0] = 0
        assert not torch.allclose(model(x, given, context=ctx), shared)
    with pytest.raises(ValueError, match="t of shape"):
        model(x, torch.zeros(2, 2, dtype=torch.long))


def test_temporal_rope_scores_depend_only_on_frame_offset():
    from models.video_dit import _apply_rope, temporal_rope_tables

    cos, sin = temporal_rope_tables(8, 16, torch.device("cpu"))
    q, k = torch.randn(1, 1, 1, 16).expand(1, 8, 1, 16), torch.randn(1, 1, 1, 16).expand(1, 8, 1, 16)
    scores = (_apply_rope(q, cos, sin)[:, :, None] * _apply_rope(k, cos, sin)[:, None]).sum(-1)[0, ..., 0]  # (8, 8)
    for offset in (0, 1, 3):
        diag = torch.diagonal(scores, offset)
        torch.testing.assert_close(diag, diag[:1].expand_as(diag), atol=1e-5, rtol=1e-5)


def test_grad_checkpointing_matches_plain_backward():
    from models.video_dit import PermanentVideoDiT_XS_2

    torch.manual_seed(0)
    model = PermanentVideoDiT_XS_2(context_dim=8, temporal_rope=True).train()
    for p in model.parameters():  # leave adaLN-Zero's identity init so every path carries gradient
        p.data.add_(0.02 * torch.randn_like(p))
    x, t, ctx = torch.randn(2, 4, 3, 8, 8), torch.tensor([100, 800]), torch.randn(2, 5, 8)
    grads = []
    for flag in (False, True):
        model.grad_checkpointing = flag
        model.zero_grad()
        model(x, t, context=ctx).pow(2).mean().backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    torch.testing.assert_close(grads[0], grads[1], atol=1e-6, rtol=1e-5)


def test_causal_model_output_ignores_future_frames():
    from models.video_dit import VideoDiT_XS_2

    torch.manual_seed(0)
    model = VideoDiT_XS_2(temporal_rope=True).eval()
    for p in model.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    x = torch.randn(1, 4, 4, 8, 8)
    x2 = x.clone()
    x2[:, :, 2:] = torch.randn(1, 4, 2, 8, 8)
    with torch.no_grad():
        a, b = model(x, torch.tensor([300]), causal_temporal=True), model(x2, torch.tensor([300]), causal_temporal=True)
    torch.testing.assert_close(a[:, :, :2], b[:, :, :2])
    assert not torch.allclose(a[:, :, 2:], b[:, :, 2:])


def test_loader_rebuilds_arch_and_refuses_stale_checkpoints(tmp_path):
    import pytest
    from models.video_dit import ARCH_VERSION, VideoDiT_XS_2
    from pipelines.video.neural_sample import load_video_dit

    model = VideoDiT_XS_2(context_dim=8, temporal_rope=True)
    sd = model.state_dict()
    path = tmp_path / "v.pt"
    torch.save(
        {
            "model": sd,
            "ema": sd,
            "model_name": "VideoDiT-XS/2",
            "context_dim": 8,
            "arch_version": ARCH_VERSION,
            "arch": model.arch,
        },
        path,
    )
    loaded = load_video_dit(path, model_name="VideoDiT-S/2", context_dim=768)  # the checkpoint's own names win
    assert loaded.temporal_rope and loaded.dim == 64 and loaded.context_proj.in_features == 8

    torch.save({"model": sd, "model_name": "VideoDiT-XS/2", "context_dim": 8}, path)  # no version = v1
    with pytest.raises(ValueError, match="architecture v1"):
        load_video_dit(path)
