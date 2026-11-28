"""``sample_video_latents``: timestep grid, exactness on straight flows, Heun on curved flows, CFG and I2V lock."""

from __future__ import annotations

import torch
from pipelines.video.neural_sample import sample_video_latents, video_timestep_grid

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
