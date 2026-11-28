"""The ``trainers video`` command: latent-clip dataset, joint image+video batches, checkpoint/resume, and a CPU
overfit showing the loop actually learns."""

from __future__ import annotations

from pathlib import Path

import torch
from diffusion.flow_matching import flow_time_to_index
from pipelines.video.neural_sample import load_video_dit, sample_video_latents
from scripts.tools.trainers import (
    _collate_video,
    _joint_video_batches,
    _latent_files,
    _video_main,
    _VideoLatentClips,
)
from torch.utils.data import DataLoader

CTX = 16


def _write_clips(root: Path, n: int, frames: int, *, ctx: bool = True, seed: int = 0) -> list[Path]:
    g = torch.Generator().manual_seed(seed)
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        torch.save(torch.randn(4, frames, 8, 8, generator=g), root / f"clip{i}.pt")
        if ctx:
            torch.save(torch.randn(CTX, generator=g), root / f"clip{i}.ctx.pt")
    return _latent_files(str(root))


def _write_images(root: Path, n: int) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        torch.save(torch.randn(4, 8, 8), root / f"img{i}.pt")
    return _latent_files(str(root))


def test_dataset_random_windows_and_contexts(tmp_path: Path):
    # Frame value = frame index, so a window is identified by its first frame.
    clip = torch.arange(12, dtype=torch.float32).view(1, 12, 1, 1).expand(4, 12, 8, 8).clone()
    torch.save(clip, tmp_path / "a.pt")
    torch.save(torch.ones(CTX), tmp_path / "a.ctx.pt")
    torch.save(torch.zeros(4, 8, 8), tmp_path / "img.pt")  # image, no context
    paths = _latent_files(str(tmp_path))
    assert [p.name for p in paths] == ["a.pt", "img.pt"]  # .ctx.pt files are not clips

    ds = _VideoLatentClips(paths, frames=5, context_dim=CTX)
    starts = set()
    for _ in range(40):
        x, c = ds[0]
        assert x.shape == (4, 5, 8, 8)
        torch.testing.assert_close(x[0, :, 0, 0], x[0, 0, 0, 0] + torch.arange(5.0))  # contiguous window
        starts.add(int(x[0, 0, 0, 0]))
        assert torch.equal(c, torch.ones(CTX))
    assert len(starts) > 3 and min(starts) >= 0 and max(starts) <= 7

    img, img_ctx = ds[1]
    assert img.shape == (4, 1, 8, 8) and torch.equal(img_ctx, torch.zeros(CTX))

    dropped = _VideoLatentClips(paths[:1], frames=5, context_dim=CTX, cond_dropout=1.0)
    assert torch.equal(dropped[0][1], torch.zeros(CTX))


def test_collate_pads_sequence_contexts():
    clips, ctx = _collate_video(
        [(torch.zeros(4, 2, 8, 8), torch.ones(3, CTX)), (torch.zeros(4, 2, 8, 8), torch.ones(CTX))]
    )
    assert clips.shape == (2, 4, 2, 8, 8) and ctx.shape == (2, 3, CTX)
    assert torch.equal(ctx[1, 1:], torch.zeros(2, CTX))


def test_joint_batches_mix_images_at_ratio(tmp_path: Path):
    video = DataLoader(
        _VideoLatentClips(_write_clips(tmp_path / "v", 3, 6), 4, CTX),
        batch_size=2,
        shuffle=True,
        collate_fn=_collate_video,
    )
    image = DataLoader(
        _VideoLatentClips(_write_images(tmp_path / "i", 3), 4, CTX),
        batch_size=2,
        shuffle=True,
        collate_fn=_collate_video,
    )
    batches = _joint_video_batches(video, image, 0.25, torch.Generator().manual_seed(0))
    frames = [next(batches)[0].shape[2] for _ in range(400)]
    assert set(frames) == {1, 4}
    assert abs(frames.count(1) / len(frames) - 0.25) < 0.07


def test_permanent_video_dit_handles_single_frame():
    model = load_video_dit(None, model_name="PermanentVideoDiT-XS/2", context_dim=CTX)
    out, slots = model(
        torch.randn(2, 4, 1, 8, 8), torch.tensor([10, 500]), context=torch.randn(2, CTX), return_slots=True
    )
    assert out.shape == (2, 4, 1, 8, 8) and slots.shape[1] == 1


def test_short_run_checkpoint_loads_and_resumes(tmp_path: Path, capsys):
    _write_clips(tmp_path / "v", 3, 6)
    _write_images(tmp_path / "i", 2)
    ckpt = tmp_path / "out" / "video.pt"
    common = [
        "--latents-dir",
        str(tmp_path / "v"),
        "--image-latents-dir",
        str(tmp_path / "i"),
        "--model",
        "PermanentVideoDiT-XS/2",
        "--context-dim",
        str(CTX),
        "--frames",
        "4",
        "--batch",
        "2",
        "--i2v-prob",
        "0.5",
        "--ema-decay",
        "0.9",
        "--out",
        str(ckpt),
    ]
    assert _video_main([*common, "--steps", "3"]) == 0
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert state["step"] == 3 and {"model", "ema", "opt"} <= set(state)
    assert not torch.equal(state["model"]["proj_out.weight"], state["ema"]["proj_out.weight"])

    loaded = load_video_dit(ckpt, model_name="PermanentVideoDiT-XS/2", context_dim=CTX)
    torch.testing.assert_close(loaded.state_dict()["proj_out.weight"], state["ema"]["proj_out.weight"])

    assert _video_main([*common, "--steps", "5", "--resume", str(ckpt)]) == 0
    assert "Resumed" in capsys.readouterr().out
    assert torch.load(ckpt, map_location="cpu", weights_only=True)["step"] == 5


def test_smoke_path_without_latents(tmp_path: Path):
    out = tmp_path / "smoke.pt"
    assert (
        _video_main(
            [
                "--latents-dir",
                str(tmp_path / "none"),
                "--model",
                "VideoDiT-XS/2",
                "--context-dim",
                str(CTX),
                "--frames",
                "2",
                "--dry-run",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert out.is_file()


@torch.no_grad()
def _fixed_eval_loss(model, clips: torch.Tensor, ctx: torch.Tensor) -> float:
    """Velocity MSE at fixed noise and flow times, so before/after numbers are comparable."""
    g = torch.Generator().manual_seed(123)
    losses = []
    for s in (0.2, 0.5, 0.8):
        eps = torch.randn(clips.shape, generator=g)
        t_idx = flow_time_to_index(torch.full((clips.shape[0],), s), 1000)
        st = (t_idx.float() / 999).view(-1, 1, 1, 1, 1)
        out = model((1 - st) * clips + st * eps, t_idx, context=ctx)
        losses.append(float((out - (eps - clips)).pow(2).mean()))
    return sum(losses) / len(losses)


def test_overfit_two_clips_drives_loss_down(tmp_path: Path):
    paths = _write_clips(tmp_path / "v", 2, 4, seed=7)
    clips = torch.stack([torch.load(p, weights_only=True) for p in paths])
    ctx = torch.stack([torch.load(p.with_name(p.stem + ".ctx.pt"), weights_only=True) for p in paths])
    ckpt = tmp_path / "overfit.pt"
    torch.manual_seed(0)
    before = _fixed_eval_loss(load_video_dit(None, model_name="VideoDiT-XS/2", context_dim=CTX), clips, ctx)
    assert (
        _video_main(
            [
                "--latents-dir",
                str(tmp_path / "v"),
                "--model",
                "VideoDiT-XS/2",
                "--context-dim",
                str(CTX),
                "--frames",
                "4",
                "--batch",
                "2",
                "--steps",
                "200",
                "--lr",
                "4e-3",
                "--warmup-steps",
                "10",
                "--cond-dropout",
                "0",
                "--ema-decay",
                "0.99",
                "--log-every",
                "50",
                "--out",
                str(ckpt),
            ]
        )
        == 0
    )
    trained = load_video_dit(ckpt, model_name="VideoDiT-XS/2", context_dim=CTX)
    after = _fixed_eval_loss(trained, clips, ctx)
    swapped = _fixed_eval_loss(trained, clips, ctx.flip(0))  # each clip with the other clip's context
    print(f"overfit eval loss: before={before:.4f} after={after:.4f} swapped-context={swapped:.4f}")
    # Measured on CPU: 2.38 -> 1.03, swapped 2.71 (500 steps reach 0.52); a tiny model memorizing white noise.
    assert after < 0.55 * before
    assert swapped > 2.0 * after  # it learned which clip each context names, not just the data mean


def test_sampler_runs_noise_to_clean_with_training_timesteps():
    """Oracle velocity for a single clean clip: a sampler that starts at noise (s=1) and steps to s=0 with the
    trainer's integer timestep indices lands exactly on it; the old 0 -> 1 float loop could not."""
    x0 = torch.randn(1, 4, 3, 8, 8, generator=torch.Generator().manual_seed(1))
    seen = []

    class Oracle(torch.nn.Module):
        in_channels = 4

        def forward(self, x, t, **_):
            seen.append(t)
            s = t.float() / 999.0
            return (x - x0) / s.clamp_min(1e-6).view(-1, 1, 1, 1, 1)

    out = sample_video_latents(Oracle(), frames=3, height=8, width=8, steps=6)
    assert torch.allclose(out, x0, atol=1e-5)
    assert all(t.dtype == torch.long for t in seen)
    ids = [int(t) for t in seen]
    assert ids[0] == 999 and len(ids) == 6 and all(a > b > 0 for a, b in zip(ids, ids[1:], strict=False))
