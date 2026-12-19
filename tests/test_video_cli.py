"""``python -m pipelines.video.neural_sample``: the video codec (an image VAE per frame), sampling from a checkpoint
the ``trainers video`` CLI wrote, the ``encode`` command that feeds that trainer, and the safety gates on every input
and output. A tiny stand-in with diffusers' ``AutoencoderKL`` interface replaces the pretrained VAE, so nothing
downloads; one test runs the real diffusers class (random weights) when diffusers is installed."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from pipelines.video import neural_sample as ns
from pipelines.video.video_io import ffmpeg_available, save_frame_rgb, write_video_from_frames
from scripts.tools.trainers import _video_main

CTX = 16
HAS_MP4 = ffmpeg_available() or importlib.util.find_spec("cv2") is not None


class _TinyVAE(torch.nn.Module):
    """diffusers ``AutoencoderKL`` interface with a 2x downscale: latents are the 2x2-mean RGB plus its channel mean,
    and decoding repeats the RGB part, so ``decode(encode(x))`` is ``x`` averaged over 2x2 blocks (exact for images
    made of 2x2 blocks)."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            latent_channels=4, scaling_factor=0.5, shift_factor=None, block_out_channels=(8, 8)
        )
        self.anchor = torch.nn.Parameter(torch.zeros(()))  # a device and dtype for the codec to follow

    def encode(self, x):
        z = F.avg_pool2d(x, 2)
        z = torch.cat([z, z.mean(1, keepdim=True)], 1)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: z))

    def decode(self, z):
        return SimpleNamespace(sample=F.interpolate(z[:, :3], scale_factor=2, mode="nearest"))


def _blocky(frames: int, seed: int = 0) -> np.ndarray:
    """``(frames, 16, 16, 3)`` uint8 images made of 2x2 blocks, which the stand-in VAE round-trips exactly."""
    g = np.random.default_rng(seed)
    return g.integers(0, 256, (frames, 8, 8, 3), dtype=np.uint8).repeat(2, axis=1).repeat(2, axis=2)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory) -> Path:
    """A PermanentVideoDiT-XS/2 checkpoint from three CPU steps of ``trainers video`` on random latent clips."""
    root = tmp_path_factory.mktemp("train")
    g = torch.Generator().manual_seed(0)
    (root / "clips").mkdir()
    for i in range(2):
        torch.save(torch.randn(4, 6, 8, 8, generator=g), root / "clips" / f"c{i}.pt")
    out = root / "ckpt" / "video.pt"
    args = ["--latents-dir", str(root / "clips"), "--model", "PermanentVideoDiT-XS/2", "--context-dim", str(CTX)]
    args += ["--frames", "4", "--batch", "2", "--steps", "3", "--frame-noise", "0.5", "--out", str(out)]
    assert _video_main(args) == 0
    return out


@pytest.fixture
def stub_vae(monkeypatch) -> _TinyVAE:
    vae = _TinyVAE()
    monkeypatch.setattr(ns, "load_video_vae", lambda *a, **k: vae)
    return vae


def _sample(ckpt: Path, out: Path, *extra: str) -> torch.Tensor:
    """Run the sampling CLI (4-frame windows of 16x16 pixels) and return the clip it saved, ``(C, T, H, W)``."""
    argv = ["--ckpt", str(ckpt), "--out", str(out), "--frames", "4", "--height", "16", "--width", "16"]
    assert ns.main([*argv, "--steps", "2", "--device", "cpu", *extra]) == 0
    frame_dir = out.with_suffix("") if out.suffix == ".mp4" else out
    return torch.load(frame_dir / "latents.pt", weights_only=True)


def _pngs(frame_dir: Path) -> list[np.ndarray]:
    return [np.asarray(Image.open(p).convert("RGB")) for p in sorted(frame_dir.glob("frame_*.png"))]


def test_codec_round_trips_frames_in_order_across_chunks():
    vae = _TinyVAE()
    frames = _blocky(6)  # more frames than one VAE call takes
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    latents = ns.encode_video_frames(vae, x)
    assert latents.shape == (4, 6, 8, 8) and ns.vae_downscale(vae) == 2
    assert np.array_equal(ns.decode_video_latents(vae, latents), frames)
    assert np.array_equal(ns.decode_video_latents(vae, latents[None]), frames)  # the sampler's (1, C, T, h, w)
    with pytest.raises(ValueError, match="latents for this VAE"):
        ns.decode_video_latents(vae, latents[:3])


def test_sample_writes_frames_latents_and_video(ckpt, stub_vae, tmp_path):
    latents = _sample(ckpt, tmp_path / "clip")
    assert latents.shape == (4, 4, 8, 8)
    frames = _pngs(tmp_path / "clip")
    assert len(frames) == 4 and all(f.shape == (16, 16, 3) for f in frames)
    assert (tmp_path / "clip" / "video.mp4").is_file() == HAS_MP4
    if HAS_MP4:
        _sample(ckpt, tmp_path / "named.mp4")
        assert (tmp_path / "named.mp4").stat().st_size > 0 and len(_pngs(tmp_path / "named")) == 4


def test_extend_frames_grows_the_clip_and_keeps_its_start(ckpt, stub_vae, tmp_path):
    base = _sample(ckpt, tmp_path / "base")
    longer = _sample(ckpt, tmp_path / "longer", "--extend-frames", "3", "--context-frames", "2")
    assert longer.shape == (4, 7, 8, 8) and len(_pngs(tmp_path / "longer")) == 7
    assert torch.equal(longer[:, :4], base)  # extension only appends


def test_context_latents_stay_bit_identical(ckpt, stub_vae, tmp_path):
    clip = torch.randn(4, 3, 8, 8, generator=torch.Generator().manual_seed(1))
    torch.save(clip, tmp_path / "given.pt")
    out = _sample(ckpt, tmp_path / "cont", "--context-latents", str(tmp_path / "given.pt"), "--extend-frames", "3")
    assert out.shape == (4, 6, 8, 8) and torch.equal(out[:, :3], clip)
    assert len(_pngs(tmp_path / "cont")) == 6
    # The latents.pt a run saves is itself a clip to continue.
    again = _sample(
        ckpt, tmp_path / "again", "--context-latents", str(tmp_path / "cont" / "latents.pt"), "--extend-frames", "2"
    )
    assert again.shape == (4, 8, 8, 8) and torch.equal(again[:, :6], out)


def test_first_frame_output_starts_on_the_image(ckpt, stub_vae, tmp_path):
    image = _blocky(1, seed=5)[0]
    save_frame_rgb(tmp_path / "start.png", image)
    _sample(ckpt, tmp_path / "i2v", "--first-frame", str(tmp_path / "start.png"))
    assert np.array_equal(_pngs(tmp_path / "i2v")[0], image)


def test_clear_errors(ckpt, stub_vae, tmp_path):
    torch.save(torch.randn(4, 8, 8), tmp_path / "flat.pt")
    with pytest.raises(ValueError, match=r"expected a \(C, T, H, W\) latent clip"):
        _sample(ckpt, tmp_path / "o", "--context-latents", str(tmp_path / "flat.pt"), "--extend-frames", "2")
    torch.save(torch.randn(3, 2, 8, 8), tmp_path / "rgb.pt")  # 3 channels: not this model's latent space
    with pytest.raises(ValueError, match="context_latents"):
        _sample(ckpt, tmp_path / "o", "--context-latents", str(tmp_path / "rgb.pt"), "--extend-frames", "2")
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        _sample(tmp_path / "missing.pt", tmp_path / "o")
    with pytest.raises(SystemExit):  # how many frames to add is not guessed
        _sample(ckpt, tmp_path / "o", "--context-latents", str(tmp_path / "rgb.pt"))
    with pytest.raises(SystemExit):  # 18 px is not a whole number of 2x2 latent patches of the 2x VAE
        _sample(ckpt, tmp_path / "o", "--height", "18")
    stub_vae.config.latent_channels = 8
    with pytest.raises(ValueError, match="8-channel latents"):
        _sample(ckpt, tmp_path / "o")


def _gate_spy(monkeypatch) -> list[tuple[int, bool, bool]]:
    """Every prompt counts as sexual, and each image check records (images, sexual, conditioning)."""
    calls: list[tuple[int, bool, bool]] = []

    def spy(images, *, sexual, conditioning=False):
        n = 1 if isinstance(images, (str, Path)) else len(images)
        calls.append((n, sexual, conditioning))

    monkeypatch.setattr(ns, "is_sexual", lambda text: True)
    monkeypatch.setattr(ns, "require_image_allowed", spy)
    return calls


def test_safety_gates_see_every_conditioning_input_and_output(ckpt, stub_vae, tmp_path, monkeypatch):
    calls = _gate_spy(monkeypatch)
    save_frame_rgb(tmp_path / "start.png", _blocky(1)[0])
    _sample(ckpt, tmp_path / "a", "--prompt", "a red ball", "--first-frame", str(tmp_path / "start.png"))
    assert calls == [(1, True, True), (4, True, False)]  # the start image before sampling, then all outputs
    calls.clear()
    torch.save(torch.randn(4, 3, 8, 8), tmp_path / "given.pt")
    given = ["--context-latents", str(tmp_path / "given.pt"), "--extend-frames", "2"]
    _sample(ckpt, tmp_path / "b", "--prompt", "a red ball", *given)
    assert calls == [(3, True, True), (5, True, False)]  # the given clip, decoded, counts as conditioning


def test_segment_engine_decodes_with_the_vae(ckpt, stub_vae, tmp_path):
    from pipelines.video.scene import MasterTimeline, SegmentAssignment, ShotSpec, VideoMode, VideoPlan

    image = _blocky(1, seed=3)[0]
    save_frame_rgb(tmp_path / "start.png", image)
    shot = ShotSpec(index=0, prompt="a red ball rolling", duration_sec=1.0, shot_type="medium", motion_hint="roll")
    plan = VideoPlan(
        mode=VideoMode.I2V,
        user_prompt=shot.prompt,
        timeline=MasterTimeline(fps=8.0, width=16, height=16, duration_sec=1.0),
        shots=[shot],
    )
    assignment = SegmentAssignment(shot=shot, clip=None, start_image=str(tmp_path / "start.png"))
    frames, meta = ns.run_neural_segment(
        assignment,
        plan,
        tmp_path / "work",
        ckpt=str(ckpt),
        target_frames=6,
        width=16,
        height=16,
        steps=2,
        vae=stub_vae,
    )
    assert meta["decoder"] == "vae" and len(frames) == 6
    assert np.array_equal(np.asarray(Image.open(frames[0]).convert("RGB")), image)  # starts on the image


@pytest.mark.skipif(not HAS_MP4, reason="needs ffmpeg or OpenCV to write and read an mp4")
def test_encode_then_train_then_sample(stub_vae, tmp_path):
    frames = []
    for i in range(6):  # a white square moving right
        rgb = np.zeros((16, 16, 3), np.uint8)
        rgb[4:12, 2 * i : 2 * i + 4] = 255
        frames.append(tmp_path / f"src{i}.png")
        save_frame_rgb(frames[-1], rgb)
    video = write_video_from_frames(frames, tmp_path / "src.mp4", fps=8)
    caption = "a white square moving right"
    lat = tmp_path / "latents"
    encode = ["encode", "--video", str(video), "--height", "16", "--width", "16", "--context-dim", str(CTX)]
    assert ns.main([*encode, "--out", str(lat / "clip.pt"), "--prompt", caption, "--device", "cpu"]) == 0
    clip = torch.load(lat / "clip.pt", weights_only=True)
    assert clip.shape == (4, 6, 8, 8)
    assert torch.load(lat / "clip.ctx.pt", weights_only=True).shape[-1] == CTX
    spec = json.loads((lat / "latent_spec.json").read_text(encoding="utf-8"))
    assert spec["channels"] == 4 and spec["scale"] == 0.5

    ckpt = tmp_path / "ckpt" / "video.pt"
    train = ["--latents-dir", str(lat), "--model", "VideoDiT-XS/2", "--context-dim", str(CTX), "--frames", "4"]
    assert _video_main([*train, "--steps", "2", "--out", str(ckpt)]) == 0
    _sample(ckpt, tmp_path / "out.mp4", "--prompt", caption, "--cfg", "2.0", "--solver", "heun")
    assert (tmp_path / "out.mp4").stat().st_size > 0 and len(_pngs(tmp_path / "out")) == 4

    stub_vae.config.scaling_factor = 0.25  # another latent space must not join this folder
    with pytest.raises(ValueError, match="another latent space"):
        ns.main([*encode, "--out", str(lat / "clip2.pt"), "--device", "cpu"])


def test_codec_with_a_real_diffusers_autoencoder(ckpt, tmp_path):
    diffusers = pytest.importorskip("diffusers")
    tiny = diffusers.AutoencoderKL(
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(8, 16),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
    )
    tiny.save_pretrained(tmp_path / "vae")
    vae: Any = ns.load_video_vae(str(tmp_path / "vae"))  # the real loader, from a local folder
    x = torch.rand(5, 3, 16, 16) * 2 - 1
    latents = ns.encode_video_frames(vae, x)
    # The latent space the trainer sees is the posterior mean times scaling_factor, as for image latents.
    expected = vae.encode(x).latent_dist.mode() * vae.config.scaling_factor
    torch.testing.assert_close(latents, expected.transpose(0, 1))
    assert ns.vae_downscale(vae) == 2 and ns.decode_video_latents(vae, latents).shape == (5, 16, 16, 3)
    argv = ["--ckpt", str(ckpt), "--vae", str(tmp_path / "vae"), "--out", str(tmp_path / "o"), "--frames", "4"]
    assert ns.main([*argv, "--height", "16", "--width", "16", "--steps", "2", "--device", "cpu"]) == 0
    assert len(_pngs(tmp_path / "o")) == 4
