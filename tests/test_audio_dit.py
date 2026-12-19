"""AudioDiT v0: complex-STFT representation round trip, model shapes, losses, CLI train -> sample, overfit sanity."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from models.audio_dit import AudioDiT_S, AudioDiT_tiny, audio_flow_loss, flow_sample, given_frame_mask, mr_stft_loss
from pipelines.audio.audio_dit import generate_audio, keep_frames, load_audio_dit, sample_main, train_main
from scipy.io import wavfile
from utils.modeling.audio_stft import STFTRepr, read_wav, write_wav

SR = 24000


def _snr_db(ref: torch.Tensor, test: torch.Tensor) -> float:
    return float(10 * torch.log10(ref.pow(2).sum() / (ref - test).pow(2).sum().clamp_min(1e-30)))


def _hard_signals(n: int) -> torch.Tensor:
    """Click at a sample boundary + a 3 s-tau decaying partial (long tail into quiet) + an attack-decay pluck."""
    t = torch.arange(n, dtype=torch.float64) / SR
    click = torch.zeros(n, dtype=torch.float64)
    click[n // 3] = 0.9
    tail = 0.5 * torch.sin(2 * math.pi * 330 * t) * torch.exp(-t / 3.0)
    pluck = (t > 0.25).double() * torch.sin(2 * math.pi * 1500 * t) * torch.exp(-(t - 0.25).clamp_min(0) * 40)
    return torch.stack([click, tail, pluck]).float()


@pytest.mark.parametrize("channels", [1, 2])
def test_stft_round_trip_exact_on_transients_and_decays(channels):
    rep = STFTRepr(channels=channels)
    n = 2 * SR + 123  # odd length: the inverse must honour the exact sample count
    sig = _hard_signals(n)
    wav = sig[:, None].repeat(1, channels, 1)
    if channels == 2:
        wav[:, 1] = torch.roll(wav[:, 1], 7) * 0.5  # distinct right channel (inter-channel delay + level)
    y = rep.encode(wav)
    assert y.shape == (3, 2 * channels, rep.freq_bins, rep.num_frames(n))
    back = rep.decode(y, n)
    assert back.shape == wav.shape
    for i in range(3):
        assert _snr_db(wav[i], back[i]) > 60.0


def test_stft_compression_and_scale():
    rep, rep2 = STFTRepr(), STFTRepr(scale=2.0)
    wav = 0.1 * torch.randn(1, 1, SR)
    y = rep.encode(wav)
    assert 0.3 < float(y.std()) < 2.0  # ~unit variance for -20 dBFS material
    assert torch.allclose(rep2.encode(wav), 2 * y, atol=1e-5)
    assert torch.allclose(rep2.decode(rep2.encode(wav), SR), wav, atol=1e-5)
    # alpha = 0.5: a 20 dB (10x) louder signal is only ~3.16x larger in the representation
    assert float(rep.encode(10 * wav).std() / y.std()) == pytest.approx(math.sqrt(10), rel=1e-3)
    assert torch.isfinite(rep.encode(torch.zeros(1, 1, 4000))).all()


def test_wav_io_round_trip(tmp_path):
    x = (0.5 * np.sin(np.linspace(0, 200, 8000))).astype(np.float32)[None].repeat(2, 0)
    write_wav(tmp_path / "a.wav", x, 16000)
    back = read_wav(tmp_path / "a.wav", 16000, 2)
    assert back.shape == (2, 8000) and np.abs(back - x).max() < 1e-4
    up = read_wav(tmp_path / "a.wav", 24000, 1)  # resampled and downmixed
    assert up.shape == (1, 12000)
    soundfile = pytest.importorskip("soundfile")
    flac = tmp_path / "a.flac"
    soundfile.write(str(flac), x.T, 16000)
    flac_back = read_wav(flac, 16000, 2)
    assert flac_back.shape == (2, 8000) and np.abs(flac_back - x).max() < 1e-4


@pytest.mark.parametrize("frames", [1, 17, 40])
def test_model_shapes_any_length_and_context_forms(frames):
    torch.manual_seed(0)
    m = AudioDiT_tiny(in_channels=4, freq_bins=65, context_dim=12)
    x = torch.randn(2, 4, 65, frames)
    t = torch.tensor([0, 999])
    for ctx in (None, torch.randn(2, 12), torch.randn(2, 5, 12)):
        assert m(x, t, context=ctx).shape == x.shape
    assert m(x, t).abs().max() == 0  # zero-initialized head
    assert torch.isfinite(m(torch.randn(1, 4, 65, frames), torch.tensor([500]))).all()


def test_model_s_size():
    n = sum(p.numel() for p in AudioDiT_S(context_dim=768).parameters())
    assert 30e6 < n < 60e6


def test_mr_stft_loss_zero_for_identical_and_positive_otherwise():
    a = torch.randn(2, 1, 8000)
    assert torch.allclose(mr_stft_loss(a, a.clone()), torch.zeros(2))
    d = mr_stft_loss(a, a + 0.1 * torch.randn_like(a))
    assert d.shape == (2,) and (d > 0).all()


def test_audio_flow_loss_terms_finite_with_gradients():
    torch.manual_seed(0)
    rep = STFTRepr(n_fft=256, hop=64)
    m = AudioDiT_tiny(in_channels=2, freq_bins=rep.freq_bins, context_dim=8)
    x0 = rep.encode(0.3 * torch.randn(2, 1, 4096))
    loss, logs = audio_flow_loss(m, x0, context=torch.randn(2, 3, 8), repr=rep, spectral_weight=0.5)
    assert torch.isfinite(loss) and set(logs) == {"flow", "spectral"}
    assert logs["spectral"] > 0
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    with pytest.raises(ValueError):
        audio_flow_loss(m, x0, spectral_weight=1.0)


def test_flow_sample_cfg_shape():
    m = AudioDiT_tiny(in_channels=2, freq_bins=33, context_dim=8).eval()
    out = flow_sample(m, (1, 2, 33, 9), context=torch.randn(1, 2, 8), steps=3, cfg_scale=4.0, shift=3.0)
    assert out.shape == (1, 2, 33, 9) and torch.isfinite(out).all()


def test_flow_sample_heun_and_cfg_interval():
    torch.manual_seed(0)
    m = AudioDiT_tiny(in_channels=2, freq_bins=33, context_dim=8).eval()
    for p in m.parameters():  # the zero-initialized head predicts x0 = 0 for any input; perturb so solvers differ
        p.data.add_(0.02 * torch.randn_like(p))
    calls: list[int] = []
    m.register_forward_hook(lambda mod, args, out: calls.append(args[0].shape[0]))
    ctx = torch.randn(1, 2, 8)

    def run(**kw):
        calls.clear()
        out = flow_sample(m, (1, 2, 33, 9), context=ctx, steps=4, generator=torch.Generator().manual_seed(1), **kw)
        return out, list(calls)

    euler, euler_calls = run()
    heun, heun_calls = run(solver="heun")
    assert len(euler_calls) == 4 and len(heun_calls) == 7  # a corrector call on every step but the last (s = 0)
    assert not torch.allclose(euler, heun)
    # Outside its interval guidance is skipped: no unconditional batch is run and the result is the unguided one.
    off, off_calls = run(cfg_scale=4.0, cfg_interval=(0.0, 0.0))
    assert torch.equal(off, euler) and off_calls == [1, 1, 1, 1]
    on, on_calls = run(cfg_scale=4.0)
    assert on_calls == [2, 2, 2, 2] and not torch.allclose(on, euler)
    with pytest.raises(ValueError, match="solver"):
        flow_sample(m, (1, 2, 33, 9), solver="rk4")


def test_cli_train_resume_sample_writes_wav(tmp_path):
    from scripts.tools.trainers import main as trainers_main

    data = tmp_path / "data"
    t = np.arange(SR // 2) / SR
    write_wav(data / "a.wav", (0.3 * np.sin(2 * np.pi * 220 * t))[None], SR)
    write_wav(data / "sub" / "b.wav", (0.3 * np.sin(2 * np.pi * 330 * t))[None], 48000)
    torch.save(torch.randn(4, 16), data / "a.ctx.pt")  # b has no context -> zeros
    ckpt = tmp_path / "ck.pt"
    common = ["--model", "AudioDiT-tiny", "--batch", "2", "--clip-seconds", "0.25", "--device", "cpu"]
    assert trainers_main(["audio", "--data-dir", str(data), "--steps", "3", "--context-dim", "16",
                          "--spectral-weight", "0.1", "--out", str(ckpt), *common]) == 0  # fmt: skip
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert state["step"] == 3 and state["repr"]["sample_rate"] == SR and state["context_dim"] == 16
    assert (
        train_main(["--resume", str(ckpt), "--data-dir", str(data), "--steps", "4", "--out", str(ckpt), *common]) == 0
    )
    assert torch.load(ckpt, map_location="cpu", weights_only=True)["step"] == 4

    out = tmp_path / "gen.wav"
    torch.save(torch.randn(16), tmp_path / "prompt.pt")
    assert sample_main(["--ckpt", str(ckpt), "--out", str(out), "--seconds", "0.6", "--steps", "3",
                        "--context", str(tmp_path / "prompt.pt"), "--device", "cpu"]) == 0  # fmt: skip
    sr, pcm = wavfile.read(out)
    assert sr == SR and pcm.dtype == np.int16 and pcm.shape == (int(0.6 * SR),)


def test_synthetic_smoke_batch_without_data(tmp_path):
    ckpt = tmp_path / "s.pt"
    args = ["--model", "AudioDiT-tiny", "--steps", "2", "--batch", "3", "--clip-seconds", "0.2", "--channels", "2"]
    assert train_main([*args, "--context-dim", "0", "--device", "cpu", "--out", str(ckpt)]) == 0
    model, rep, meta = load_audio_dit(ckpt)
    assert meta["context_dim"] is None and meta["num_refs"] == 0 and rep.channels == 2
    assert isinstance(meta["args"], dict) and "frame_noise" in meta["args"]
    wav = generate_audio(model, rep, 0.3, steps=2)
    assert wav.shape == (2, int(0.3 * SR)) and float(wav.abs().max()) <= 0.95 + 1e-6


def _active_tiny(**kw) -> torch.nn.Module:
    torch.manual_seed(0)
    m = AudioDiT_tiny(in_channels=2, freq_bins=33, **kw).eval()
    for p in m.parameters():  # leave the zero-init identity so the conditioning paths matter
        p.data.add_(0.05 * torch.randn_like(p))
    return m


def test_per_frame_time_equals_shared_and_flags_given_frames():
    m = _active_tiny(context_dim=8)
    x, t, ctx = torch.randn(2, 2, 33, 9), torch.tensor([100, 800]), torch.randn(2, 3, 8)
    with torch.no_grad():
        shared = m(x, t, context=ctx)
        torch.testing.assert_close(m(x, t[:, None].expand(2, 9), context=ctx), shared)
        given = t[:, None].expand(2, 9).clone()
        given[:, :3] = 0
        assert not torch.allclose(m(x, given, context=ctx), shared)
    with pytest.raises(ValueError, match="t of shape"):
        m(x, torch.zeros(2, 4, dtype=torch.long))


def test_given_frame_mask_leaves_one_contiguous_hole():
    torch.manual_seed(0)
    mask = given_frame_mask(600, 10, 1.0)
    hole = ~mask
    assert ((hole.sum(1) >= 1) & (hole.sum(1) <= 9)).all()
    assert (hole.int().diff(dim=1).abs().sum(1) <= 2).all()  # one run of free frames
    ends, starts = hole[:, -1], hole[:, 0]
    assert ends.float().mean() > 0.3 and starts.float().mean() > 0.3 and (~ends & ~starts).any()  # all three kinds
    assert not given_frame_mask(8, 10, 0.0).any() and not given_frame_mask(8, 1, 1.0).any()


def test_flow_sample_keeps_known_frames_exactly():
    m = _active_tiny(context_dim=8)
    seen = []
    m.register_forward_pre_hook(lambda _m, args: seen.append(args[1].clone()))
    shape = (1, 2, 33, 9)
    known = torch.randn(shape)
    mask = torch.zeros(9, dtype=torch.bool)
    mask[:3] = mask[7:] = True  # infill frames 3..6
    for solver, cfg in (("euler", 1.0), ("heun", 3.0)):
        out = flow_sample(m, shape, context=torch.randn(1, 2, 8), steps=3, solver=solver, cfg_scale=cfg,
                          known=known, known_mask=mask)  # fmt: skip
        assert torch.equal(out[..., mask], known[..., mask]) and not torch.allclose(out[..., 3:7], known[..., 3:7])
    assert all(t.shape[-1] == 9 and (t[:, mask] == 0).all() and (t[:, ~mask] > 0).all() for t in seen)
    with pytest.raises(ValueError, match="go together"):
        flow_sample(m, shape, steps=2, known=known)
    with pytest.raises(ValueError, match="a frame free"):
        flow_sample(m, shape, steps=2, known=known, known_mask=torch.ones(9, dtype=torch.bool))


def test_frame_noise_loss_trains_only_free_frames():
    m = _active_tiny()
    rep = STFTRepr(SR, 64, 16, 1)
    x0 = rep.encode(0.1 * torch.randn(2, 1, 16 * 160))  # longer than the 2048-point MR-STFT window
    loss, logs = audio_flow_loss(m, x0, repr=rep, spectral_weight=0.5, frame_noise=1.0)
    loss.backward()
    assert math.isfinite(float(loss)) and logs["spectral"] >= 0.0
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.parameters())


def test_keep_frames_frees_every_window_that_touches_new_audio():
    rep = STFTRepr(SR, 64, 16, 1)
    keep = torch.randn(1, 160)
    known, mask = keep_frames(rep, keep, 320, regen=(48 / SR, 80 / SR))  # regenerate samples 48..79, extend past 160
    centers = torch.arange(rep.num_frames(320)) * 16
    lo, hi = (centers - 32).clamp(0, 320), (centers + 32).clamp(0, 320)
    clean = ((hi <= 48) | (lo >= 80)) & (hi <= 160)
    assert torch.equal(mask, clean) and mask[:2].all() and not mask[-1]
    assert known.shape == (1, 2, rep.freq_bins, rep.num_frames(320))


def test_cli_infill_keeps_the_audio_outside_the_hole(tmp_path):
    ckpt = tmp_path / "f.pt"
    args = ["--model", "AudioDiT-tiny", "--steps", "2", "--batch", "2", "--clip-seconds", "0.2", "--context-dim", "0"]
    assert train_main([*args, "--frame-noise", "1.0", "--device", "cpu", "--out", str(ckpt)]) == 0
    t = np.arange(int(0.5 * SR)) / SR
    src = tmp_path / "in.wav"
    write_wav(src, (0.3 * np.sin(2 * np.pi * 330 * t))[None], SR)
    out = tmp_path / "out.wav"
    assert sample_main(["--ckpt", str(ckpt), "--out", str(out), "--seconds", "0.5", "--steps", "2", "--keep-wav",
                        str(src), "--regen", "0.2:0.3", "--device", "cpu"]) == 0  # fmt: skip
    a, b = read_wav(src, SR, 1)[0], read_wav(out, SR, 1)[0]
    head = slice(0, int(0.2 * SR) - 1024)  # windows that touch the hole are regenerated too
    gain = float(np.dot(a[head], b[head]) / np.dot(a[head], a[head]))  # the peak ceiling may scale the whole clip
    assert 0.0 < gain <= 1.0 + 1e-3 and np.abs(b[head] - gain * a[head]).max() < 2e-3
    with pytest.raises(SystemExit):
        sample_main(["--ckpt", str(ckpt), "--out", str(out), "--regen", "0.3:0.2", "--keep-wav", str(src)])


def test_overfit_single_tone_recovers_pitch(tmp_path):
    """300 CPU steps on one 440 Hz pluck: velocity loss falls far below a fresh model's and samples carry the pitch."""
    f0 = 440.0
    t = np.arange(SR // 2) / SR
    x = 0.5 * np.sin(2 * np.pi * f0 * t) * np.minimum(t / 0.005, 1.0) * np.exp(-2.0 * t)
    write_wav(tmp_path / "data" / "tone.wav", x[None], SR)
    ckpt = tmp_path / "o.pt"
    assert train_main(["--data-dir", str(tmp_path / "data"), "--model", "AudioDiT-tiny", "--steps", "300", "--batch",
                       "4", "--clip-seconds", "0.5", "--context-dim", "0", "--lr", "1e-3", "--ema-decay", "0.95",
                       "--log-every", "100", "--save-every", "0", "--device", "cpu", "--out", str(ckpt)]) == 0  # fmt: skip
    model, rep, _ = load_audio_dit(ckpt)
    x0 = rep.encode(torch.from_numpy(x).float()[None, None]).repeat(64, 1, 1, 1)
    torch.manual_seed(1)
    fresh = AudioDiT_tiny(in_channels=2, freq_bins=rep.freq_bins)
    with torch.no_grad():
        trained_loss = float(audio_flow_loss(model, x0)[0])
        fresh_loss = float(audio_flow_loss(fresh, x0)[0])
    assert trained_loss < 0.25 * fresh_loss
    wav = generate_audio(model, rep, 0.5, steps=30, cfg_scale=1.0, seed=0)[0].numpy()
    spec = np.abs(np.fft.rfft(wav * np.hanning(len(wav)), 8 * len(wav)))
    peak_hz = np.fft.rfftfreq(8 * len(wav), 1 / SR)[spec.argmax()]
    assert abs(peak_hz - f0) / f0 < 0.05
