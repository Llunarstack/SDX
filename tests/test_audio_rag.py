"""Retrieval-augmented AudioDiT: local sound library (text / audio / mixed search, persistence, provenance), reference
conditioning in the model, self-exclusion during training, and a train -> ``--lookup`` sample run."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from models.audio_dit import AudioDiT_tiny
from pipelines.audio.audio_dit import WavClipDataset, sample_main, train_main
from scipy.io import wavfile
from utils.audio import sound_library
from utils.audio.sound_library import SoundLibrary
from utils.audio.wav import write_wav
from utils.modeling.audio_stft import STFTRepr

SR = 24000


@pytest.fixture
def library_dir(tmp_path):
    """tone / noise / chirp / clicks with captions (one via .txt, one via file name only) and provenance on one."""
    d = tmp_path / "lib"
    t = np.arange(SR) / SR
    rng = np.random.default_rng(0)
    clips = {
        "tone": (0.4 * np.sin(2 * np.pi * 440 * t), {"caption": "a pure sine tone", "tags": ["synth"],
                                                       "license": "CC0", "attribution": "SDX tests"}),
        "rain": (0.2 * rng.standard_normal(SR), {"caption": "steady rain on a tin roof"}),
        "chirp": (0.4 * np.sin(2 * np.pi * (200 * t + 2000 * t**2)), None),
        "metronome_clicks": ((np.arange(SR) % 2400 == 0) * 0.9, None),
    }  # fmt: skip
    for name, (x, meta) in clips.items():
        write_wav(d / f"{name}.wav", x[None], SR)
        if meta:
            (d / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "chirp.txt").write_text("rising chirp sweep", encoding="utf-8")
    return d


def test_text_search_ranks_the_right_clip_first(library_dir):
    lib = SoundLibrary.build(library_dir)
    assert len(lib) == 4
    for query, want in [("rain on a tin roof", "rain"), ("sine tone", "tone"), ("sweep", "chirp"),
                        ("metronome", "metronome_clicks")]:  # fmt: skip
        hits = lib.search_text(query, 3)
        assert hits and hits[0].record.stem == want, (query, [h.record.path for h in hits])
    assert lib.search_text("helicopter", 3) == []


def test_audio_search_finds_near_duplicate_and_mixed_search(library_dir, tmp_path):
    lib = SoundLibrary.build(library_dir)
    rng = np.random.default_rng(1)
    t = np.arange(SR // 2) / 16000
    dup = 0.1 * np.sin(2 * np.pi * 440 * t) + 0.001 * rng.standard_normal(t.size)  # quieter, shorter, 16 kHz, noisy
    write_wav(tmp_path / "query.wav", dup[None], 16000)
    hits = lib.search_audio(tmp_path / "query.wav", 2)
    assert hits[0].record.stem == "tone" and hits[0].score > 0.95 and hits[0].score > hits[1].score + 0.1
    # Array query with its own rate works the same.
    assert lib.search_audio(dup[None], 1, sample_rate=16000)[0].record.stem == "tone"
    # Mixed: text says rain, sound says tone; the weight decides.
    assert lib.search("rain", tmp_path / "query.wav", 1, text_weight=0.9)[0].record.stem == "rain"
    assert lib.search("rain", tmp_path / "query.wav", 1, text_weight=0.1)[0].record.stem == "tone"


def test_index_persistence_incremental_rebuild_and_provenance(library_dir, monkeypatch):
    lib = SoundLibrary.build(library_dir)
    loaded = SoundLibrary.load(lib.index_path)
    assert [r.path for r in loaded.records] == [r.path for r in lib.records]
    assert loaded.records[0].embedding == lib.records[0].embedding
    by = {r.stem: r for r in loaded.records}
    assert (by["tone"].license, by["tone"].attribution) == ("CC0", "SDX tests")
    assert (by["rain"].license, by["rain"].attribution, by["rain"].source) == ("unknown", "unknown", "unknown")
    assert by["metronome_clicks"].text == "metronome clicks" and by["chirp"].text == "rising chirp sweep"

    calls = []
    real = sound_library.embed_audio
    monkeypatch.setattr(sound_library, "embed_audio", lambda *a, **k: calls.append(1) or real(*a, **k))
    SoundLibrary.build(library_dir)
    assert calls == []  # nothing changed -> nothing re-analysed
    (library_dir / "rain.json").write_text(json.dumps({"caption": "hail", "license": "CC-BY-4.0"}), encoding="utf-8")
    again = {r.stem: r for r in SoundLibrary.build(library_dir).records}
    assert len(calls) == 1 and again["rain"].text == "hail" and again["rain"].license == "CC-BY-4.0"


def test_model_forward_with_and_without_references():
    torch.manual_seed(0)
    m = AudioDiT_tiny(in_channels=2, freq_bins=33, context_dim=8, num_refs=2, ref_tokens=3)
    for p in m.parameters():  # leave zero init so references actually change the output
        torch.nn.init.normal_(p, std=0.05)
    x, t = torch.randn(2, 2, 33, 12), torch.tensor([10, 900])
    ref = torch.randn(2, 2, 2, 33, 7)
    with_refs = m(x, t, context=torch.randn(2, 4, 8), reference=ref)
    assert with_refs.shape == x.shape
    assert m(x, t, reference=ref[:, :1]).shape == x.shape  # fewer references than slots
    assert m(x, t).shape == x.shape  # no references, no context
    # Dropped references (keep = 0) are exactly the no-reference null.
    assert torch.allclose(m(x, t, reference=ref, reference_keep=torch.zeros(2, 2)), m(x, t), atol=1e-6)
    assert not torch.allclose(m(x, t, reference=ref), m(x, t))
    with pytest.raises(ValueError):
        m(x, t, reference=torch.randn(2, 3, 2, 33, 7))


def test_training_retrieval_excludes_the_query_clip(library_dir):
    write_wav(library_dir / "copies" / "tone.wav", np.zeros((1, SR // 4)), SR)  # same stem: another cut of "tone"
    (library_dir / "rain2.json").write_text(json.dumps({"caption": "rain", "source": "rec-7"}), encoding="utf-8")
    (library_dir / "rain3.json").write_text(json.dumps({"caption": "rain", "source": "rec-7"}), encoding="utf-8")
    for stem in ("rain2", "rain3"):
        write_wav(library_dir / f"{stem}.wav", 0.1 * np.random.default_rng(2).standard_normal((1, SR // 4)), SR)
    lib = SoundLibrary.build(library_dir)
    rep = STFTRepr()
    data = WavClipDataset(library_dir, rep, 4096, None, library=lib, num_refs=3, ref_samples=2048)
    for path, refs in zip(data.paths, data.refs, strict=True):
        assert refs, path
        assert all(r.stem != path.stem for r in refs), (path, refs)
    by = {p.relative_to(library_dir).as_posix(): [r.name for r in refs] for p, refs in zip(data.paths, data.refs)}
    assert "rain3.wav" not in by["rain2.wav"]  # same recording source
    wav, ctx, refs, keep = data[0]
    assert refs.shape == (3, 1, 2048) and keep.tolist() == [1.0, 1.0, 1.0]


def test_train_with_references_then_sample_with_lookup(library_dir, tmp_path, capsys):
    ckpt = tmp_path / "rag.pt"
    common = ["--model", "AudioDiT-tiny", "--device", "cpu", "--clip-seconds", "0.25", "--ref-seconds", "0.2"]
    assert train_main(["--data-dir", str(library_dir), "--num-refs", "2", "--steps", "3", "--batch", "2",
                       "--context-dim", "0", "--out", str(ckpt), *common]) == 0  # fmt: skip
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert state["num_refs"] == 2 and state["step"] == 3
    capsys.readouterr()

    out = tmp_path / "rag.wav"
    assert sample_main(["--ckpt", str(ckpt), "--library", str(library_dir), "--lookup", "a pure sine tone",
                        "--out", str(out), "--seconds", "0.5", "--steps", "3", "--device", "cpu"]) == 0  # fmt: skip
    printed = capsys.readouterr().out
    assert "tone.wav" in printed and "license: CC0 | attribution: SDX tests" in printed
    sr, pcm = wavfile.read(out)
    assert sr == SR and pcm.shape == (SR // 2,)

    # --like without a library uses the example itself as the reference.
    assert sample_main(["--ckpt", str(ckpt), "--like", str(library_dir / "rain.wav"), "--out", str(out),
                        "--seconds", "0.3", "--steps", "2", "--device", "cpu"]) == 0  # fmt: skip
    assert "user-supplied" in capsys.readouterr().out


def test_train_with_references_on_smoke_batch(tmp_path):
    ckpt = tmp_path / "s.pt"
    args = ["--model", "AudioDiT-tiny", "--steps", "2", "--batch", "3", "--clip-seconds", "0.2", "--num-refs", "2"]
    assert train_main([*args, "--ref-seconds", "0.1", "--device", "cpu", "--out", str(ckpt)]) == 0


def test_sound_lookup_cli(library_dir, capsys):
    from scripts.tools.sound_lookup import main

    assert main(["--library", str(library_dir), "--query", "rain on a tin roof", "-k", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    first = next(i for i, line in enumerate(lines) if line.lstrip().startswith("1."))
    assert "rain.wav" in lines[first] and "license: unknown | attribution: unknown" in lines[first + 1]
