"""Genesis wave 155: waveform folder dataset."""

from __future__ import annotations

from training.audio_dataset import WaveformFolder


def test_waveform_folder_synthetic():
    ds = WaveformFolder(synthetic=3, length=1024)
    assert len(ds) == 3
    batches = list(ds.batches(size=2))
    assert len(batches) == 2
    tb = list(ds.torch_batches(size=2, freq=32, time=32))
    assert tb[0].spec.shape[0] == 2
