"""Genesis wave 231: wav header helpers."""

from __future__ import annotations

from utils.audio.wav_header import pcm16_byte_size, pcm16_duration_sec


def test_wav_header():
    assert pcm16_byte_size(samples=1000, channels=2) == 44 + 4000
    assert abs(pcm16_duration_sec(samples=22050, sr=22050) - 1.0) < 1e-9
