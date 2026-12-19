"""Genesis wave 137: genesis audio-smoke CLI."""

from __future__ import annotations

from scripts.tools.genesis import main


def test_audio_smoke_cli(capsys):
    code = main(["audio-smoke", "--steps", "1"])
    assert code == 0
    out = capsys.readouterr().out
    assert "scaffold-ok" in out
