"""Genesis wave 510: camera_tokens."""

from __future__ import annotations

from utils.prompt.camera_tokens import camera_tokens


def test_camera_tokens():
    assert "telephoto" in camera_tokens("tele")
    assert "f/1.8" in camera_tokens("normal", aperture="f/1.8")
