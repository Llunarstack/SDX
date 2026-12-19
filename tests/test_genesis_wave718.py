"""Genesis wave 718: camera_move_tokens."""

from __future__ import annotations

from utils.prompt.camera_move_tokens import camera_move_tokens


def test_camera_move_tokens():
    assert "dolly" in camera_move_tokens("dolly-in")
