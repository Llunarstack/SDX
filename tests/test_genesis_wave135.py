"""Genesis wave 135: video frame continuity audit."""

from __future__ import annotations

from PIL import Image
from pipelines.video.frame_continuity import audit_sequence, score_pair


def test_continuity_stable_vs_flash():
    a = Image.new("RGB", (32, 32), (10, 10, 10))
    b = Image.new("RGB", (32, 32), (12, 12, 12))
    assert score_pair(a, b) == []
    flash = Image.new("RGB", (32, 32), (220, 220, 220))
    hits = score_pair(a, flash)
    assert any(h.kind == "luma_flash" for h in hits)
    seq = audit_sequence([a, b, flash])
    assert any(h.frame_a == 1 and h.frame_b == 2 for h in seq)
