"""Genesis wave 595: sample_uniform."""

from __future__ import annotations

from pipelines.video.sample_uniform import sample_uniform


def test_sample_uniform():
    assert sample_uniform(list(range(10)), 3) == [0, 4, 9]
