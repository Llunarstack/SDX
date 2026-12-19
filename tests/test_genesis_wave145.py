"""Genesis wave 145: DNA validate."""

from __future__ import annotations

from utils.prompt.dna_validate import validate_dna_bundle, validate_style_dna


def test_validate_style_and_bundle():
    assert validate_style_dna({}) == ["missing:palette", "missing:contrast", "missing:version"]
    ok = {"palette": [[1, 2, 3]], "contrast": 0.5, "version": 1}
    assert validate_style_dna(ok) == []
    assert "missing:version" in validate_dna_bundle({"style": ok})
    assert validate_dna_bundle({"style": ok, "version": 1}) == []
