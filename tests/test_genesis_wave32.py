"""Genesis wave 32: film dna apply path + split tone."""

from __future__ import annotations

from PIL import Image
from utils.generation.split_tone import split_tone
from utils.prompt.film_dna import FilmDNA, apply_film_dna


def test_film_apply_and_split():
    img = Image.new("RGB", (32, 32), (120, 120, 120))
    dna = FilmDNA(grain=0.4, contrast=1.2, temperature=0.3, vignette=0.25)
    out = apply_film_dna(img, dna, strength=0.7)
    assert out.size == img.size
    toned = split_tone(img, strength=0.5)
    assert toned.size == img.size
