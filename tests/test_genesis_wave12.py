"""Genesis wave 12: material/film DNA, storyboard bridge, face lock."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pipelines.video.shot_list import plan_shot_list
from pipelines.video.storyboard_bridge import shots_to_timeline
from utils.generation.face_lock import FaceBox, crop_face, face_histogram_signature, signature_distance
from utils.prompt.film_dna import apply_film_dna, extract_film_dna, save_film_dna
from utils.prompt.material_dna import extract_material_dna, save_material_dna


def test_material_and_film_dna(tmp_path: Path):
    img = Image.new("RGB", (64, 48), (180, 120, 80))
    mat = extract_material_dna(img)
    assert 0.0 <= mat.roughness <= 1.0
    p = save_material_dna(mat, tmp_path / "m.sdxmat")
    assert p.is_file()
    film = extract_film_dna(img)
    assert film.aspect > 1.0
    out = apply_film_dna(img, film, strength=0.4)
    assert out.size == img.size
    save_film_dna(film, tmp_path / "f.sdxfilm")


def test_storyboard_bridge_and_face():
    sl = plan_shot_list("a quiet farewell at the station")
    tl, report = shots_to_timeline(sl)
    assert report.events_added == len(sl.shots)
    assert len(tl.events) == len(sl.shots)
    assert float(tl.at(tl.events[-1].id)) > 0
    img = Image.new("RGB", (80, 80), (200, 160, 140))
    img.paste((40, 30, 20), (20, 20, 50, 50))
    box = FaceBox(20, 20, 50, 50, identity="hero")
    crop = crop_face(img, box, size=32)
    assert crop.size == (32, 32)
    sig = face_histogram_signature(img, box)
    assert abs(sum(sig) - 1.0) < 1e-5
    assert signature_distance(sig, sig) == 0.0
