"""Local sound library: index a folder of WAVs and look clips up by text, by sound, or both (numpy/scipy only).

Retrieval-augmented AudioDiT (``models.audio_dit`` ``reference=``) borrows timbre, texture and room sound from real
recordings found here. Per clip the index keeps

  * path (relative to the library root), duration, sample rate, channels, file mtime/size;
  * a text field: the sidecar ``<stem>.txt`` caption, or ``<stem>.json`` ``caption``/``text``/``description`` plus
    ``tags``; without a sidecar, the words of the file name;
  * provenance from the JSON sidecar, ``license`` / ``attribution`` / ``source``, recorded as ``"unknown"`` when
    absent (never guessed: the spec requires real provenance before a clip is reused);
  * a cheap acoustic embedding: gain-invariant 40-band log-mel mean and std, plus spectral centroid / flatness / onset
    rate / loudness spread, L2-normalized, so cosine similarity compares timbre and texture.

The index is one JSON file (default ``<root>/.sound_index.json``) rebuilt incrementally: a clip is re-analysed only
when its WAV or sidecar changed (mtime/size). Text search is BM25; :meth:`SoundLibrary.search` mixes both scores.

``SoundSource`` is the protocol an online adapter (Freesound and the like) would implement later; this module makes no
network calls.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from utils.audio.wav import read_wav

ANALYSIS_SR = 16000
INDEX_NAME = ".sound_index.json"
_INDEX_VERSION = 1
_N_FFT, _HOP, _N_MELS = 1024, 256, 40
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-case alphanumeric tokens (``"Rain_on-tin roof2"`` -> ``rain on tin roof2``)."""
    return _TOKEN.findall(text.lower())


@dataclass
class ClipRecord:
    path: str  # relative to the library root, forward slashes
    duration: float
    sample_rate: int
    channels: int
    text: str
    tags: list[str] = field(default_factory=list)
    license: str = "unknown"
    attribution: str = "unknown"
    source: str = "unknown"
    stamp: str = ""  # "<wav mtime>:<size>|<sidecar mtime>": change detection for incremental rebuilds
    embedding: list[float] = field(default_factory=list)

    @property
    def stem(self) -> str:
        return Path(self.path).stem


@dataclass
class Hit:
    record: ClipRecord
    score: float
    text_score: float = 0.0
    audio_score: float = 0.0


class SoundSource(Protocol):
    """Anything that returns ranked clips for a text and/or audio query (local library now, online adapters later)."""

    def search(
        self,
        query_text: str | None = None,
        query_audio: np.ndarray | str | Path | None = None,
        k: int = 5,
    ) -> list[Hit]: ...


# --- acoustic embedding --------------------------------------------------------------------------------------------


def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    def mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    edges = 700.0 * (10 ** (np.linspace(mel(30.0), mel(sr / 2), n_mels + 2) / 2595.0) - 1.0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))


_MEL = _mel_filterbank(ANALYSIS_SR, _N_FFT, _N_MELS)


def embed_audio(wav: np.ndarray, sample_rate: int = ANALYSIS_SR) -> np.ndarray:
    """``(C, N)`` or ``(N,)`` audio -> L2-normalized ``(2 * 40 + 5,)`` float32 timbre/texture vector."""
    x = np.asarray(wav, dtype=np.float64)
    x = x.mean(axis=0) if x.ndim == 2 else x
    if int(sample_rate) != ANALYSIS_SR:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sample_rate), ANALYSIS_SR)
        x = resample_poly(x, ANALYSIS_SR // g, int(sample_rate) // g)
    if x.size < _N_FFT:
        x = np.pad(x, (0, _N_FFT - x.size))
    frames = np.lib.stride_tricks.sliding_window_view(x, _N_FFT)[::_HOP] * np.hanning(_N_FFT)
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2 + 1e-12  # (T, F)
    logmel = np.log10(power @ _MEL.T + 1e-10)  # (T, 40)
    logmel = np.maximum(logmel, logmel.max() - 6.0)  # 60 dB below the peak is inaudible: ignore floor differences
    mean, std = logmel.mean(0), logmel.std(0)
    freqs = np.fft.rfftfreq(_N_FFT, 1.0 / ANALYSIS_SR)
    centroid = (power * freqs).sum(1) / power.sum(1) / (ANALYSIS_SR / 2)
    flatness = np.exp(np.log(power).mean(1)) / power.mean(1)
    flux = np.maximum(0.0, np.diff(np.log(power), axis=0)).mean(1)
    onsets = int(
        ((flux[1:-1] > flux[:-2]) & (flux[1:-1] >= flux[2:]) & (flux[1:-1] > flux.mean() + 2 * flux.std())).sum()
    )
    onset_rate = onsets / max(x.size / ANALYSIS_SR, 1e-3)
    loud = 10 * np.log10(power.sum(1))
    vec = np.concatenate(
        [
            mean - mean.mean(),  # spectral shape, independent of gain
            std,
            [centroid.mean() * 4, centroid.std() * 4, flatness.mean() * 4, min(onset_rate, 20.0) / 5, loud.std() / 10],
        ]
    )
    return (vec / max(np.linalg.norm(vec), 1e-12)).astype(np.float32)


# --- sidecars ------------------------------------------------------------------------------------------------------


def _sidecar(wav_path: Path) -> tuple[dict, float]:
    """Metadata from ``<stem>.json`` (preferred) or ``<stem>.txt``, and the sidecar's mtime (0 when none)."""
    js, txt = wav_path.with_suffix(".json"), wav_path.with_suffix(".txt")
    if js.is_file():
        try:
            meta = json.loads(js.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        return (meta if isinstance(meta, dict) else {}), js.stat().st_mtime
    if txt.is_file():
        return {"caption": txt.read_text(encoding="utf-8", errors="replace").strip()}, txt.stat().st_mtime
    return {}, 0.0


def _provenance(meta: dict, key: str) -> str:
    value = meta.get(key)
    return str(value).strip() if value not in (None, "") else "unknown"


# --- library -------------------------------------------------------------------------------------------------------


class SoundLibrary:
    """In-memory index of a WAV folder; build with :meth:`build`, query with ``search*``."""

    def __init__(self, root: str | Path, records: list[ClipRecord], index_path: str | Path | None = None) -> None:
        self.root = Path(root)
        self.index_path = Path(index_path) if index_path else self.root / INDEX_NAME
        self.records = records
        self._emb = np.array([r.embedding for r in records], dtype=np.float32).reshape(len(records), -1)
        self._docs = [tokenize(f"{r.text} {' '.join(r.tags)}") for r in records]
        self._df = Counter(t for d in self._docs for t in set(d))
        self._avg_len = float(np.mean([len(d) for d in self._docs])) if self._docs else 0.0
        self._by_path = {r.path: i for i, r in enumerate(records)}

    def __len__(self) -> int:
        return len(self.records)

    @classmethod
    def load(cls, index_path: str | Path) -> SoundLibrary:
        data = json.loads(Path(index_path).read_text(encoding="utf-8"))
        return cls(data["root"], [ClipRecord(**r) for r in data["clips"]], index_path)

    def save(self) -> Path:
        data = {"version": _INDEX_VERSION, "analysis_sr": ANALYSIS_SR, "root": str(self.root)}
        data["clips"] = [asdict(r) for r in self.records]
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(data), encoding="utf-8")
        return self.index_path

    @classmethod
    def build(cls, root: str | Path, index_path: str | Path | None = None, *, save: bool = True) -> SoundLibrary:
        """Index every ``*.wav`` under ``root``, reusing entries of an existing index whose files did not change."""
        root = Path(root)
        index_path = Path(index_path) if index_path else root / INDEX_NAME
        old: dict[str, ClipRecord] = {}
        if index_path.is_file():
            try:
                old = {r.path: r for r in cls.load(index_path).records}
            except (OSError, ValueError, KeyError, TypeError):
                old = {}
        records = []
        for wav_path in sorted(root.rglob("*.wav")):
            rel = wav_path.relative_to(root).as_posix()
            meta, side_mtime = _sidecar(wav_path)
            st = wav_path.stat()
            stamp = f"{st.st_mtime}:{st.st_size}|{side_mtime}"
            if rel in old and old[rel].stamp == stamp:
                records.append(old[rel])
                continue
            from scipy.io import wavfile

            sr, data = wavfile.read(str(wav_path), mmap=True)
            channels = 1 if data.ndim == 1 else int(data.shape[1])
            text = str(meta.get("caption") or meta.get("text") or meta.get("description") or "").strip()
            tags = [str(t) for t in meta.get("tags", [])] if isinstance(meta.get("tags", []), list) else []
            records.append(
                ClipRecord(
                    path=rel,
                    duration=data.shape[0] / float(sr),
                    sample_rate=int(sr),
                    channels=channels,
                    text=text or " ".join(tokenize(wav_path.stem)),
                    tags=tags,
                    license=_provenance(meta, "license"),
                    attribution=_provenance(meta, "attribution"),
                    source=_provenance(meta, "source"),
                    stamp=stamp,
                    embedding=[round(float(v), 6) for v in embed_audio(read_wav(wav_path, ANALYSIS_SR, 1))],
                )
            )
        lib = cls(root, records, index_path)
        if save:
            lib.save()
        return lib

    def abspath(self, record: ClipRecord) -> Path:
        return self.root / record.path

    # --- scoring ---------------------------------------------------------------------------------------------------

    def _bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n = len(self._docs)
        scores = np.zeros(n)
        for term in set(tokenize(query)):
            df = self._df.get(term, 0)
            if not df:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for i, doc in enumerate(self._docs):
                tf = doc.count(term)
                if tf:
                    scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / max(self._avg_len, 1e-9)))
        return scores

    def _cosine(self, query_audio: np.ndarray | str | Path, sample_rate: int | None) -> np.ndarray:
        if isinstance(query_audio, (str, Path)):
            emb = embed_audio(read_wav(query_audio, ANALYSIS_SR, 1))
        elif np.asarray(query_audio).ndim == 1 and np.asarray(query_audio).size == self._emb.shape[1]:
            emb = np.asarray(query_audio, dtype=np.float32)  # already an embedding
        else:
            emb = embed_audio(query_audio, sample_rate or ANALYSIS_SR)
        return self._emb @ emb if len(self) else np.zeros(0)

    def _rank(self, scores: np.ndarray, k: int, exclude, parts: tuple[np.ndarray, np.ndarray]) -> list[Hit]:
        order = np.argsort(-scores, kind="stable")
        hits = []
        for i in order:
            rec = self.records[int(i)]
            if exclude is not None and exclude(rec):
                continue
            hits.append(Hit(rec, float(scores[i]), float(parts[0][i]), float(parts[1][i])))
            if len(hits) >= int(k):
                break
        return hits

    def search_text(self, query: str, k: int = 5, exclude: Callable[[ClipRecord], bool] | None = None) -> list[Hit]:
        """BM25 over captions + tags (+ file-name words); clips sharing no query term are left out."""
        s = self._bm25(query)
        hits = self._rank(s, k, exclude, (s, np.zeros_like(s)))
        return [h for h in hits if h.score > 0]

    def search_audio(
        self,
        query: np.ndarray | str | Path,
        k: int = 5,
        *,
        sample_rate: int | None = None,
        exclude: Callable[[ClipRecord], bool] | None = None,
    ) -> list[Hit]:
        """Cosine similarity of acoustic embeddings to a WAV path, an ``(C, N)`` array (with ``sample_rate``) or an
        embedding."""
        s = self._cosine(query, sample_rate)
        return self._rank(s, k, exclude, (np.zeros_like(s), s))

    def search(
        self,
        query_text: str | None = None,
        query_audio: np.ndarray | str | Path | None = None,
        k: int = 5,
        *,
        text_weight: float = 0.5,
        sample_rate: int | None = None,
        exclude: Callable[[ClipRecord], bool] | None = None,
    ) -> list[Hit]:
        """``text_weight * bm25 / max(bm25) + (1 - text_weight) * (cos + 1) / 2`` when both queries are given."""
        if not len(self):
            return []
        if query_audio is None:
            return self.search_text(query_text or "", k, exclude)
        if not query_text:
            return self.search_audio(query_audio, k, sample_rate=sample_rate, exclude=exclude)
        t = self._bm25(query_text)
        a = self._cosine(query_audio, sample_rate)
        mixed = float(text_weight) * t / max(float(t.max()), 1e-9) + (1.0 - float(text_weight)) * (a + 1.0) / 2.0
        return self._rank(mixed, k, exclude, (t, a))

    def neighbours(self, path: str, k: int) -> list[Hit]:
        """Top-``k`` references for training clip ``path`` (relative), by its own text + embedding, never itself nor a
        clip with the same stem or the same known ``source`` (a copy or another cut of one recording would let the
        model copy its target through the reference)."""
        rec = self.records[self._by_path[path]]

        def exclude(other: ClipRecord) -> bool:
            same_source = rec.source != "unknown" and other.source == rec.source
            return other.path == rec.path or other.stem == rec.stem or same_source

        return self.search(rec.text, np.asarray(rec.embedding, dtype=np.float32), k, exclude=exclude)

    def references_for(self, wav_path: str | Path, k: int) -> list[Hit]:
        """:meth:`neighbours` for a clip on disk: by index entry when it lives in this library, else by its sidecar
        text (or file-name words) and its sound, with the same exclusions (same path, stem or known source)."""
        wav_path = Path(wav_path)
        try:
            rel = wav_path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            rel = None
        if rel in self._by_path:
            return self.neighbours(rel, k)
        meta, _ = _sidecar(wav_path)
        text = str(meta.get("caption") or meta.get("text") or meta.get("description") or "") or wav_path.stem
        source = _provenance(meta, "source")

        def exclude(other: ClipRecord) -> bool:
            same_source = source != "unknown" and other.source == source
            return other.stem == wav_path.stem or same_source

        return self.search(" ".join(tokenize(text)), wav_path, k, exclude=exclude)
