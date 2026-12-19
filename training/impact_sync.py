"""CPU-only experiment for detecting a desynchronized impact. No production models are modified."""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass, replace
from statistics import median
from time import perf_counter

import numpy as np
import torch
from data.impact_sync import FPS, TICKS, Pairs, families, generate
from torch import nn


@dataclass(frozen=True)
class Experiment:
    data_seed: int
    model_seeds: list[int]
    train_families: int
    test_families: int
    steps: int
    batch_size: int
    learning_rate: float

    def __post_init__(self):
        if not isinstance(self.model_seeds, list) or not 1 <= len(self.model_seeds) <= 5:
            raise ValueError("provide one to five model seeds")
        if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in [self.data_seed, *self.model_seeds]):
            raise ValueError("seeds must be unsigned 32-bit integers")
        if len(set(self.model_seeds)) != len(self.model_seeds):
            raise ValueError("use distinct model seeds")
        if type(self.steps) is not int or not 1 <= self.steps <= 300:
            raise ValueError("expect 1 to 300 optimizer steps")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 128:
            raise ValueError("expect a batch size from 1 to 128")
        if type(self.learning_rate) not in (float, int) or not 0 < self.learning_rate <= 0.1:
            raise ValueError("learning rate must be in (0, 0.1]")


def synchrony_net() -> nn.Sequential:
    """A five-frame receptive field followed by global temporal max pooling. Outputs one logit per pair."""
    return nn.Sequential(
        nn.Conv1d(2, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv1d(8, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveMaxPool1d(1),
        nn.Flatten(),
        nn.Linear(8, 1),
    )


def _trial(
    cfg: Experiment, train: Pairs, test: Pairs, stress: Pairs, seed: int, mask: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, dict]:
    # Reset both the initialization and row sampler for every ablation.
    rng = torch.Generator().manual_seed(seed)
    torch.random.default_generator.manual_seed(seed)
    model = synchrony_net()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    keep = torch.tensor(mask, dtype=torch.float32).view(1, 2, 1)
    x = torch.from_numpy(train.features) * keep
    y = torch.from_numpy(train.aligned).float()
    holdout = torch.from_numpy(test.features) * keep
    bce = nn.BCEWithLogitsLoss()
    start = perf_counter()
    for _ in range(cfg.steps):
        idx = torch.randint(len(x), (cfg.batch_size,), generator=rng)
        opt.zero_grad(set_to_none=True)
        loss = bce(model(x[idx]).flatten(), y[idx])
        loss.backward()
        opt.step()
    elapsed = perf_counter() - start
    model.eval()
    with torch.no_grad():
        prob = model(holdout).flatten().sigmoid().numpy()
        stress_prob = model(torch.from_numpy(stress.features) * keep).flatten().sigmoid().numpy()
        times = []
        for _ in range(5):
            start = perf_counter()
            model(holdout).flatten().sigmoid()
            times.append(perf_counter() - start)
    if not np.isfinite(prob).all() or not np.isfinite(stress_prob).all():
        raise FloatingPointError("non-finite held-out predictions")
    return (
        prob,
        stress_prob,
        {
            "seed": seed,
            "train_seconds": elapsed,
            "test_batch_ms": 1000 * median(times),
            "accuracy": float(np.mean((prob >= 0.5) == test.aligned)),
            "half_frame_accuracy": float(np.mean((stress_prob >= 0.5) == stress.aligned)),
        },
    )


def _summary(prob: np.ndarray, test: Pairs) -> dict:
    """Average over model seeds first. Bootstrap whole families, keeping their four pairs together."""
    pred = prob >= 0.5
    correct = pred == test.aligned
    scores = correct.reshape(len(prob), -1, 4).mean(axis=(0, 2))
    rng = np.random.default_rng(0)
    means = rng.choice(scores, size=(2000, len(scores))).mean(axis=1)
    shifts = np.array([r.offset_ticks * FPS / TICKS for r in test.recipes])
    return {
        "accuracy": float(scores.mean()),
        "family_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "accuracy_by_delay_frames": {f"{k:g}": float(scores[shifts == k].mean()) for k in np.unique(shifts)},
        "missed_shift_rate": float(pred[:, ~test.aligned].mean()),
        "false_alarm_rate": float((~pred[:, test.aligned]).mean()),
        "brier": float(np.square(prob.astype(float) - test.aligned).mean()),
    }


def run(cfg: Experiment) -> dict:
    """Train paired models on one generated split. Preserve the calling process's CPU RNG and thread count."""
    train_rows = families(cfg.train_families, train=True, seed=cfg.data_seed)
    test_rows = families(cfg.test_families, train=False, seed=cfg.data_seed)
    start = perf_counter()
    train, test = generate(train_rows), generate(test_rows)
    stress = generate([replace(r, offset_ticks=TICKS // (2 * FPS)) for r in test_rows])
    preprocessing = perf_counter() - start
    results = {}
    for name in ("frame_match", "ballistic"):
        scores = _summary(getattr(test, name)[None, :], test)
        scores["half_frame"] = _summary(getattr(stress, name)[None, :], stress)
        results[name] = scores
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            for name, mask in (("joint", (1, 1)), ("motion_only", (1, 0)), ("audio_only", (0, 1))):
                trials = [_trial(cfg, train, test, stress, seed, mask) for seed in cfg.model_seeds]
                predictions, stress_predictions, timings = zip(*trials, strict=True)
                scores = _summary(np.stack(predictions), test)
                scores["half_frame"] = _summary(np.stack(stress_predictions), stress)
                results[name] = {**scores, "trials": list(timings)}
    finally:
        torch.set_num_threads(threads)
    return {
        "schema": "sdx.impact-sync.v1",
        "config": asdict(cfg),
        "runtime": {
            "device": "cpu",
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "preprocessing_seconds": preprocessing,
        },
        "recipes": {"train": [asdict(r) for r in train_rows], "test": [asdict(r) for r in test_rows]},
        "results": results,
    }
