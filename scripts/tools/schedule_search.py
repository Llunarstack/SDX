"""Search cosine-schedule offsets with Optuna and Nevergrad. No model training."""

from __future__ import annotations

import argparse
import json

import numpy as np
from diffusion.schedules import cosine_beta_schedule


def _objective(shift: float, steps: int) -> float:
    betas = np.asarray(cosine_beta_schedule(steps), dtype=np.float64)
    shifted = np.clip(betas + shift, 1e-4, 0.999)
    # Prefer a smooth schedule whose mean beta stays near the IDDPM cosine mean.
    return float(np.mean(np.diff(shifted) ** 2) + (shifted.mean() - betas.mean()) ** 2)


def search(steps: int, trials: int) -> dict:
    report: dict = {"steps": steps, "optuna": None, "nevergrad": None}
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial: optuna.Trial) -> float:
            return _objective(trial.suggest_float("shift", -0.01, 0.01), steps)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=trials)
        report["optuna"] = {"shift": study.best_params["shift"], "value": study.best_value}
    except ImportError:
        report["optuna"] = "not installed"
    try:
        import nevergrad as ng

        opt = ng.optimizers.NGOpt(parametrization=ng.p.Scalar(lower=-0.01, upper=0.01), budget=trials)
        rec = opt.minimize(lambda shift: _objective(float(shift), steps))
        report["nevergrad"] = {"shift": float(rec.value), "value": _objective(float(rec.value), steps)}
    except ImportError:
        report["nevergrad"] = "not installed"
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--trials", type=int, default=8)
    args = p.parse_args(argv)
    print(json.dumps(search(args.steps, max(1, args.trials)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
