# Guardian audit: security, checkpoints, licensing, CI

Date: 2026-12-19. This is an engineering audit. It is not a certification.

## Child-safety gate

`scripts/scrape.py` routes posts through `utils/safety/minor_guard.py` before download. The gate documents
that it cannot be disabled. No bypass was added in this pass.

## Checkpoint integrity (updated 2026-12-19)

DiT training previously stored a live `TrainConfig` object and NumPy's RNG tuple (which contains an
`ndarray`). Both force `torch.load(..., weights_only=False)`.

Current behaviour:

- New DiT / Enhanced / demo / readiness checkpoints store `config` as a plain dict. `polyak.pt` uses the same plain dict.
- `rng_state()` stores the NumPy key array as a list of ints.
- `load_checkpoint_file` tries `weights_only=True` (mmap when possible) and falls back to unrestricted
  unpickle only for legacy files that still pickle `TrainConfig` or a NumPy RNG tuple.
- `hydrate_train_config` rebuilds `TrainConfig` from a dict. This is required because
  `get_dit_build_kwargs` uses `getattr`; a raw dict would silently take defaults.
- AudioDiT checkpoints already used `weights_only=True` and atomic writes.

Legacy fallback remains a residual risk for untrusted `.pt` files. Prefer safetensors for weight export
(`python -m scripts.tools ckpt export-safetensors`).

## Remaining `weights_only=False`

The only remaining product `torch.load(..., weights_only=False)` is the legacy compatibility fallback
inside `load_checkpoint_file` in `utils/modeling/checkpoints.py`. New DiT checkpoints load with
`weights_only=True`. Reference adapter and init-latent loads on the sample path use `weights_only=True`.
Scratch probes under `docs/v15/_work/` are excluded from ruff and are not product code.

## Atomic writes

`atomic_torch_save` writes `<path>.tmp`, fsyncs, then `os.replace`. `train.py`, AudioDiT, EnhancedDiT,
ViT quality, and the demo converter use it. A crash mid-write keeps the previous file
(`tests/test_training.py::test_atomic_save_keeps_previous_checkpoint_when_write_crashes`).

`atomic_write_text` (fsync + replace) is now used for training `config.train.json` and
`run_manifest.json` (`training/loop.py`), `.sdx` `project.json` (`utils/world/project.py`), and the
`sample.py --write-intent` sidecar. `kv_store.py` uses `atomic_json.py` (replace without fsync).

Other sample post-steps (look, immune scan, optional manifests) still use plain `write_text` or catch
`Exception` and print `skipped`. Genesis post-ops (`apply_after_save` when genesis-related flags are set)
now propagate errors instead of printing `genesis ops skipped`.

## CI and test honesty

`.github/workflows/ci.yml` runs on push to `main`, `master`, and `release/v15`, on all pull requests, and
via `workflow_dispatch`. Gates: ruff 0.17.4 format+lint, a curated basedpyright error-only list, import
smoke, doc links, Rust kernel build+test, and pytest with `-m "not cuda"` (aligned with local AGENTS.md).
`docs/v15/_work` is excluded from ruff so scratch audit scripts cannot fail the product lint gate.

As of 2026-12-19 the local CPU suite reports **2,846 passed, 3 deselected** in ~180 s. Most test *files*
are `tests/test_genesis_wave*.py` (~869). Those tests can pass while a helper stays unreachable from
`train.py` / `sample.py`. Product coverage lives in ~40 non-wave files plus four Genesis harness tests.
See [`module_wiring.json`](../module_wiring.json), [`wave_triage.md`](wave_triage.md), and
[`academy.md`](academy.md). `smoke_imports` succeeding does not prove wiring.

Not implemented in CI: entry-point wiring gate, dedicated `minor_guard` / scrape job, `weights_only` lint,
coverage, Windows runner, or GPU training smoke. No learned capability becomes `validated` from pass count
alone.

## Licensing

The repository `LICENSE` is Apache-2.0. Runtime dependencies in `requirements.txt` were inventoried in
[`../dependencies.md`](../dependencies.md). Third-party model weights, ComfyUI custom nodes, and community
workflow graphs carry their own licences and were not treated as Apache-2.0 by association.

No new dependency was added in this pass.
