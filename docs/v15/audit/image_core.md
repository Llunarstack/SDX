# Image core audit

Date: 2026-12-19. Reconciled against the current tree the same day.

## Product path

`train.py` trains a text-conditioned DiT with VP diffusion, rectified flow, or masked MDM.
`sample.py` loads a DiT-Text checkpoint, encodes the prompt (T5, optionally triple/penta CLIP fusion),
and runs the sampler in `utils/generation/sample_*.py`.

No SDX checkpoint ships. Tiny CPU fixtures in `tests/test_e2e.py` and `tests/test_alpha.py` prove the
path runs. They do not measure aesthetic quality.

## Sampling features that are actually on the CLI

The sample parser exposes CFG, solvers, regional layouts, ControlNet-style controls, reference images,
PromptStack / Blueprint, optional creative RAG, quality defaults, genesis post-ops, and Comfy workflow
export. Reachability from `sample.py` covers 48 of 429 `utils.generation` modules. The rest are helpers.

## Training reliability already present

- Readiness gate before long runs (`training/readiness.py`).
- Resumable optimizer, scaler, step, data position, and RNG (`training/loop.py` `trainer_state`).
- Non-finite loss/grad guard.
- Atomic last-checkpoint writes.

Checkpoint config/RNG serialization was hardened on 2026-12-19 so new files load with
`weights_only=True` (see [guardian.md](guardian.md)).

## Known gaps versus the V15 image directive

Object counting, attribute binding, typography, and regional control have partial tooling. They are
not measured on a trained SDX model. Native transparency, HDR, cubemaps, and vector output are not
product paths. Editing (inpaint/outpaint/object replace) is incomplete without trained edit weights.

## Sampler defects fixed in the current tree (2026-12-19)

These were open in the read-only image-core audit. They are fixed now; they are not open bugs.

- Default `ays` / `ays_dit` honors the requested step count, including 50. `build_inference_timesteps`
  returns 50 unique strictly descending indices from 999 to 0.
- The `ddim` index schedule starts at `T-1` (999 for `T=1000`) and ends at 0.
- `regional_cfg_forward` forwards each batch item with its own latent and global embedding.
  `tests/test_sample.py::test_regional_cfg_keeps_each_batch_item` covers a 2-item batch.
- Dual-stage layout and `sample_one_image_pil` read the model latent channel count
  (`m.latent_channels` / `model.in_channels`). Training preview samples in `training/loop.py` use
  `cfg.latent_channels`.
- `--control-image` on a checkpoint without a control encoder warns and skips the control tensors.
- RAE-to-DiT mapping uses `rae_latent_needs_bridge`. A 4-channel RAE feeding a 16-channel DiT goes
  through `RAELatentBridge`. When RAE and DiT widths are equal, the previous skip is kept because the
  two spaces cannot be told apart by channel count.
- Checkpoint load rebuilds the RAE bridge from `to_dit.weight` (DiT width is `shape[0]`).
- `inference.py --verify` allocates a dummy latent with the model channel count.
- An unknown checkpoint `model_name` raises instead of silently building `DiT-XL/2-Text`.
- `resolve_model_path` uses a `pretrained/` folder only when it holds weight files. This checkout's
  `pretrained/T5-XXL` and `pretrained/REPA-E-FLUX-VAE` have no weight files, so the default load paths
  are `google/t5-v1_1-xxl` and `REPA-E/e2e-flux-vae`. Those weights are still not present locally.

These are infrastructure fixes. They do not make learned image quality `validated`.

## Remaining after this reconcile

### Hires / Restart now follow the run's VP timestep schedule

`Sampler.resolve_from` passes the run trajectory instead of forcing `scheduler="euler"`.
`sample_loop` resume calls `set_timesteps_from(..., timestep_schedule=...)`, which clips the
requested schedule to `t_start` and keeps a strictly descending grid ending at 0.
`tests/test_sampling.py::TestAysSchedules::test_resume_clips_ays_dit_instead_of_a_linear_grid`
checks that a 6-step resume from `t=200` is not the old linear grid.

Flow refine passes keep `--flow-schedule`; they never used the VP `scheduler` argument.

Status of hires/restart: `unvalidated` on a trained checkpoint. The schedule wiring is tested on CPU.

### EnhancedDiT is not a text-train / text-sample model

`EnhancedDiT-*` is still registered in `DiT_models_text` (`models/__init__.py`). The net is
class-conditional (`forward(..., y)`). `get_dit_build_kwargs` still emits `text_dim` and other
DiT-Text kwargs that `EnhancedDiT.__init__` rejects.

`train.py` now raises before the readiness gate and before CUDA setup:

```
EnhancedDiT-XL/2 is an EnhancedDiT model and cannot be trained with train.py (DiT-Text / T5 path).
Use: python -m scripts.tools enhanced train --config cfg.json
```

`sample.py` already rejected EnhancedDiT checkpoints and pointed at
`python -m scripts.tools enhanced sample`. Text conditioning was not added.

Status of `enhanced_dit`: `experimental` on `scripts.tools enhanced`. The text train/sample path
rejects the name. Learned EnhancedDiT quality is `needs-weights`.

### Other leftovers (not changed)

- `learn_sigma=True` remains the DiT default. Training and sampling still slice the first `C`
  channels. Defaults were left alone.
- `load_sampler_checkpoint` still logs `rae_channels=… -> 4` even when the loaded bridge maps onto a
  wider DiT. The bridge itself uses `to_dit.weight`.

## Status

Training and sampling infrastructure: `unvalidated`. Learned image quality: `needs-weights`.
No learned capability is `validated`.
