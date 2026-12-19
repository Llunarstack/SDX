# Modalities audit: audio, video, 3D, Genesis

Date: 2026-12-19. No trained audio, video, or 3D checkpoint ships in this tree.

Reconciled against the working tree after the multimodal/Genesis audit. Status labels stay honest: no learned
capability is `validated`.

## Audio

- `models/audio_dit.py` + `pipelines/audio/audio_dit.py`: STFT flow-matching DiT, untrained.
- Representation is uncompressed complex STFT tokens. Frontier music systems compress to a latent first
  (see [frontier_audio_3d.md](../research/frontier_audio_3d.md)). Scaling to song length needs a codec
  or VAE before more DiT width.
- Checkpoints: `weights_only=True`, atomic save. `load_audio_dit` returns the saved training `args`, including
  `frame_noise`, so `--keep-wav` can warn only when the checkpoint was trained without frame noise.
- Genesis `audio-smoke` still calls the untrained scaffold (`models.audio_dit_scaffold` via
  `training.audio_dit_hooks.smoke_train`). The scaffold module is kept. Its checkpoint loader
  (`training.audio_checkpoint.load_audio_dit`) already uses `weights_only=True`; the payload is tensors plus
  plain metadata, so no unrestricted unpickle remains on that path.
- Stereo contract: channels-first `(2, n)` per [CONTRACTS.md](../../genesis/CONTRACTS.md).
  `scene.mix()` / `clip.mix()` return `(2, n)`. Wired writers (`genesis scene-edit` and
  `genesis counterfactual-event`) transpose with `.T` before `pipelines.video.controls._write_wav`, which
  expects `(n, 2)` PCM frames. That split is documented and is not a bug on the wired path.
- Most of `utils/audio/` is unreachable helper math (282 / 286 modules).

Status: `needs-weights` for generation quality; trainer/sampler infrastructure is `unvalidated`. Scaffold
smoke (`audio-smoke`) is `experimental` / untrained.

## Video

- Orchestration lives in `pipelines/video/` (scene, studio, continuity helpers). Many of those modules
  are unreachable from entry points (196 / 208).
- `models/video_dit.py` v2: SDPA, QK-norm, temporal RoPE, checkpointing. Untrained.
- Neural sample/train CLIs exist and have tests that do not require a production checkpoint.
- `studio.py` `RenderEngine.NEURAL` sets `edit.neural_engine`. `process_segment` now calls
  `neural_sample.run_neural_segment` when that flag is set **and** `--ckpt` is a VideoDiT file. With no
  checkpoint it keeps retrieve/stitch and prints `neural video needs --ckpt`. Random-init sampling is not
  used as a silent stand-in for a trained model. No production VideoDiT or VAE weights ship here, so decoded
  neural frames still need a checkpoint (and a local VAE for a real decode; otherwise the sampler's
  latent-preview path). Generate-video `--ckpt` is still documented as the image img2img checkpoint; a
  neural run needs a VideoDiT file on that flag.

Status: `needs-weights` for neural video; deterministic helpers that tests import are not a filmmaking
product. The neural flag is wired (`unvalidated` until a trained VideoDiT checkpoint is measured).

## 3D

- `frontier/multiview.py`: research tri-plane / multiview fits and exports.
- `utils/tools/blender_adapter.py`: blocked when Blender is absent; synthetic fallback.
- No production mesh repair, UV, PBR, rig, or glTF pipeline is wired as a product.

Status: `experimental` / `partial`.

## Genesis

- WorldIR, transactions, timeline, `.sdx` v0: implemented contracts, not a learned world model.
- `pipelines/scene_edit.py` and `pipelines/counterfactual_event.py`: deterministic harnesses.
- `pipelines/genesis_lab.py`: toy entity-token vs caption experiment. Results section of
  [GENESIS_POC.md](../../genesis/GENESIS_POC.md) still says the run has not been recorded.
- `tests/test_genesis_lab.py` now exists: CPU tests of `verdict` and ground-truth / empty-floor `score`.
  The GPU lab experiment was not run.

Status: contracts `unvalidated` as product infrastructure; learned world model `missing`. Lab verdict/metrics
CPU tests do not make the experiment `validated`.

## Reconciliation notes (2026-12-19)

Already true before this pass (earlier audit claims stale if they said otherwise):

- `utils/world/project.py` `save_project` writes `project.json` via `atomic_write_text`.
- `sample_run.py` genesis post-ops call `apply_after_save` without swallowing the error.
- Product `load_audio_dit` returns training `args`.
- `docs/v15/module_wiring.json` and this file exist.

Confirmed still true, then fixed or documented:

1. `neural_engine` was stored and never invoked `run_neural_segment`. Wired in `segment_processor.py`.
2. `tests/test_genesis_lab.py` was missing. Added CPU verdict/metrics tests.
3. Scaffold audio stack remains; loader already `weights_only=True`.
4. WAV layouts differ by design; wired CLIs transpose. No contract bug on that path.

Blocked: trained image/audio/video checkpoints, GPU Genesis lab run, helper-module deletion.
