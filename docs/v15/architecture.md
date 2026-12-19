# SDX V15 architecture

Logical subsystems map onto existing packages. They are not new top-level trees.

| Logical name | Responsibility | Current home |
|---|---|---|
| Image | DiT train/sample, edit ops | `train.py`, `sample.py`, `models/`, `diffusion/`, `utils/generation/` |
| Audio | STFT DiT, audio helpers | `models/audio_dit.py`, `pipelines/audio/`, `utils/audio/` |
| Motion | Video orchestration and VideoDiT | `pipelines/video/`, `models/video_dit.py` |
| Geometry | Multiview / Blender | `frontier/multiview.py`, `utils/tools/blender_adapter.py` |
| Genesis | WorldIR, `.sdx`, harnesses | `utils/world/`, `pipelines/scene_edit.py`, `pipelines/counterfactual_event.py` |
| Director | Prompt and intent | `utils/prompt/`, `utils/prompt/creative_intent.py` |
| RAG | Reference facts and enrichment | `utils/prompt/rag.py` |
| Synapse | LoRA, regional, ControlNet, reference tokens | `models/lora.py`, `models/conditioning.py`, `utils/generation/regional.py` |
| Flow | Workflow construction | CLI today; typed engine still missing |
| Canvas | Layers, typography, project files | `utils/generation/layers.py`, `typography.py`, `utils/world/project.py` |
| Oracle | Critics and repair | `utils/quality/`, `utils/agentic/quality_loop.py` |
| Academy | Training curricula and data | `training/`, `data/` |
| Velocity | Native kernels and perf | `native/`, optional xFormers |
| Guardian | Safety, checkpoints, CI | `utils/safety/`, `utils/modeling/checkpoints.py`, `.github/workflows/ci.yml` |
| Arena | Evaluation | tests, readiness, future benches |

Shared contracts (IDs, time, stereo audio, `.sdx`) live in [docs/genesis/CONTRACTS.md](../genesis/CONTRACTS.md).

Modalities keep specialised representations: image latents, STFT/audio tokens, video latents, and
3D fields. A shared embedding is not assumed to guarantee cross-modal consistency.

Entry points remain `train.py`, `sample.py`, `inference.py`, and `python -m scripts.tools`.
