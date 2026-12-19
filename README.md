<h1 align="center">SDX</h1>

<p align="center">
  <b>Stable Diffusion Transformer eXtended</b><br/>
  An open studio for training, directing, and measuring your own image, video, and audio models.
</p>

<p align="center">
  <a href="https://github.com/Llunarstack/SDX/actions/workflows/ci.yml"><img src="https://github.com/Llunarstack/SDX/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://github.com/Llunarstack/SDX/releases/tag/v15.0.0"><img src="https://img.shields.io/badge/release-v15.0.0-0ea5e9?style=flat-square" alt="Release v15.0.0"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.x"/></a>
  <a href="native/README.md"><img src="https://img.shields.io/badge/native-optional-B7410E?style=flat-square" alt="Optional native backends"/></a>
  <img src="https://img.shields.io/badge/CPU%20suite-2878%20tests-22c55e?style=flat-square" alt="2878 CPU tests"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-22c55e?style=flat-square" alt="Apache 2.0"/></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#the-model">The model</a> ·
  <a href="#from-v01-to-v15">History</a> ·
  <a href="#whats-new-in-v15">What's new</a> ·
  <a href="#architecture-and-pipeline">Architecture</a> ·
  <a href="#train-with-confidence">Training</a> ·
  <a href="#documentation">Docs</a>
</p>

> [!TIP]
> **v15.0.0 is the current source release.** It adds the Genesis world layer, VideoDiT and AudioDiT training paths,
> optional Windows-native backends, and a capability vocabulary that says what is actually wired.
> [What's new](#whats-new-in-v15) · [Release notes](docs/CHANGELOG.md#sdx-v1500--genesis-spine-native-backends--honest-status) · [GitHub release](https://github.com/Llunarstack/SDX/releases/tag/v15.0.0)

---

## What is SDX?

**SDX is the framework that trains your generative model.** You bring images and captions. SDX owns the Diffusion
Transformer, the sampler, layout control, the critics, and the tools that inspect a run. The checkpoint that comes
out is yours.

```
your images + captions ──► train.py ──► your checkpoint ──► sample.py / video / audio
        ▲                     │ readiness gate                    │ critics · genesis · natural look
        └──── feedback · preference training ◄────────── bench ablate ◄─────────────────────────────┘
```

| | |
|---|---|
| **Train** | Flow matching or VP diffusion, LoRA / DoRA, DPO and GRPO, atomic checkpoints, and a readiness gate before a long run. |
| **Generate** | PromptStack, Style Genome, adaptive CFG, solvers, regional layouts, typography layers, and the natural-look pass. |
| **Direct** | Genesis contracts for objects, layers, `.sdx` projects, and creative intent. Video and audio pipelines share those contracts where they apply. |
| **Measure** | Dataset audit, critics, `bench ablate`, and a CPU suite of 2,878 tests. |
| **Extend** | Optional Triton, C, C++, CUDA, Rust, Go, Zig, HLSL, Slang, Julia, Fortran, and C# paths. Each one falls back when its toolchain is missing. |

SDX started on 13 March 2026 as a text-to-image training loop. It is now a multi-modal studio: still images, a scene-directed video pipeline, neural VideoDiT, STFT AudioDiT, and research code for 3D.

---

## What this is not

These boundaries are part of the release.

- SDX ships the source, the trainers, and the samplers. A trained SDX aesthetics checkpoint is something you produce, or a compatible file you bring.
- Quality comparisons with Midjourney, FLUX, Recraft, or any other system wait on a recorded bake-off. None is published here.
- Core train, sample, and the test suite run from `requirements.txt`. Optional languages and libraries stay optional.
- The stack targets native Windows and Linux cloud training. `runpod/` holds the cloud path.
- Learned image, video, and audio quality stays unmeasured until a checkpoint exists. Wiring and tests prove the code path.

---

## The model

The model SDX trains is a family of Diffusion Transformers. Image, video, and audio share the same habits: latent or spectral tokens, text conditioning, flow or diffusion time, and checkpoints you can resume.

| Family | What it learns | Presets in the tree | Status in v15 |
|---|---|---|---|
| **Image DiT** | Text-to-image latents | `DiT-S/2-Text` through `DiT-XL/2-Text`, `DiT-P`, `DiT-Supreme`, EnhancedDiT, HybridDiT, SuperiorViT | Trainable. No SDX checkpoint ships. |
| **VideoDiT** | Factorized space-then-time video latents | `VideoDiT-XS/2`, `S/2`, `B/2` | Trainable and untrained. |
| **PermanentVideoDiT** | VideoDiT plus slot memory for object permanence | `XS/2`, `S/2`, `B/2` | Trainable and untrained. |
| **AudioDiT** | Text-conditioned flow over the complex STFT, decoded with `istft` | `AudioDiT-tiny`, `AudioDiT-S` | Trainable and untrained. |
| **3D research** | Multiview / tri-plane experiments in `frontier/multiview.py` | Research path | Experimental. |

Image training lives in `train.py`. Video and audio have their own trainers:

```bash
python train.py --data-path my_dataset/ --results-dir results/ --flow-matching-training --model DiT-XL/2-Text
python -m scripts.tools trainers video --latents-dir latents/ --out results/video_dit/best.pt
python -m scripts.tools trainers audio --data-dir data/audio --out results/audio_dit/last.pt --steps 20000
```

`python demo.py` is a pipeline check. It can download the public class-conditional `facebookresearch/DiT` ImageNet checkpoint and run `sample.py`. That file is a third-party demo weight. The text-to-image model SDX is built to train is the checkpoint you save from your own data.

Text conditioning defaults to a T5-family encoder, with CLIP fusion available. Frozen encoders and the VAE sit beside the DiT you train. The recommended local stack, and the hub ids it honors, are listed in [docs/MODEL_STACK.md](docs/MODEL_STACK.md).

---

## From v0.1 to v15

SDX has been a source project from the first tag. Each release added a layer the next one still uses.

| When | Release | What landed |
|---|---|---|
| March 2026 | **v0.1** | Baseline DiT train and sample on your own data. |
| April 2026 | **v0.2** | Flow matching, preference training (DPO), and distillation. |
| April 2026 | **v3** | Hard-case detection, benchmarks, and seed-robust evaluation. |
| May 2026 | **v8** | Style Genome and the unified prompt pipeline. |
| June 2026 | **v11** | Regional box layout and the `frontier/` research layer. |
| June 2026 | **v12** | AI film studio: scene JSON in, directed multi-shot video out. |
| September 2026 | **v13** | VIDEOMAX consistency tools, RSI feedback into DPO, Invention Lab. |
| November 2026 | **v14** | Natural-look pass, 100 opt-in techniques, Rust image kernels, training-readiness gate. |
| December 2026 | **v15** | Genesis spine, VideoDiT and AudioDiT paths, optional native backends, honest capability status. |

v14 is still in the tree: `--natural`, `--ideas`, the readiness gate, and the Rust kernels. v15 builds the world layer and the newer model families on top of that studio.

Full notes, oldest through newest: [docs/CHANGELOG.md](docs/CHANGELOG.md).

---

## What's new in v15

| | What you get | Try it |
|---|---|---|
| **Genesis spine** | World objects, layers, `.sdx` projects, typography, and creative-intent graphs. | `python -m scripts.tools genesis --help` |
| **Creative intent** | A versioned intent graph written beside a sample and consumed as prompt text. | `sample.py --write-intent` |
| **VideoDiT v2** | SDPA attention with QK-norm, temporal RoPE, checkpointing, and a permanence variant. | `python -m scripts.tools trainers video` |
| **AudioDiT** | Flow matching on invertible STFT tokens, with Euler or Heun sampling and interval CFG. | `python -m scripts.tools trainers audio` |
| **Triton kernels** | RMSNorm, LayerNorm, SiLU, GELU, rotate-half RoPE, and VP `q_sample`, with Torch fallback. | CUDA train and sample path |
| **Native backends** | C, C++23, CUDA, Rust, Go, Zig, HLSL, Slang, Julia, Fortran, and C#. | `python -m scripts.tools genesis backends` |
| **Optional libraries** | Hashing, manifests, audio I/O, fonts, geometry, and storage helpers. | `pip install -r requirements-perf.txt` |
| **Honest status** | Capability labels in `docs/v15/`. Learned quality stays unmeasured without a checkpoint. | [docs/v15/README.md](docs/v15/README.md) |

The Genesis tools also cover scene edit, counterfactual events, caption genomes, hard-example ranking, and optional latent copies:

```bash
python -m scripts.tools genesis scene-edit --out out/scene_edit
python -m scripts.tools genesis genome path/to/manifest.jsonl
python -m scripts.tools genesis latent-store latents/sample.npy --out out/store
```

---

## Architecture and pipeline

```mermaid
flowchart LR
  data["Images, captions, clips, audio"] --> train["train.py and modality trainers"]
  train --> ckpt["Your checkpoint"]
  ckpt --> sample["sample.py, video, audio"]
  sample --> direct["Genesis, layout, typography"]
  direct --> measure["Critics, natural look, bench"]
  measure --> train
```

| Stage | Code | What happens |
|---|---|---|
| Data | `data/` | JSONL manifests become tensors. Audio audit and optional genome tools inspect the set first. |
| Model | `models/` | Image DiT variants, VideoDiT, PermanentVideoDiT, AudioDiT. |
| Objective | `diffusion/` | VP schedules, flow matching, and the samplers. |
| Train | `train.py`, `training/` | Readiness gate, EMA, atomic checkpoints, resume. |
| Sample | `sample.py`, `utils/generation/` | Prompt stack, CFG, solvers, regional control, finishing. |
| Direct | `utils/world/`, `pipelines/` | `.sdx` projects, video studio, audio sample path. |
| Measure | `utils/quality/`, `scripts/tools` | Critics, ablations, readiness reports. |

`vit_quality/` is a separate scorer. The generator is the DiT family above.

End-to-end notes: [docs/HOW_GENERATION_WORKS.md](docs/HOW_GENERATION_WORKS.md) · [docs/CODEBASE.md](docs/CODEBASE.md) · [docs/FILES.md](docs/FILES.md)

---

## Quick start

```bash
git clone https://github.com/Llunarstack/SDX.git && cd SDX
pip install -r requirements.txt
python -m toolkit.env_health
```

Optional native builds. Each one falls back if the toolchain is absent:

```bash
cargo build --release --lib --manifest-path native/rust/Cargo.toml
cmake -S native/cpp -B native/cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/cpp/build --config Release
```

Prove the pipeline on a tiny dataset before spending GPU hours:

```bash
python -m scripts.tools make_smoke_dataset --out smoke --count 16 --size 256
python -m scripts.tools readiness check --data-path smoke/train --results-dir results --image-size 256
```

Then train and sample your model:

```bash
python train.py --data-path my_dataset/ --results-dir results/ --flow-matching-training --epochs 20

python sample.py --ckpt results/<run>/checkpoints/best.pt --prompt "a rainy street at dusk, 35mm photo" \
  --out street.png --natural
```

> [!NOTE]
> The tests, the readiness check, and the smoke dataset run on CPU. Image training wants an NVIDIA GPU. Sampling is much faster on GPU and can run on CPU.

---

## Train with confidence

GPU time is expensive. SDX makes a long run prove itself on a tiny one first.

| Check | What it proves |
|---|---|
| **Dataset audit** | Unreadable images, empty captions, duplicates, and rows the loader skips |
| **Architecture** | Image to latent to patch grid, and text-encoder width to conditioning width |
| **Learning** | A finite forward and backward, then a short overfit |
| **Recovery** | Checkpoint round-trip, and a resume that matches an uninterrupted run |
| **Sampling** | `sample.py` renders from the checkpoint it just saved |

```bash
python -m scripts.tools readiness dataset --data-path my_dataset/ --image-size 256
python -m scripts.tools readiness check --data-path my_dataset/ --results-dir results/ --flow-matching-training
```

`train.py` refuses a long run until a READY report exists for the same commit, config, and dataset.
Guide: [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md#before-you-train-readiness-gate).

Training also records optimizer, scaler, RNG, and data position so a stopped run can resume. `run_manifest.json` keeps the command, config, commit, and dataset fingerprint beside the run.

---

## Generate, direct, and finish

<details open>
<summary><b>Image generation</b></summary>

- DiT plus VAE or RAE latents; flow matching and VP; DPO and GRPO; LoRA and DoRA
- PromptStack, Style Genome, creative RAG, and Blueprint layouts
- Adaptive CFG, APG, CFG-Zero*, PAG, guidance intervals, and detail control
- Solvers and schedules: DPM++, UniPC, AYS, Karras
- `--natural` scores AI-look tells and keeps a fix only when the detectors agree
- `--ideas` exposes 100 opt-in techniques; `sample.py --list-ideas` prints them
- `--text-layer`, `--export-psd`, and `--seed-ledger` for type, layered export, and repeatable seeds

</details>

<details>
<summary><b>Genesis and layout</b></summary>

- Regional boxes, scene graphs, ControlNet-style conditioning
- `.sdx` projects, typography layers, contact shadows, and creative intent
- Blender depth, normal, pose, and segmentation passes when Blender is installed; a synthetic placeholder otherwise
- Contracts: [docs/genesis/CONTRACTS.md](docs/genesis/CONTRACTS.md)

</details>

<details>
<summary><b>Video</b></summary>

- Scene JSON through the studio compiler: retrieve, keyframe, motion, polish, stitch
- VIDEOMAX presets for identity, permanence, and shot continuity
- Neural path: VideoDiT and PermanentVideoDiT, trained with `trainers video`
- The neural models are in the tree and untrained in this release

</details>

<details>
<summary><b>Audio</b></summary>

- AudioDiT trains on complex STFT frames and returns a waveform through `istft`
- Local sound-library lookup, clip audit, and loudness helpers
- Train with `trainers audio`; sample through `python -m scripts.tools audio_generate`
- No trained music, speech, or effects checkpoint ships here

</details>

<details>
<summary><b>Feedback</b></summary>

- `sample.py --log-feedback`, then `python -m scripts.tools feedback`
- Preference pairs can feed DPO so the next train run follows the ratings you kept

</details>

---

## Native backends

Hot paths can use optional native code. A missing toolchain stays on NumPy, PyTorch, or pure Python.

| Backend | Role |
|---|---|
| Triton | Optional DiT norms, activations, RoPE, and `q_sample` on CUDA |
| Rust | Schedules, fingerprints, and image kernels |
| C++ / C / CUDA | Latent geometry, metrics, HLSL composite, CUDA blur and luma |
| Go / Zig | Manifest merge and fingerprints |
| Slang / HLSL | Optional GPU composite |
| Julia / Fortran | Optional cosine-schedule research checks |
| C# | Windows environment probe |

Build instructions: [native/README.md](native/README.md). Speedups for the v15 kernels wait on a published measurement. The earlier Rust image-kernel table is in that same native README.

```bash
python -m scripts.tools genesis backends
python -m scripts.tools genesis kernelforge
```

Optional Python libraries live in `requirements-perf.txt`. LatentStore writes Zarr, LMDB, Zstandard, or LZ4 copies when those packages are installed, and reports the missing ones otherwise.

---

## Safety

An unconditional guard in [`utils/safety/minor_guard.py`](utils/safety/minor_guard.py) blocks sexual content involving minors in prompts, conditioning images, and outputs. The scraper routes every post through that guard before download. The guard stays on.

---

## Project structure

```
sdx/
├── train.py · sample.py · demo.py · inference.py
├── config/  data/  diffusion/  models/  training/
├── utils/          generation, prompt, quality, safety, world, accel
├── pipelines/      video, audio, book / comic
├── frontier/       3D research
├── native/         Rust · C · C++ / CUDA · HLSL · Go · Zig · C#
├── scripts/tools/  python -m scripts.tools <command>
├── docs/v15/       capability inventory and audits
└── tests/
```

Per-file map: [docs/FILES.md](docs/FILES.md) · Tool index: [scripts/tools/README.md](scripts/tools/README.md)

---

## System requirements

| | Minimum | Recommended |
|---|---|---|
| Python | 3.11 | 3.13 |
| PyTorch | 2.x | 2.11 + CUDA 12.8 |
| GPU, sampling | 24 GB for the default T5-XXL encoder | 40 GB+ |
| GPU, training | 40 GB | 80 GB class, or `runpod/` |
| Optional toolchains | — | Rust, CMake, and the backends you intend to build |

CPU is enough for the test suite, the readiness check, and the smoke dataset. Consumer VRAM notes, including smaller cards with a lighter encoder, are in [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).

---

## Current limits

The v15 source is a studio you can train. These limits are the ones that matter before a long run:

- No trained SDX image, video, audio, or 3D checkpoint is in the repository.
- VideoDiT and AudioDiT are wired and tested as code. Their learned quality is unmeasured.
- AudioDiT uses uncompressed STFT tokens.
- Blender and Photopea integrations depend on those tools being present.
- 3D work in `frontier/` is research code.

The full list: [docs/v15/known_limitations.md](docs/v15/known_limitations.md).

---

## Documentation

| Topic | Link |
|---|---|
| Getting started | [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) |
| **v15 release notes** | [docs/CHANGELOG.md](docs/CHANGELOG.md#sdx-v1500--genesis-spine-native-backends--honest-status) |
| Model lines and release gates | [docs/MODEL_LINES_AND_RELEASES.md](docs/MODEL_LINES_AND_RELEASES.md) |
| V15 program | [docs/v15/README.md](docs/v15/README.md) |
| Genesis contracts | [docs/genesis/README.md](docs/genesis/README.md) |
| Quality and generation | [docs/QUALITY.md](docs/QUALITY.md) · [docs/HOW_GENERATION_WORKS.md](docs/HOW_GENERATION_WORKS.md) |
| Prompt stack | [docs/PROMPT_STACK.md](docs/PROMPT_STACK.md) |
| Native accelerators | [native/README.md](native/README.md) |
| Known limits | [docs/v15/known_limitations.md](docs/v15/known_limitations.md) |

---

## Contributing

```bash
ruff check . --fix && ruff format .
pytest tests/ -q -m "not cuda"
```

Full checklist: [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Version history

| Version | Focus | Tag |
|---|---|---|
| **[v15](docs/CHANGELOG.md#sdx-v1500--genesis-spine-native-backends--honest-status)** | Genesis spine, VideoDiT, AudioDiT, native backends, honest status | **Current** · `v15.0.0` |
| [v14](docs/CHANGELOG.md#sdx-v14--natural-look-100-techniques-rust-kernels--training-readiness) | Natural-look pass, 100 techniques, Rust kernels, readiness gate | `v14.0.0` |
| [v13](docs/CHANGELOG.md#sdx-v13--videomax-rsi-feedback--invention-waves) | VIDEOMAX, RSI feedback, Invention Lab | `v13.0.0` |
| [v12](docs/CHANGELOG.md#sdx-v12--ai-film-studio-video-pipeline--frontier-horizon) | AI film studio video | `v12.0.0` |
| [v11](docs/CHANGELOG.md#sdx-v11--layout-control-frontier-research--package-restructure) | Regional layout and package restructure | `v11.0.0` |
| [v8](docs/CHANGELOG.md#sdx-v8--style-genome-and-unified-prompt-pipeline) | Style Genome and unified prompts | `v8.0.0` |
| [v0.1](docs/CHANGELOG.md#sdx-v010--baseline-text-to-image-training-framework) | Baseline DiT train and sample | `v0.1.0` |

Every tagged release: [docs/CHANGELOG.md](docs/CHANGELOG.md) · [GitHub releases](https://github.com/Llunarstack/SDX/releases).

---

## Citation

```bibtex
@software{sdx_2026,
  title   = {SDX: Stable Diffusion Transformer eXtended},
  author  = {Llunarstack},
  year    = {2026},
  version = {15.0.0},
  url     = {https://github.com/Llunarstack/SDX}
}
```

---

<p align="center">
  <sub>Apache 2.0 · <a href="https://github.com/Llunarstack/SDX/issues">Issues</a> · <a href="https://github.com/Llunarstack/SDX/releases">Releases</a> · <a href="CONTRIBUTING.md">Contributing</a></sub>
</p>
