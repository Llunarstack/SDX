<h1 align="center">SDX</h1>

<p align="center">
  <b>Stable Diffusion Transformer eXtended</b><br/>
  Train, direct, measure, and improve your own image, video, and audio models.
</p>

<p align="center">
  <a href="https://github.com/Llunarstack/sdx/actions/workflows/ci.yml"><img src="https://github.com/Llunarstack/sdx/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://github.com/Llunarstack/sdx/releases/tag/v15.0.0"><img src="https://img.shields.io/badge/release-v15.0.0-0ea5e9?style=flat-square" alt="Release v15.0.0"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.x"/></a>
  <a href="native/README.md"><img src="https://img.shields.io/badge/native-optional-B7410E?style=flat-square" alt="Optional native backends"/></a>
  <img src="https://img.shields.io/badge/tests-2878%20passed-22c55e?style=flat-square" alt="2878 tests passed"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-22c55e?style=flat-square" alt="Apache 2.0"/></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#whats-new-in-v15">What's new</a> ·
  <a href="#what-this-is-not">What this is not</a> ·
  <a href="#train-with-confidence">Training</a> ·
  <a href="#native-backends">Native backends</a> ·
  <a href="#documentation">Docs</a>
</p>

> [!TIP]
> **v15.0.0 is the current source release.** It adds the Genesis world layer, optional Windows-native backends,
> and a stricter status vocabulary for what is actually wired. No trained SDX checkpoint ships with this tree.
> [What's new](#whats-new-in-v15) · [v15 notes](docs/CHANGELOG.md#sdx-v1500--genesis-spine-native-backends--honest-status) · [V15 program](docs/v15/README.md)

---

## What is SDX?

**SDX is an open framework for building your own generative models.** It is not a hosted model and not a wrapper around
someone else's weights. You own the training loop, the sampler, layout control, the quality critics, and the tools that
inspect a run.

```
your images + captions ──► train.py ──► checkpoint ──► sample.py / video / audio ──► outputs
        ▲                     │ readiness gate             │ critics · genesis tools          │
        └──── feedback · preference training ◄────────── bench ablate ◄──────────────────────┘
```

| | |
|---|---|
| **Train** | Diffusion Transformer on latents: flow matching or VP diffusion, adapters, preference training, resumable checkpoints. |
| **Generate** | Prompt cleanup, adaptive CFG, solvers, regional layouts, typography layers, and natural-look finishing. |
| **Direct** | Genesis contracts for objects, layers, projects, and creative intent. Video and audio pipelines share those contracts where they apply. |
| **Measure** | Readiness checks, critics, ablations, and a CPU test suite. |
| **Accelerate** | Optional Triton, C, C++, CUDA, Rust, Go, Zig, HLSL, and Slang paths. Every one falls back when it is missing. |

---

## What this is not

- Not a published aesthetics checkpoint. Train on your data, or bring a compatible checkpoint.
- Not a claim that SDX beats Midjourney, FLUX, Recraft, or any other system. No bake-off is recorded here.
- Not a requirement to install every optional language or library. Core train and sample run from `requirements.txt`.
- Not a Linux-only stack. Development targets native Windows as well as Linux cloud training.

---

## Quick start

```bash
git clone https://github.com/Llunarstack/sdx.git && cd sdx
pip install -r requirements.txt
python -m toolkit.env_health
```

Optional native builds, each with a fallback if the toolchain is absent:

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

Then train and sample:

```bash
python train.py --data-path my_dataset/ --results-dir results/ --flow-matching-training --epochs 20

python sample.py --ckpt results/<run>/checkpoints/best.pt --prompt "a rainy street at dusk, 35mm photo" \
  --out street.png --natural
```

> [!NOTE]
> SDX ships the framework, not trained weights. The tests, the readiness check, and the smoke dataset run on CPU.

---

## What's new in v15

| | What you get | Try it |
|---|---|---|
| **Genesis spine** | World objects, layers, `.sdx` projects, typography, and creative-intent graphs. | `python -m scripts.tools genesis --help` |
| **Creative intent** | A versioned intent graph written beside a sample and consumed as prompt text. | `sample.py --write-intent` |
| **Video and audio DiTs** | Trainable VideoDiT and AudioDiT paths. Both are untrained in this tree. | `python -m scripts.tools trainers video` |
| **Triton kernels** | RMSNorm, LayerNorm, SiLU, GELU, rotate-half RoPE, and VP `q_sample`, with Torch fallback. | CUDA train/sample path |
| **Native backends** | C, C++23, CUDA, Rust, Go, Zig, HLSL, Slang, Julia, Fortran, and C#. | `python -m scripts.tools genesis backends` |
| **Optional libraries** | Hashing, manifests, audio I/O, fonts, geometry, and storage helpers in `requirements-perf.txt`. | `pip install -r requirements-perf.txt` |
| **Honest status** | Capability labels live in `docs/v15/`. Learned quality stays unmeasured without a checkpoint. | [docs/v15/README.md](docs/v15/README.md) |

v14 remains the previous tagged release: natural-look finishing, 100 opt-in techniques, Rust image kernels, and the
training-readiness gate. Those features are still in the tree.
[v14 notes](docs/CHANGELOG.md#sdx-v14--natural-look-100-techniques-rust-kernels--training-readiness).

---

## Train with confidence

GPU time is expensive. SDX makes a long run prove itself on a tiny one first.

| Check | What it proves |
|---|---|
| **Dataset audit** | Unreadable images, empty captions, duplicates, and rows the loader skips |
| **Architecture** | Image to latent to patch grid, and text-encoder width to conditioning width |
| **Learning** | A finite forward/backward, then a short overfit |
| **Recovery** | Checkpoint round-trip and a resume that matches an uninterrupted run |
| **Sampling** | `sample.py` renders from the checkpoint it just saved |

```bash
python -m scripts.tools readiness dataset --data-path my_dataset/ --image-size 256
python -m scripts.tools readiness check --data-path my_dataset/ --results-dir results/ --flow-matching-training
```

`train.py` refuses a long run until a READY report exists for the same commit, config, and dataset.
Guide: [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md#before-you-train-readiness-gate).

---

## Native backends

Hot paths can use optional native code. Missing toolchains stay on NumPy, PyTorch, or pure Python.

| Backend | Role |
|---|---|
| Triton | Optional DiT norms, activations, RoPE, and `q_sample` on CUDA |
| Rust | Schedules, fingerprints, and image kernels |
| C++ / C / CUDA | Latent geometry, metrics, HLSL composite, CUDA blur and luma |
| Go / Zig | Manifest merge and fingerprints |
| Slang / HLSL | Optional GPU composite |
| Julia / Fortran | Optional cosine-schedule research checks |
| C# | Windows environment probe |

Build instructions: [native/README.md](native/README.md). No speedup is claimed for the v15 kernels until a measured
comparison is published. The earlier Rust image-kernel table remains in [native/README.md](native/README.md).

```bash
python -m scripts.tools genesis backends
python -m scripts.tools genesis kernelforge
```

---

## Everything else in the box

<details open>
<summary><b>Image generation</b> — <code>train.py</code>, <code>sample.py</code></summary>

- DiT + VAE latent diffusion; flow matching and VP; DPO and GRPO; LoRA / DoRA adapters
- Adaptive CFG, APG, CFG-Zero*, PAG, guidance intervals, and detail control
- Solvers and schedules: DPM++, UniPC, AYS, Karras
- Natural-look pass, 100 opt-in techniques, OCR repair, and pick-best metrics

</details>

<details>
<summary><b>Genesis and layout</b></summary>

- Regional box layouts, scene graphs, ControlNet-style conditioning, and Style Genome
- `.sdx` projects, typography layers, Blender fallback, and creative intent
- Contracts: [docs/genesis/CONTRACTS.md](docs/genesis/CONTRACTS.md)

</details>

<details>
<summary><b>Video and audio</b></summary>

- Video studio: scene JSON, keyframes, motion, continuity
- VideoDiT and AudioDiT are in the tree and untrained
- Audio Genome audit for training clips

</details>

<details>
<summary><b>Safety</b></summary>

An unconditional guard in [`utils/safety/minor_guard.py`](utils/safety/minor_guard.py) blocks sexual content involving
minors in prompts, conditioning images, and outputs. It cannot be turned off.

</details>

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

Per-file map: [docs/FILES.md](docs/FILES.md)

---

## System requirements

| | Minimum | Recommended |
|---|---|---|
| Python | 3.11 | 3.13 |
| PyTorch | 2.x | 2.11 + CUDA 12.8 |
| GPU, sampling | 24 GB for the default T5-XXL encoder | 40 GB+ |
| GPU, training | 40 GB | 80 GB class, or `runpod/` |
| Optional toolchains | — | Rust, CMake, and the backends you intend to build |

CPU is enough for the test suite, the readiness check, and the smoke dataset.

---

## Documentation

| Topic | Link |
|---|---|
| Getting started | [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) |
| **v15 release notes** | [docs/CHANGELOG.md](docs/CHANGELOG.md#sdx-v1500--genesis-spine-native-backends--honest-status) |
| V15 program · Genesis contracts | [docs/v15/README.md](docs/v15/README.md) · [docs/genesis/README.md](docs/genesis/README.md) |
| Quality and generation | [docs/QUALITY.md](docs/QUALITY.md) · [docs/HOW_GENERATION_WORKS.md](docs/HOW_GENERATION_WORKS.md) |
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
| **[v15](docs/CHANGELOG.md#sdx-v1500--genesis-spine-native-backends--honest-status)** | Genesis spine, native backends, optional libraries, honest status | **Current** · `v15.0.0` |
| [v14](docs/CHANGELOG.md#sdx-v14--natural-look-100-techniques-rust-kernels--training-readiness) | Natural-look pass, 100 techniques, Rust kernels, readiness gate | `v14.0.0` |
| [v13](docs/CHANGELOG.md#sdx-v13--videomax-rsi-feedback--invention-waves) | VIDEOMAX, RSI feedback, Invention Lab | `v13.0.0` |
| [v12](docs/CHANGELOG.md#sdx-v12--ai-film-studio-video-pipeline--frontier-horizon) | AI film studio video | `v12.0.0` |
| [v11](docs/CHANGELOG.md#sdx-v11--layout-control-frontier-research--package-restructure) | Regional layout and package restructure | `v11.0.0` |

Older releases: [docs/CHANGELOG.md](docs/CHANGELOG.md).

---

## Citation

```bibtex
@software{sdx_2026,
  title   = {SDX: Stable Diffusion Transformer eXtended},
  author  = {Llunarstack},
  year    = {2026},
  version = {15.0.0},
  url     = {https://github.com/Llunarstack/sdx}
}
```

---

<p align="center">
  <sub>Apache 2.0 · <a href="https://github.com/Llunarstack/sdx/issues">Issues</a> · <a href="https://github.com/Llunarstack/sdx/releases">Releases</a> · <a href="CONTRIBUTING.md">Contributing</a></sub>
</p>
