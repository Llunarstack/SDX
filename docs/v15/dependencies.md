# Dependency inventory

Date: 2026-12-19. Source: `requirements.txt`, `requirements-perf.txt`, `requirements-cuda128.txt`,
`runpod/requirements-*.txt`.

## Core (`requirements.txt`)

torch, torchvision, timm, transformers, sentencepiece, tiktoken, protobuf, huggingface_hub,
datasets, diffusers, xformers, triton (Linux) / triton-windows, accelerate, Pillow, numpy, scipy,
opencv-python, safetensors, omegaconf, tqdm, wandb, tensorboard, pytesseract.

## Optional extras (`requirements-perf.txt`)

orjson, imagehash, soundfile, polars, nvidia-ml-py (`pynvml`), xxhash, blake3, duckdb, fonttools,
shapely, librosa, pyloudnorm, mido, pretty_midi, av, scenedetect, zarr, lmdb, zstandard, lz4,
einops, opt-einsum, numba, onnxruntime, slangpy, optuna, nevergrad, hypothesis, trimesh.

These stay optional. CI installs `requirements.txt` only. Call sites fall back when a package is
missing. Weight-downloading libraries (SAM, Depth Anything, LPIPS, PyIQA, Demucs, Basic Pitch,
RAFT, CoTracker) were not installed.

## Native languages

| Language | What runs here |
|---|---|
| Python | Train, sample, tools |
| Triton | RMSNorm, LayerNorm, SiLU, exact GELU, rotate-half RoPE, VP `q_sample`, with Torch fallback |
| C++23 | `sdx_cpu` |
| C | `sdx_c` mean luma |
| CUDA C++ | `sdx_cuda.dll` built with nvcc 13.2 for `sm_120` |
| Rust | `sdx_rs`; cosine betas now use the same `s = 0.008` as the NumPy IDDPM schedule |
| Go | `sdx-manifest` |
| Zig | `sdx-linecrc`, `sdx-pathstat` |
| HLSL | D3D11 alpha-over in `sdx_hlsl` |
| Slang | SlangPy add and alpha-over on D3D12 |
| Julia | Optional cosine-beta research script |
| Fortran | Optional cosine-beta research program (`gfortran`) |
| C# | `sdx-env` JSON probe used by `toolkit.env_health` |

ISPC and Mojo are not used. CUTLASS is not a dependency: NVIDIA documents Windows build problems,
and this machine has no CUTLASS checkout.

`python -m scripts.tools genesis backends` prints which of these loaded. No speedup is claimed.

## Decision record

Optional extras stay in `requirements-perf.txt`. `external/` clones are reference only and are not imported.
