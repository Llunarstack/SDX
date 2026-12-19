# Velocity audit: performance

Date: 2026-12-19. No GPU benchmark was run in this pass (resource policy: one heavy job at a time;
parallel audit agents were active).

## What is already in tree

- Rust image kernels under `native/rust`, built in CI so parity tests run.
- `sdx_cpu` built in this checkout. `sdx_cuda` did not configure: no CUDA toolset for VS 18.
- Optional xFormers / SDPA attention in the DiT stack.
- Custom Triton RMSNorm and `q_sample` in `models/triton_ops.py`, with Torch fallback.
- `scripts/tools/speed_bench.py` exists as a local bench entry (untracked at baseline).
- Sampling and training remain Python/PyTorch orchestration. No kernel speedup is claimed.

## What was not measured here

End-to-end images/sec, peak VRAM on the RTX 5060 Ti, `torch.compile` startup, or data-loader
throughput. No speedup is claimed.

## Hardware constraint

16 GB VRAM cannot hold four foundation models at once. Inference should load one modality at a time
and offload encoders. Datacenter Blackwell kernel claims must not be assumed for consumer sm_120
without a local check.

## Next measurement

When the machine is idle: profile one tiny CPU sample fixture and one CUDA sample if a checkpoint
is supplied by the user. Until then, performance work stays at correctness-preserving hygiene
(atomic I/O, mmap checkpoint loads).
