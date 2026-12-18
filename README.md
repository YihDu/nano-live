# nano-live

A minimal (~2,400 LOC) **real-time streaming video generation inference engine** built from scratch in PyTorch and Triton — inspired by `nano-vllm`, `vLLM-Omni`, `SGLang Diffusion`, `Self-Forcing`, `LongLive`, and `StreamDiffusionV2`.

> **Current Status**: Architecture v0.2 finalized ([DESIGN.md](./DESIGN.md)); **M0 glass-box core & CPU invariant test suite implemented**.

## Key Features

- **Glass-Box Runtime (`<= 2,500 LOC`)**: Zero `diffusers`, `peft`, `vllm`, or `sglang` in `nanolive/` — clean from-scratch `CausalWanDiT` (`Wan2.1-1.3B` & `Wan2.2-5B` unified with Day-1 per-frame `t: [B, F]`), stateless `StreamingCausalVAEDecoder`, and direct `safetensors`/`.pt` weight loader with packed QKV.
- **Zero-Copy Static Rolling KV Arena**: Pre-allocated `[Sink | Ring | WorkingTail]` slab with Triton `scatter_kv_chunk` (+ pure-PyTorch CPU fallback), dual `RoPEPolicy` (`POST_ROPE_REWIND` eliminating Wan's 1024-frame cliff & `PRE_ROPE_RELATIVISTIC`), multi-bank `StreamStatePool`, Cross-Attn caching, and live `kv_recache()` prompt switching.
- **Interactive Control Plane & Frame Pacing**: Externalized-state `StreamSession`, timestamped `ControlQueue` (preserving `None` for absent modalities), and `PacingBuffer` (`drop_stale` / `smooth_cut` preemption) with 6-metric SLO telemetry (**TTFT, Action-to-Frame Latency, Steady FPS, P99 Jitter, VRAM Drift, PSNR/LPIPS**).
- **Execution & Async VAE Stack (M1)**: Dual-variant `CUDAGraphRunner` (`denoise` + `commit(skip_head=True)`), `FP8 W8A8` via `torch._scaled_mm`, and `AsyncVAEPipeline` supporting both 1-GPU dual CUDA streams and 2-GPU disaggregated `DiT -> Stream-VAE`.

## Quickstart (Tier-1 CPU Verification)

```bash
python -m unittest discover -s tests -v
```

## Documentation

- Architecture, contracts, and milestones: [DESIGN.md](./DESIGN.md)
- Engineering standards, hot-path guardrails, and verification gates: [ENGINEERING.md](./ENGINEERING.md)
