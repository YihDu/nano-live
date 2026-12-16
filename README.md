# nano-live

A minimal (~2,000 LOC) **real-time streaming video generation inference engine** built from scratch in PyTorch and Triton — inspired by `nano-vllm`, `Self-Forcing`, `LongLive`, and `StreamDiffusionV2`.

> **Current Status**: Top-level architecture (`DESIGN.md`) and engineering standards (`ENGINEERING.md`) finalized; Milestone 0 implementation in progress.

## Planned Key Features

- **Glass-Box Runtime (~2,000 LOC)**: Zero `diffusers` or `peft` in the inference hot path — clean from-scratch `CausalWanDiT`, externalized-state `StreamingCausalVAE`, and direct weight loading with packed QKV.
- **Zero-Copy Static Rolling KV Arena**: Pre-allocated `[Sink | Ring | WorkingTail]` memory pool with a 20-line Triton `scatter_kv_chunk` kernel, infinite-horizon RoPE rewind, Cross-Attn caching, and live `kv_recache()` prompt switching.
- **Dual-Variant CUDA Graph & FP8**: Shared-pool `graph_denoise` + `graph_commit(skip_head=True)` valid from chunk 0 to chunk $\infty$, plus Hopper/Ada `FP8 W8A8` via `torch._scaled_mm`.
- **Unified Streaming Schedulers**: Swappable `BlockCausalScheduler` (minimum TTFT & interactive latency) and `StreamBatchScheduler` (amortized weight bandwidth for maximum steady FPS) sharing the exact same DiT & KV arena.
- **Dual-Stream Async VAE Overlap**: Single-GPU `dit_stream || vae_stream` overlap with `pin_memory` async D2H to hide 3D Causal VAE decode latency.

## Documentation

- Architecture, contracts, and milestones: [DESIGN.md](./DESIGN.md)
- Engineering standards, hot-path guardrails, and verification gates: [ENGINEERING.md](./ENGINEERING.md)
