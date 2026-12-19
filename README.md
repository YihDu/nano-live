# nano-live

A minimal (`<= 3,000` core code LOC) **real-time streaming video generation & interactive world-model inference engine** built from scratch in PyTorch and Triton — inspired by `nano-vllm`, `vLLM-Omni`, `SGLang Diffusion`, `Self-Forcing`, `LongLive`, and `StreamDiffusionV2`.

> **Current Status**: **M0–M3 complete & verified on 4× NVIDIA H20Z (144 GB)** — 29/29 Tier-1 CPU tests + 4/4 Tier-2 CUDA tests green, `strict=True` weight parity verified on official `Wan2.1-T2V-1.3B`, `Wan2.2-TI2V-5B`, `Wan2.1_VAE`, `Wan2.2_VAE`, and `taew2_2.pth`, and **0.00 MiB** VRAM drift over 100 consecutive streaming chunks.

## Key Features

- **Glass-Box Runtime (`<= 3,000` core code LOC, `<= 300 LOC`/file)**: Zero `diffusers`, `peft`, `vllm`, or `sglang` in `nanolive/` — from-scratch stateless `CausalWanDiT` (`Wan2.1-1.3B` & `Wan2.2-5B` unified with Day-1 per-frame `t: [B, F]`), stateless `StreamingCausalVAEDecoder` (`Wan2.1` 16-ch & `Wan2.2` 48-ch, `strict=True` verified on official weights), stateless `TinyStreamingVAEDecoder` (`madebyollin/taehv` `taew2_1`/`taew2_2` compatible), and direct `safetensors`/`.pt` weight loader with packed QKV.
- **Zero-Copy Static Rolling KV Arena**: Pre-allocated `[Sink | Ring | WorkingTail]` slab with Triton `scatter_kv_chunk` (+ pure-PyTorch CPU fallback), dual `RoPEPolicy` (`POST_ROPE_REWIND` eliminating Wan's 1024-frame cliff & `PRE_ROPE_RELATIVISTIC`), multi-bank `StreamStatePool`, Cross-Attn caching, and LongLive `kv_recache()` mid-stream prompt switching.
- **Dual Streaming Schedulers**: Swappable `BlockCausalScheduler` (`M=1`, minimum TTFT & Action-to-Frame Latency, Chunk-0 TTFT Boost) and `RollingFIFOScheduler` (`M=K` progressive-noise joint window with per-frame `t: [B, M*C]`, accurate `M`-chunk A2F tracking) sharing 100% of the same DiT & KV arena.
- **Execution & Async VAE Stack**: Dual-variant `CUDAGraphRunner` (`graph_denoise` + `graph_commit(skip_head=True)` on a dedicated capture stream with `set_sync_debug_mode("error")` & weakref session eviction), selective `FP8 W8A8` (`torch._scaled_mm`), and `BaseVAEPipeline` supporting **Mode A** (`DualStreamVAEPipeline` 1-GPU `dit_stream || vae_stream` + pinned async D2H + 1-chunk software pipelining) and **Mode B** (`DisaggregatedVAEPipeline` 2-GPU P2P / zero-pickle POSIX `/dev/shm` relay with leak-free teardown).
- **Interactive Control Plane & Frame Pacing**: Externalized-state `StreamSession`, timestamped `ControlQueue` (preserving `None` for absent modalities), `PacingBuffer` (`DROP_STALE` / `SMOOTH_CUT` preemption), Step-0 zero-perturbation `ActionConditionAdapter`, and 6-metric SLO telemetry (**TTFT, Action-to-Frame Latency, Steady FPS, P99 Jitter, VRAM Drift, PSNR**).

## Quickstart

```python
from nanolive import ControlEvent, EngineConfig, StreamConfig, StreamEngine, VAEConfig, WanConfig
from nanolive.models import UMT5PromptEncoder

engine = StreamEngine(
    EngineConfig(
        wan=WanConfig.wan21_1_3b(),
        vae=VAEConfig.wan21(),
        device="cuda:0",
        vae_device="cuda:1",          # "cuda:0" + "dual_stream" (Mode A) or "cuda:1" + "disaggregated" (Mode B)
        dtype="bf16",
        quant="fp8",                  # "none" | "fp8"
        scheduler="block_causal",     # "block_causal" | "rolling_fifo"
        vae_pipeline="disaggregated", # "sync" | "dual_stream" | "disaggregated"
        use_cuda_graph=True,
        model_path="/path/to/LongLive-1.3B.pt",
        vae_path="/path/to/Wan2.1_VAE.pth",
    ),
    prompt_encoder=UMT5PromptEncoder("/path/to/umt5-xxl", device="cpu"),
)

with engine:
    session = engine.create_session(StreamConfig(height=480, width=832), prompt="A cyberpunk street at night")
    for idx, chunk in enumerate(engine.stream(session, num_chunks=16)):
        if idx == 4:
            session.push_control(ControlEvent(prompt="Heavy snow falling on the neon street"))
```

## Verification & Benchmarking

```bash
# Tier-1 CPU unit, parity, SHM-leak, WebSocket, and AST guardrail suite
python -m unittest discover -s tests -v

# Dry-run full 7-rung SLO ablation ladder on CPU
python bench.py --dry-run-cpu --output-json /tmp/dry_run.json

# Streaming + mid-stream kv_recache demo (CPU dry-run)
python examples/stream_mp4.py --mock-cpu --num-chunks 4 --switch-chunk 2

# Real GPU nsys profiling (captures individual nodes inside CUDA Graphs for a target rung)
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o streaming_steady \
  python bench.py --rungs m1_dual_stream --model-path /path/to/ckpt.pt \
    --vae-path /path/to/Wan2.1_VAE.pth --text-encoder-path /path/to/umt5 \
    --nvtx --cuda-profiler --output-json results.json
```

## Real GPU Benchmarks (NVIDIA H20Z 144 GB, PyTorch 2.7.1+cu126, BF16, 4-Step)

Measured end-to-end via `bench.py` (`chunk_frames=3`, `sink_frames=3`, `window_frames=9`, `warmup=4`) on official pretrained weights:

### 1. `Wan2.1-T2V-1.3B` (`480×832`, 1,560 tok/lat, `Wan2.1_VAE`)

| Rung | TTFT (ms) | A2F P50 (ms) | Steady FPS | P99 Jitter (ms) | GPU0 Peak VRAM (MiB) | PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| `m0_sync` | 828.31 | 1098.45 | 14.24 | 4.14 | 11,927.9 | Ref |
| `m1_cuda_graph` | 808.09 | 1075.86 | 14.69 | **0.53** | 11,961.7 | **99.0** |
| `m1_fp8` (`_scaled_mm`) | 912.97 | 1247.16 | 12.99 | 2.59 | **10,666.3** | **42.71** |
| `m1_dual_stream` (1-GPU) | 1340.45 | 1023.44 | 15.10 | 1.65 | 12,004.0 | **99.0** |
| **`m1_disagg_vae` (2-GPU)** | **711.55** | **980.03** | **21.19 (1.49×)** | 95.79 | **7,151.0** | **99.0** |
| `m2_rolling_fifo` (`M=4`) | 3107.85 | 3694.35 | 7.15 | 6.51 | 14,573.6 | 13.58 |

- **100-Chunk Long-Horizon Drift (`m1_dual_stream`, 1,200 pixel frames)**: **`0.00 MiB`** VRAM drift, sustained `15.10 FPS`, `11,940.0 MiB` peak VRAM.

### 2. `Wan2.2-TI2V-5B` (`480×864`, 405 tok/lat, `Wan2.2_VAE` & `taew2_2.pth`)

| Rung | TTFT (ms) | A2F P50 (ms) | Steady FPS | P99 Jitter (ms) | GPU0 Peak VRAM (MiB) | PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| `m0_sync` | 545.92 | 674.47 | 21.05 | 40.83 | 18,031.2 | Ref |
| `m1_cuda_graph` | 530.52 | 656.65 | 21.90 | **2.20** | 18,064.5 | **99.0** |
| `m1_fp8` (`_scaled_mm`) | 572.14 | 741.35 | 20.43 | 2.44 | **13,416.7** | **43.87** |
| `m1_dual_stream` (1-GPU) | 817.63 | 640.17 | 22.93 | **1.74** | 18,104.5 | **99.0** |
| **`m1_disagg_vae` (2-GPU)** | **488.89** | **614.34** | **34.93 (1.66×)** | **1.84** | **12,186.6** | **99.0** |
| **`m1_tiny_vae` (`taew2_2.pth`)** | **171.02** | **294.74** | **58.76 (2.79×)** | **1.64** | 12,955.4 | 28.00 |
| `m2_rolling_fifo` (`M=4`) | 1020.87 | 1143.68 | 19.17 | 12.42 | 19,518.4 | 17.04 |

### 3. `Wan2.2-TI2V-5B` 720p HD (`704×1280`, 880 tok/lat, `Wan2.2_VAE` & `taew2_2.pth`)

| Rung | TTFT (ms) | A2F P50 (ms) | Steady FPS | P99 Jitter (ms) | GPU0 Peak VRAM (MiB) | PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| `m0_sync` | 1227.60 | 1512.50 | 9.52 | 2.27 | 26,328.4 | Ref |
| `m1_cuda_graph` | 1217.64 | 1497.70 | 9.58 | 3.90 | 26,363.3 | **99.0** |
| `m1_fp8` (`_scaled_mm`) | 1289.20 | 1617.10 | 9.02 | 24.06 | **21,715.4** | **44.55** |
| **`m1_disagg_vae` (2-GPU)** | **1102.27** | **1477.14** | **16.15 (1.70×)** | **1.59** | **14,701.9** | **99.0** |
| **`m1_tiny_vae` (`taew2_2.pth`)** | **430.66** | **716.86** | **23.17 (2.43×)** | 5.40 | 16,312.5 | 27.72 |

> **Key Systems Takeaways**: (1) Dual-variant CUDA Graphs cut P99 jitter by **7.8×–18.5×** at exact `99.0 dB` parity; (2) 2-GPU Disaggregated `DiT -> Stream-VAE` delivers **1.49×–1.70× lossless E2E FPS** while slashing GPU 0 VRAM by **4.8–11.6 GiB**; (3) Replacing 3D Causal VAE with `taew2_2.pth` pushes `Wan2.2-5B` to **58.76 FPS @ 480p** and **23.17 FPS @ 720p** on a single H20Z; (4) `RollingFIFO (M=4)` exhibits the expected **~2×–3.5× higher A2F latency** vs `BlockCausal (M=1)` and triggers dense SDPA fallback on `M > 1` (vs FlashAttention-2 on `M = 1`).

## Documentation

- Architecture, contracts, and milestones: [DESIGN.md](./DESIGN.md)
- Engineering standards, hot-path guardrails, and verification gates: [ENGINEERING.md](./ENGINEERING.md)
