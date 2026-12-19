# nano-live

<p align="center">
  <strong>A glass-box, 2,966-LOC real-time streaming video &amp; interactive world-model inference engine in pure PyTorch + Triton.</strong>
</p>

<p align="center">
  <img alt="Core LOC" src="https://img.shields.io/badge/Core_LOC-2%2C966_%2F_3%2C000-1e293b?style=flat-square&labelColor=0f172a" />
  <img alt="Peak Throughput" src="https://img.shields.io/badge/H20Z_Peak-58.8_FPS_%40_480p-2563eb?style=flat-square&labelColor=0f172a" />
  <img alt="VRAM Drift" src="https://img.shields.io/badge/100--Chunk_VRAM_Drift-0.00_MiB-1e293b?style=flat-square&labelColor=0f172a" />
  <img alt="Backbones" src="https://img.shields.io/badge/Weights-Wan2.1--1.3B_%7C_Wan2.2--5B_%7C_TAEW22-1e293b?style=flat-square&labelColor=0f172a" />
  <img alt="Tests" src="https://img.shields.io/badge/Tests-29_CPU_%2B_4_CUDA_Passing-1e293b?style=flat-square&labelColor=0f172a" />
</p>

Inspired by `nano-vllm`, `vLLM-Omni`, `SGLang Diffusion`, `Self-Forcing`, `LongLive`, and `StreamDiffusionV2` — built from scratch with **zero `diffusers`, `peft`, `accelerate`, `vllm`, or `sglang` dependencies** inside `nanolive/`, strict `<= 300 LOC/file` readability, and **zero hot-path host syncs** verified under `torch.cuda.set_sync_debug_mode("error")`.

<p align="center">
  <img src="./assets/architecture.svg" alt="nano-live Architecture" width="100%" />
</p>

---

## Why `nano-live`?

Most video inference stacks are designed for **offline batch throughput** (static full-clip bidirectional denoising). Real-time interactive video and world models have a completely different bottleneck: **bounded tail latency (TTFT & Action-to-Frame), zero-drift infinite-horizon KV memory, and non-blocking DiT→VAE execution**.

| Capability | Offline Pipelines (`diffusers`) | Heavy Serving (`vLLM-Omni` / `SGLang`) | **`nano-live` (This Repo)** |
|---|---|---|---|
| **Core Engine Readability** | Deep wrapper stack | Multi-100K LOC platform | **`2,966 LOC` total (`<= 300 LOC/file`)** |
| **Infinite-Horizon KV Cache** | Re-alloc / OOM / 1024-frame RoPE cliff | Partial / model-specific | **Static `[Sink \| Ring \| Tail]` slab + `O(1)` RoPE Rewind** |
| **CUDA Graph Hot Path** | Breaks on dynamic KV slice/cat | Complex runtime capture | **Dual-Variant Graphs (`denoise` + `commit`) · `0` host syncs** |
| **Selective W8A8 FP8** | Weight-only or eager quant overhead | Custom C++ extensions | **2-Kernel Zero-Intermediate Triton Quant + `_scaled_mm`** |
| **Async Streaming VAE** | Blocking full-clip decode | Separate deployment | **1-GPU DualStream + 2-GPU Disagg (P2P / POSIX SHM) + TAEW22** |
| **Interactive Control Plane** | None | Request-level batching | **Live `ControlQueue`, `kv_recache()`, `Session.fork()`, `PacingBuffer`** |

---

## Execution Pipeline & Overlap

<p align="center">
  <img src="./assets/pipeline_timeline.svg" alt="Execution Waterfall Comparison" width="100%" />
</p>

1. **`m0_sync`**: Serial eager DiT + Causal3D VAE per chunk.
2. **`m1_dual_stream` (1-GPU)**: Emits **Chunk 0 immediately** for minimum TTFT, then overlaps `DiT(c+1)` and `VAE(c)` across two CUDA streams guarded by `record_stream()` and double-buffered pinned D2H.
3. **`m1_disagg_vae` (2-GPU)**: Moves the stateful 3D Causal VAE onto GPU 1 (zero SM contention with GPU 0's CUDA-Graph DiT), delivering **1.48×–1.57× lossless speedup (`99.0 dB` PSNR)** and slashing GPU 0 peak VRAM by **4.8–11.6 GiB**.
4. **`m1_tiny_vae` (`taew2_2.pth`)**: Swaps 3D Causal VAE for a streaming tiny decoder (`9` temporal `_MemBlock` slots), pushing `Wan2.2-TI2V-5B` to **58.79 FPS @ 480p** and **23.26 FPS @ 720p** on a single H20Z.

---

## Measured 4× NVIDIA H20Z Benchmarks

<p align="center">
  <img src="./assets/h20z_benchmarks.svg" alt="4x NVIDIA H20Z Real Benchmark Results" width="100%" />
</p>

Measured end-to-end via [`bench.py`](./bench.py) on **NVIDIA H20Z (144 GB HBM3e), PyTorch 2.7.1+cu126, Triton 3.3.1, BF16, 4-step Flow Matching** (`chunk_frames=3` = 12 pixel frames, `sink_frames=3`, `window_frames=9`, `warmup=4`, `iters=8`) on official pretrained weights (`strict=True` verified):

### 1. `Wan2.1-T2V-1.3B` (`480×832`, 1,560 tok/lat, `Wan2.1_VAE`)

| Rung | TTFT (ms) | A2F P50 (ms) | Steady FPS | P99 Jitter (ms) | GPU0 Peak VRAM (MiB) | VRAM Drift | PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `m0_sync` | 828.12 | 1098.32 | 14.00 | 128.89 | 11,873.1 | 0.00 MiB | Ref |
| `m1_cuda_graph` | 808.67 | 1082.80 | 14.44 (1.03×) | **5.37** | 11,906.8 | 0.00 MiB | **99.0** |
| **`m1_fp8` (2-Kernel Triton)** | 797.71 | 1083.04 | **14.81 (1.06×)** | 15.20 | **10,611.4** | 0.00 MiB | **44.12** |
| `m1_dual_stream` (1-GPU) | 758.83 | 1035.40 | 15.10 (1.08×) | 21.56* | 12,004.0 | 0.00 MiB | **99.0** |
| **`m1_disagg_vae` (2-GPU)** | **712.00** | **983.25** | **20.76 (1.48×)** | 192.02† | **7,151.0** | 0.00 MiB | **99.0** |
| `m2_rolling_fifo` (`M=4`) | 1649.41 | 3696.84 | 7.15 | 1460.52 | 14,573.6 | 0.00 MiB | 14.76 |

> \* Measured on the 100-chunk steady-state run (`1,200` pixel frames: **`0.00 MiB`** VRAM drift, **`15.11 FPS`**, `763.00 ms` TTFT, `21.56 ms` P99 jitter, `11,940.0 MiB` peak VRAM). † On short 8-chunk windows, the one-time transition from Chunk 0 immediate emit to 1-chunk overlap falls inside the 99th percentile.

### 2. `Wan2.2-TI2V-5B` (`480×864`, 405 tok/lat, `Wan2.2_VAE` & `taew2_2.pth`)

| Rung | TTFT (ms) | A2F P50 (ms) | Steady FPS | P99 Jitter (ms) | GPU0 Peak VRAM (MiB) | VRAM Drift | PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `m0_sync` | 543.75 | 672.38 | 21.35 | 1.11 | 17,974.3 | 0.00 MiB | Ref |
| `m1_cuda_graph` | 531.21 | 652.42 | 21.87 (1.02×) | **1.98** | 18,007.6 | 0.00 MiB | **99.0** |
| **`m1_fp8` (2-Kernel Triton)** | **512.73** | 653.84 | **22.65 (1.06×)** | 17.19 | **13,359.7** | 0.00 MiB | **43.39** |
| `m1_dual_stream` (1-GPU) | 517.97 | **642.58** | 22.91 (1.07×) | 297.46† | 18,104.5 | 0.00 MiB | **99.0** |
| **`m1_disagg_vae` (2-GPU)** | 528.42 | 652.18 | **33.02 (1.55×)** | 200.74† | **12,186.6** | 0.00 MiB | **99.0** |
| **`m1_tiny_vae` (`taew2_2.pth`)** | **171.25** | **302.32** | **58.79 (2.75×)** | **2.80** | 12,955.4 | 0.00 MiB | 26.85 |
| `m2_rolling_fifo` (`M=4`) | 616.67 | 1147.02 | 19.19 | 402.76 | 19,518.4 | 0.00 MiB | 16.23 |

### 3. `Wan2.2-TI2V-5B` 720p HD (`704×1280`, 880 tok/lat, `Wan2.2_VAE` & `taew2_2.pth`)

| Rung | TTFT (ms) | A2F P50 (ms) | Steady FPS | P99 Jitter (ms) | GPU0 Peak VRAM (MiB) | VRAM Drift | PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `m0_sync` | 1227.69 | 1515.73 | 9.48 | 14.15 | 26,204.6 | 0.00 MiB | Ref |
| `m1_cuda_graph` | 1215.43 | 1496.98 | 9.58 (1.01×) | **4.41** | 26,239.5 | 0.00 MiB | **99.0** |
| **`m1_fp8` (2-Kernel Triton)** | **1172.66** | **1429.01** | **9.92 (1.05×)** | **3.18** | **21,591.6** | 0.00 MiB | **44.45** |
| `m1_dual_stream` (1-GPU) | 1172.72 | 1455.98 | 9.97 (1.05×) | 718.53† | 26,337.4 | 0.00 MiB | **99.0** |
| **`m1_disagg_vae` (2-GPU)** | 1196.96 | 1473.51 | **14.88 (1.57×)** | 538.67† | **14,701.9** | 0.00 MiB | **99.0** |
| **`m1_tiny_vae` (`taew2_2.pth`)** | **430.74** | **713.48** | **23.26 (2.45×)** | **5.60** | 16,312.5 | 0.00 MiB | 27.42 |
| `m2_rolling_fifo` (`M=4`) | 1693.24 | 3264.27 | 6.97 | 1237.13 | 29,259.5 | 0.00 MiB | 16.69 |

### Key Systems Insights (Verified on Hardware)

1. **Roofline Turnaround — Why Naive PyTorch FP8 Lost and 2-Kernel Triton FP8 Won**: Eager `x.float().abs().amax()` quantization launched 8 kernels and wrote 4 full FP32 intermediate tensors to HBM per linear layer, making FP8 **6–12% slower** than BF16 (`12.99 / 20.43 / 9.02 FPS`). Replacing it with a zero-intermediate 2-kernel Triton dynamic quantizer (`_amax_scale_kernel` + `_quant_fp8_kernel`, `BLOCK=4096`) flipped `m1_fp8` into a **strict win across all 3 real models** (**`14.81 / 22.65 / 9.92 FPS`** — faster than BF16 CUDA Graphs while saving **`1.3–4.65 GiB`** VRAM at **`43.4–44.5 dB`** PSNR).
2. **Token Compression Inversion (`Wan2.2-5B` beats `Wan2.1-1.3B` at 480p!)**: Despite `3.8×` more parameters, `Wan2.2-5B`'s `4×16×16` VAE emits only **405 tok/lat** vs `Wan2.1-1.3B`'s `4×8×8` **1,560 tok/lat** (`3.85×` fewer tokens → `14.8×` less quadratic self-attention), making 5B **`1.52×` faster** at 480p (`21.35` vs `14.00 FPS`).
3. **Zero-Drift Infinite Horizon (`21/21` runs = `0.00 MiB`)**: Static `[Sink | Ring | Tail]` KV arena + Triton `scatter_kv_chunk` + `O(1)` complex-conjugate `rope_rewind_temporal_` keeps GPU memory flat to the byte across ring wraps and 100-chunk (`1,200`-frame) streams.
4. **BlockCausal (`M=1`) vs. RollingFIFO (`M=4`) Tradeoff**: Quantitatively verified on real weights — `RollingFIFO` pays `1.7×–3.6×` higher Action-to-Frame Latency (because an action injected at chunk `i` must traverse `M=4` progressive-noise slots before emission) and forces dense masked SDPA vs. FlashAttention-2 on `M=1`.

---

## Codebase Map (`2,966` Core Code LOC)

```text
nanolive/                              # 2,966 true code LOC across 22 files (<= 300 LOC/file)
├── config.py                  (191)   # WanConfig, VAEConfig, StreamConfig, EngineConfig, RoPEPolicy
├── context.py                  (71)   # StepMeta (GPU int32 offsets, valid_slots_mask, skip_head)
├── layers/
│   ├── kernels.py              (94)   # Triton scatter_kv_chunk, 2-kernel FP8 quant, O(1) RoPE rewind
│   ├── linear.py              (121)   # PackedQKVLinear + selective W8A8 FP8Linear (_scaled_mm)
│   └── attention.py           (192)   # 3D axial RoPE, FlashAttn/static-mask SDPA, CrossAttnCache
├── models/
│   ├── wan_dit.py             (215)   # Stateless CausalWanDiT (Wan2.1-1.3B & Wan2.2-5B unified)
│   ├── stream_vae.py          (284)   # Stateless StreamingCausalVAEDecoder (32-slot temporal cache)
│   ├── tiny_vae.py            (106)   # Stateless TinyStreamingVAEDecoder (TAEHV / taew2_2.pth)
│   ├── loader.py              (183)   # Direct safetensors/.pt loader (unpacked -> packed QKV)
│   ├── adapters.py             (64)   # Step-0 zero-perturbation ActionConditionAdapter
│   └── text_encoder.py         (33)   # Optional CPU-pinned UMT5-XXL prompt encoder
└── engine/
    ├── kv_cache.py            (229)   # StaticRollingKVCache [Sink|Ring|Tail] + StreamStatePool
    ├── runner.py              (190)   # Dual-variant CUDAGraphRunner (graph_denoise + graph_commit)
    ├── scheduler.py           (190)   # BlockCausalScheduler (M=1) & RollingFIFOScheduler (M=K)
    ├── pipeline.py            (221)   # Sync, 1-GPU DualStream (pin_d2h), 2-GPU Disaggregated VAE
    ├── shm.py                 (106)   # Zero-pickle POSIX /dev/shm relay with leak-free teardown
    ├── session.py             (164)   # StreamSession, ControlQueue, PacingBuffer, StreamTelemetry
    └── engine.py              (247)   # StreamEngine orchestrator (Chunk-0 immediate emit + overlap)
```

---

## Quickstart

```python
from nanolive import ControlEvent, EngineConfig, StreamConfig, StreamEngine, VAEConfig, WanConfig
from nanolive.models import UMT5PromptEncoder

engine = StreamEngine(
    EngineConfig(
        wan=WanConfig.wan22_5b(),
        vae=VAEConfig.wan22(),
        device="cuda:0",
        vae_device="cuda:1",          # "cuda:0" + "dual_stream" (1-GPU) or "cuda:1" + "disaggregated" (2-GPU)
        dtype="bf16",
        quant="fp8",                  # "none" | "fp8" (2-kernel Triton + torch._scaled_mm)
        scheduler="block_causal",     # "block_causal" | "rolling_fifo"
        vae_pipeline="disaggregated", # "sync" | "dual_stream" | "disaggregated"
        use_cuda_graph=True,
        model_path="/path/to/Wan2.2-TI2V-5B/transformer",
        vae_path="/path/to/Wan2.2_VAE.pth",
    ),
    prompt_encoder=UMT5PromptEncoder("/path/to/umt5-xxl", device="cpu"),
)

with engine:
    session = engine.create_session(StreamConfig(height=480, width=864), prompt="A cyberpunk street at night")
    for idx, chunk in enumerate(engine.stream(session, num_chunks=16)):
        if idx == 4:
            session.push_control(ControlEvent(prompt="Heavy snow falling on the neon street"))
```

## Verification & Examples

```bash
# Tier-1 CPU unit, parity, SHM-leak, WebSocket, and AST guardrail suite (29 CPU + 4 CUDA tests)
python -m unittest discover -s tests -v

# Dry-run full 7-rung SLO ablation ladder on CPU
python bench.py --dry-run-cpu --output-json /tmp/dry_run.json

# Streaming MP4 + mid-stream kv_recache demo
python examples/stream_mp4.py --mock-cpu --num-chunks 4 --switch-chunk 2

# Real-time WebSocket interactive server (binary JPEG frames + JSON prompt/action push)
python examples/ws_server.py --mock-cpu --port 8765

# Regenerate the benchmark poster SVG directly from H20Z JSON outputs
python scripts/gen_bench_svg.py /path/to/json_dir assets/h20z_benchmarks.svg
```

## Intentional Non-Goals

- **No TeaCache / TaylorSeer**: Skipping denoising steps across temporal chunks introduces non-stationary temporal flickering and hides interactive control injection.
- **No Ulysses Sequence Parallelism**: At streaming chunk granularity (`1,560`–`4,680` tokens), cross-GPU All-to-All communication adds tail latency; **2-GPU DiT‖VAE disaggregation** delivers `1.48×–1.57×` with zero cross-layer sync.
- **No Weight-Only W4A16**: Streaming DiT at `4,680` tokens is compute-bound on Hopper Tensor Cores; **W8A8 FP8** cuts weight bandwidth AND unlocks 2× Tensor Core peak FLOPs.

## Documentation

- Architecture, contracts, and milestones: [DESIGN.md](./DESIGN.md)
- Engineering standards, hot-path guardrails, and verification gates: [ENGINEERING.md](./ENGINEERING.md)
