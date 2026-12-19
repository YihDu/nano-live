# nano-live

A lightweight real-time streaming video inference engine built from scratch in ~3,000 lines of PyTorch and Triton.

Inspired by `nano-vllm`, `Self-Forcing`, `LongLive`, and `StreamDiffusionV2`, `nano-live` runs official **Wan2.1-1.3B** and **Wan2.2-5B** weights with zero external inference frameworks (`no diffusers / vLLM / SGLang`).

![Architecture](./assets/architecture.svg)

## Features

- **Readable core (~2,966 LOC, `<= 300` LOC per file)**: From-scratch causal Wan DiT, streaming 3D Causal VAE, and Tiny VAE (`taew2_2.pth`) with direct `.safetensors`/`.pt` weight loading.
- **Constant-memory long-horizon generation**: Pre-allocated rolling KV cache (`Sink + Ring + Active`) with Triton scatter writes and in-place `O(1)` temporal RoPE phase rewind (`0.00 MiB` memory growth over 1,200 frames).
- **Low-latency GPU execution**: Dual CUDA Graphs (denoise pass + clean KV write pass) with zero host syncs inside the hot loop, plus a 2-kernel Triton dynamic FP8 linear layer.
- **Overlapped & split VAE decoding**: Run VAE on a second CUDA stream (1 GPU), split it onto a second GPU over P2P / POSIX shared memory, or swap in a tiny streaming decoder (`TAEW22`).
- **Interactive streaming**: Mid-stream prompt switching (cross-attention KV refresh while keeping sink frames), camera/action conditioning hooks, session forking, and MP4 / WebSocket examples.

## Pipeline Overlap

![Pipeline Timeline](./assets/pipeline_timeline.svg)

## Benchmarks (NVIDIA H20Z, BF16, 4 Steps)

Measured end-to-end (`3` latent frames / `12` pixel frames per chunk, `3` sink frames, `9` window frames) on official pretrained checkpoints:

![H20Z Benchmarks](./assets/h20z_benchmarks.svg)

### Wan2.2-TI2V-5B (`480×864`, 405 tokens/frame)

| Configuration | Throughput | First Frame | Prompt Switch | GPU 0 Memory | Quality (PSNR) |
|---|---:|---:|---:|---:|---:|
| Eager baseline | 21.4 FPS | 544 ms | 672 ms | 17.6 GB | Ref |
| + CUDA Graph | 21.9 FPS | 531 ms | 652 ms | 17.6 GB | 99.0 dB |
| + Triton FP8 | 22.7 FPS | 513 ms | 654 ms | 13.0 GB | 43.4 dB |
| + Async VAE (1 GPU) | 22.9 FPS | 518 ms | 643 ms | 17.7 GB | 99.0 dB |
| **+ Split VAE (2 GPUs)** | **33.0 FPS (1.55×)** | 528 ms | 652 ms | **11.9 GB** | **99.0 dB** |
| **+ Tiny VAE (`taew2_2`)** | **58.8 FPS (2.75×)** | **171 ms** | **302 ms** | 12.7 GB | 26.9 dB |
| Rolling FIFO (4-chunk window) | 19.2 FPS | 617 ms | 1147 ms | 19.1 GB | 16.2 dB |

### Wan2.2-TI2V-5B (`704×1280` 720p, 880 tokens/frame)

| Configuration | Throughput | First Frame | Prompt Switch | GPU 0 Memory | Quality (PSNR) |
|---|---:|---:|---:|---:|---:|
| Eager baseline | 9.5 FPS | 1228 ms | 1516 ms | 25.6 GB | Ref |
| + CUDA Graph | 9.6 FPS | 1215 ms | 1497 ms | 25.6 GB | 99.0 dB |
| + Triton FP8 | 9.9 FPS | 1173 ms | 1429 ms | 21.1 GB | 44.5 dB |
| + Async VAE (1 GPU) | 10.0 FPS | 1173 ms | 1456 ms | 25.7 GB | 99.0 dB |
| **+ Split VAE (2 GPUs)** | **14.9 FPS (1.57×)** | 1197 ms | 1474 ms | **14.4 GB** | **99.0 dB** |
| **+ Tiny VAE (`taew2_2`)** | **23.3 FPS (2.45×)** | **431 ms** | **713 ms** | 15.9 GB | 27.4 dB |

### Wan2.1-T2V-1.3B (`480×832`, 1,560 tokens/frame)

| Configuration | Throughput | First Frame | Prompt Switch | GPU 0 Memory | Quality (PSNR) |
|---|---:|---:|---:|---:|---:|
| Eager baseline | 14.0 FPS | 828 ms | 1098 ms | 11.6 GB | Ref |
| + CUDA Graph | 14.4 FPS | 809 ms | 1083 ms | 11.6 GB | 99.0 dB |
| + Triton FP8 | 14.8 FPS | 798 ms | 1083 ms | 10.4 GB | 44.1 dB |
| + Async VAE (1 GPU) | 15.1 FPS | 759 ms | 1035 ms | 11.7 GB | 99.0 dB |
| **+ Split VAE (2 GPUs)** | **20.8 FPS (1.48×)** | **712 ms** | **983 ms** | **7.0 GB** | **99.0 dB** |

### Notes

- **Why FP8 needed a Triton kernel**: Naive PyTorch dynamic quantization (`x.float().abs().amax()`) writes multiple FP32 intermediate tensors to HBM and ran 6–12% slower than BF16. Fusing scale reduction and FP8 casting into two Triton kernels reversed the result across all three workloads while saving 1.2–4.6 GB of memory.
- **Why 5B is faster than 1.3B at 480p**: Wan2.2 uses a `4×16×16` VAE (405 tokens/frame) versus Wan2.1's `4×8×8` VAE (1,560 tokens/frame), reducing self-attention work by ~15×.
- **Memory stability**: Over 100 consecutive chunks (1,200 pixel frames) on Wan2.1-1.3B, peak memory stays flat at 11.7 GB with `0.00 MiB` drift.

## Quickstart

```python
from nanolive import ControlEvent, EngineConfig, StreamConfig, StreamEngine, VAEConfig, WanConfig
from nanolive.models import UMT5PromptEncoder

engine = StreamEngine(
    EngineConfig(
        wan=WanConfig.wan22_5b(),
        vae=VAEConfig.wan22(),
        device="cuda:0",
        vae_device="cuda:1",          # use "cuda:0" + "dual_stream" for 1 GPU
        dtype="bf16",
        quant="fp8",                  # "none" | "fp8"
        vae_pipeline="disaggregated", # "sync" | "dual_stream" | "disaggregated"
        use_cuda_graph=True,
        model_path="/path/to/Wan2.2-TI2V-5B/transformer",
        vae_path="/path/to/Wan2.2_VAE.pth",
    ),
    prompt_encoder=UMT5PromptEncoder("/path/to/umt5-xxl", device="cpu"),
)

with engine:
    session = engine.create_session(StreamConfig(height=480, width=864), prompt="A rainy neon street at night")
    for i, chunk in enumerate(engine.stream(session, num_chunks=16)):
        if i == 4:
            session.push_control(ControlEvent(prompt="Heavy snow falling on the neon street"))
```

## Layout

```text
nanolive/
├── config.py, context.py          # configs and per-step device metadata
├── layers/
│   ├── kernels.py                 # Triton KV scatter, FP8 quant, RoPE rewind
│   ├── linear.py, attention.py    # packed QKV, FP8 linear, 3D RoPE, masked SDPA
├── models/
│   ├── wan_dit.py, loader.py      # Wan2.1 / Wan2.2 DiT and checkpoint loader
│   ├── stream_vae.py, tiny_vae.py # streaming 3D VAE and TAEHV decoder
│   └── adapters.py, text_encoder.py
└── engine/
    ├── kv_cache.py, runner.py     # rolling KV slab and dual CUDA Graphs
    ├── scheduler.py, session.py   # block-causal / FIFO schedulers, controls
    ├── pipeline.py, shm.py        # 1-GPU stream and 2-GPU SHM VAE pipelines
    └── engine.py                  # top-level StreamEngine
```

## Running Tests & Benchmarks

```bash
# Unit, parity, SHM-leak, and static guardrail tests (29 CPU + 4 CUDA)
python -m unittest discover -s tests -v

# Full benchmark ladder (use --dry-run-cpu on CPU-only machines)
python bench.py --dry-run-cpu

# Streaming MP4 and WebSocket demos
python examples/stream_mp4.py --mock-cpu --num-chunks 4 --switch-chunk 2
python examples/ws_server.py --mock-cpu --port 8765
```

See [DESIGN.md](./DESIGN.md) and [ENGINEERING.md](./ENGINEERING.md) for architecture details and code constraints.
