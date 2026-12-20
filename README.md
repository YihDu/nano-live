<p align="center">
  <img src="./assets/banner.svg" alt="nano-live" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/YihDu/nano-live/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/YihDu/nano-live/ci.yml?style=flat-square&label=CI&color=2563eb" /></a>
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-334155?style=flat-square&logo=python&logoColor=white" /></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.5%2B-334155?style=flat-square&logo=pytorch&logoColor=white" /></a>
  <a href="https://triton-lang.org/"><img alt="Triton" src="https://img.shields.io/badge/Triton-3.0%2B-2563eb?style=flat-square" /></a>
  <a href="#benchmark"><img alt="H20Z Benchmark" src="https://img.shields.io/badge/H20Z-64.8_FPS_480p_%7C_25.6_FPS_720p-2563eb?style=flat-square" /></a>
  <a href="./LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" /></a>
</p>

<p align="center">
  <a href="#demo">Demo</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmark">Benchmarks</a> ·
  <a href="./DESIGN.md">Design Doc</a>
</p>

`nano-live` is a lightweight streaming video inference engine built from scratch in ~3,000 lines of PyTorch and Triton. It runs official **Wan2.1-1.3B** and **Wan2.2-5B** weights chunk-by-chunk without depending on `diffusers`, `vLLM`, or `SGLang`, keeping the codebase small enough to read in an afternoon while implementing the core optimizations needed for real-time interactive streaming.

## Key Features

- **Readable codebase**: ~2,990 lines of core code (`<= 300` LOC per file) covering causal DiT, streaming 3D VAE, Tiny VAE, and direct weight loading.
- **Constant-memory streaming KV cache**: Pre-allocated rolling KV cache (`Sink + Ring + Active`) with Triton scatter writes and in-place `O(1)` temporal RoPE rewind (`0.00 MiB` memory drift over 1,200 frames).
- **Low-latency GPU execution**: Dual CUDA Graphs (denoise pass + KV write pass) with zero host syncs inside the hot loop, a 2-kernel Triton dynamic FP8 linear layer, and `TP=2/4` Tensor Parallelism (with exact distributed full-dim Wan QK-RMSNorm).
- **Overlapped & split VAE decoding**: Run VAE on a second CUDA stream (1 GPU), offload it to a second GPU over P2P / POSIX shared memory, or swap in a lightweight streaming decoder (`TAEW22`).
- **Interactive controls**: Mid-stream prompt switching (cross-attention KV refresh while keeping sink frames), camera/action conditioning hooks, session forking, and MP4 / WebSocket serving examples.

## Demo

End-to-end 4-step block-causal streaming rollout generated directly by `nano-live` with official [`LongLive-1.3B`](https://huggingface.co/Efficient-Large-Model/LongLive-1.3B) weights (`strict=True`, `480×832`, 8 chunks = 93 frames across KV ring wraps, `CUDA Graphs`):

<p align="center">
  <img src="./assets/demo_longlive.gif" alt="LongLive-1.3B 4-step streaming rollout" width="520" />
</p>

Visual parity across **BF16 3D VAE**, **2-Kernel Triton W8A8 FP8**, and **TAEW21 Tiny Streaming VAE** on the same 93-frame rollout:

![LongLive-1.3B visual parity: BF16 vs Triton FP8 vs TAEW21](./assets/demo_longlive_quality.jpg)

## Installation

Requires Python 3.10+ and PyTorch 2.5+ with CUDA (CPU dry-run mode is supported for testing).

```bash
git clone https://github.com/YihDu/nano-live.git
cd nano-live
pip install -e .

# Optional extras: FlashAttention-2, MP4 export, WebSocket server
pip install -e ".[flash,bench,server]"
```

## Model Download

Download official Wan weights (and optionally `taew2_2.pth` for the fast tiny VAE):

```bash
# Wan2.1-T2V-1.3B (480p)
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir ./weights/Wan2.1-T2V-1.3B

# Wan2.2-TI2V-5B (480p / 720p)
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B \
  --local-dir ./weights/Wan2.2-TI2V-5B
```

## Quick Start

### Python API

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
        model_path="./weights/Wan2.2-TI2V-5B/transformer",
        vae_path="./weights/Wan2.2-TI2V-5B/Wan2.2_VAE.pth",
    ),
    prompt_encoder=UMT5PromptEncoder(
        "./weights/Wan2.2-TI2V-5B/text_encoder",
        tokenizer_path="./weights/Wan2.2-TI2V-5B/tokenizer",
        device="cpu",
    ),
)

with engine:
    session = engine.create_session(StreamConfig(height=480, width=864), prompt="A rainy neon street at night")
    for idx, chunk in enumerate(engine.stream(session, num_chunks=16)):
        if idx == 4:
            session.push_control(ControlEvent(prompt="Heavy snow falling on the neon street"))
        # chunk.frames: [1, 3, T, H, W] in [-1, 1]
```

### CLI Examples

```bash
# Stream to MP4 with a mid-stream prompt switch (add --mock-cpu to test without a GPU)
python examples/stream_mp4.py --mock-cpu --num-chunks 4 --switch-chunk 2

# Start an interactive WebSocket server (raw RGB frames + live JSON prompt/action push)
# Open examples/ws_client.html in a browser to view the stream and switch prompts live
python examples/ws_server.py --mock-cpu --port 8765
```

## Architecture

Each chunk runs through a fixed-shape DiT CUDA Graph backed by a pre-allocated rolling KV cache, then hands its clean latent directly to an asynchronous streaming VAE decoder:

![Architecture](./assets/architecture.svg)

![Pipeline Timeline](./assets/pipeline_timeline.svg)

See [DESIGN.md](./DESIGN.md) for module contracts and [ENGINEERING.md](./ENGINEERING.md) for hot-path invariants.

## Benchmark

**Test setup**: NVIDIA H20Z (144 GB), PyTorch 2.7.1 + CUDA 12.6, Triton 3.3.1, BF16, 4 denoising steps, 3 latent frames (12 pixel frames) per chunk, 3 sink frames, 9 window frames.

| Model & Resolution | Configuration | Throughput | First Frame | Prompt Switch | GPU 0 Memory | PSNR |
|---|---|---:|---:|---:|---:|---:|
| **Wan2.2-5B (480p)** | Eager baseline | 21.4 FPS | 542 ms | 674 ms | 17.6 GB | Ref |
| | + CUDA Graph | 22.0 FPS | 527 ms | 653 ms | 17.6 GB | 99.0 dB |
| | + Triton FP8 | 22.9 FPS | 509 ms | 649 ms | 13.0 GB | 43.9 dB |
| | + Split VAE (2 GPUs) | **35.0 FPS (1.64×)** | 490 ms | 667 ms | 11.8 GB | **99.0 dB** |
| | + FP8 + Split VAE (2 GPUs) | **35.1 FPS (1.65×)** | 473 ms | 658 ms | **7.2 GB** | 43.8 dB |
| | + Tiny VAE (`taew2_2`) | 59.2 FPS (2.76×) | 170 ms | **294 ms** | 12.6 GB | 27.8 dB |
| | **+ FP8 + Tiny VAE (1 GPU)** | **64.8 FPS (3.03×)** | **157 ms** | 312 ms | **8.1 GB** | 27.6 dB |
| **Wan2.2-5B (720p)** | Eager baseline | 9.6 FPS | 1215 ms | 1500 ms | 25.6 GB | Ref |
| | + Triton FP8 | 9.9 FPS | 1160 ms | 1414 ms | 21.1 GB | 43.3 dB |
| | + Split VAE (2 GPUs) | **16.0 FPS (1.68×)** | 1189 ms | 1723 ms | 14.2 GB | **99.0 dB** |
| | + FP8 + Split VAE (2 GPUs) | **16.1 FPS (1.68×)** | 1158 ms | 1413 ms | **9.7 GB** | 43.4 dB |
| | + Tiny VAE (`taew2_2`) | 23.4 FPS (2.45×) | **426 ms** | 708 ms | 15.9 GB | 27.5 dB |
| | **+ FP8 + Tiny VAE (1 GPU)** | **25.6 FPS (2.68×)** | 681 ms | **649 ms** | **11.4 GB** | 27.5 dB |
| **Wan2.1-1.3B (480p)** | Eager baseline | 14.2 FPS | 824 ms | 1112 ms | 11.6 GB | Ref |
| | + Triton FP8 | 14.8 FPS | 798 ms | 1067 ms | 10.4 GB | 42.8 dB |
| | + Split VAE (2 GPUs) | 21.4 FPS (1.50×) | **710 ms** | **979 ms** | 6.9 GB | **99.0 dB** |
| | **+ FP8 + Split VAE (2 GPUs)** | **22.1 FPS (1.55×)** | 799 ms | 1064 ms | **5.6 GB** | 40.2 dB |

![Benchmarks](./assets/h20z_benchmarks.svg)

### Tensor Parallelism & Multi-Stream Scaling (NVIDIA H20Z)

| Experiment | Setup | Throughput | Rank-0 Memory | Takeaway |
|---|---|---:|---:|---|
| **TP=2 + Split VAE** | Wan2.2-5B 720p, 3D VAE (3 GPUs) | 16.4 FPS | **5.1 GB** (FP8) | Hits 3D VAE floor (~730 ms); cuts per-GPU VRAM 5× |
| **TP=4 (NVLink)** | Wan2.2-5B 720p, Tiny VAE (4 GPUs) | 25.1 FPS | **4.3 GB** (FP8) | 750 all-reduces/chunk offset GEMM split; best for VRAM sharding |
| **Batch Scaling (`B=2`)** | Wan2.2-5B 480p, FP8 + Tiny (1 GPU) | **33.8 × 2 = 67.5 FPS** | 10.9 GB | 2 concurrent >30 FPS streams on 1 GPU |
| **Batch Scaling (`B=8`)** | Wan2.2-5B 480p, FP8 + Tiny (1 GPU) | 8.9 × 8 = 71.5 FPS | 28.8 GB | Compute-bound at `B=1` (+11% total gain across 8× batch) |

Reproduce locally:

```bash
# Quick CPU dry-run
python bench.py --dry-run-cpu

# Real GPU benchmark (2 GPUs for split VAE)
python bench.py --preset wan22_5b --height 480 --width 864 \
  --model-path ./weights/Wan2.2-TI2V-5B/transformer \
  --vae-path ./weights/Wan2.2-TI2V-5B/Wan2.2_VAE.pth \
  --vae-device cuda:1
```

## Supported Models

| Component | Supported Checkpoints | Notes |
|---|---|---|
| **DiT** | `Wan2.1-T2V-1.3B`, `LongLive-1.3B`, `Wan2.2-TI2V-5B` | Direct `.safetensors` / `.pt` loading (`strict=True`), packed QKV |
| **3D VAE** | `Wan2.1_VAE.pth` (16-ch), `Wan2.2_VAE.pth` (48-ch) | Stateful chunk-wise 3D causal decoding |
| **Tiny VAE** | `taew2_1.pth`, `taew2_2.pth` (`madebyollin/taehv`) | Drop-in fast streaming decoder |
| **Text Encoder** | UMT5-XXL (`transformers`) | Optional CPU-pinned prompt encoder |

<details>
<summary><strong>Codebase Map (~2,966 LOC across 22 files)</strong></summary>

```text
nanolive/
├── config.py, context.py          # configs and per-step device metadata
├── layers/
│   ├── kernels.py                 # Triton KV scatter, 2-kernel FP8 quant, RoPE rewind
│   ├── linear.py, attention.py    # packed QKV, FP8 linear, 3D RoPE, masked SDPA
├── models/
│   ├── wan_dit.py, loader.py      # Wan2.1 / Wan2.2 DiT and checkpoint loader
│   ├── stream_vae.py, tiny_vae.py # streaming 3D VAE and TAEHV decoder
│   └── adapters.py, text_encoder.py
└── engine/
    ├── kv_cache.py, runner.py     # rolling KV slab and dual CUDA Graphs
    ├── scheduler.py, session.py   # block-causal / FIFO schedulers, live controls
    ├── pipeline.py, shm.py        # 1-GPU stream and 2-GPU SHM VAE pipelines
    └── engine.py                  # top-level StreamEngine
```

</details>

## Testing

```bash
# Runs 31 CPU unit/parity/TP/SHM-leak/static-guardrail tests (+ 5 CUDA tests when a GPU is available)
python -m unittest discover -s tests -v
```

## Acknowledgements

This project takes inspiration from [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm), [Mini-SGLang](https://github.com/sgl-project/mini-sglang), [Wan2.1 / Wan2.2](https://github.com/Wan-Video/Wan2.2), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), [LongLive](https://github.com/NVlabs/LongLive), [StreamDiffusionV2](https://github.com/chenfengxu714/StreamDiffusionV2), and [TAEHV](https://github.com/madebyollin/taehv).

## License

MIT
