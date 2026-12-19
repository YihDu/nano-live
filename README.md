# nano-live

A minimal (`<= 3,000` core code LOC) **real-time streaming video generation & interactive world-model inference engine** built from scratch in PyTorch and Triton — inspired by `nano-vllm`, `vLLM-Omni`, `SGLang Diffusion`, `Self-Forcing`, `LongLive`, and `StreamDiffusionV2`.

> **Current Status**: **M0, M1, M2, and M3 tooling complete** (`nanolive/` core, `bench.py`, `examples/stream_mp4.py`, `examples/ws_server.py`, and full Tier-1 CPU test suite green). Ready for real GPU checkpoint parity & SLO runs.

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

## Documentation

- Architecture, contracts, and milestones: [DESIGN.md](./DESIGN.md)
- Engineering standards, hot-path guardrails, and verification gates: [ENGINEERING.md](./ENGINEERING.md)
