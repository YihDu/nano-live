# nano-live: Top-Level Architecture Design

> **Status**: v0.2 (Finalized Architecture — M0–M3 Complete, Tier-1 CPU Verified)  
> **Scope**: Minimal, readable, high-performance real-time streaming video generation inference engine (`<= 3,000` core code LOC, `<= 300 LOC`/file).

---

## 1. Vision & Design Philosophy

Modern video generation is shifting from offline full-clip synthesis to **real-time streaming & interactive generation** (`Self-Forcing`, `CausVid`, `LongLive`, `StreamDiffusionV2`, `RollingForcing`, `Matrix-Game 2.0`). Yet existing codebases fall into two extremes:
- **Research repositories** (`13k–25k+ LOC`) tangle training, distillation, logging, and eager inference full of `.clone()` / `.item()` host syncs and blocking VAE decoding.
- **Production frameworks** (`50k–300k+ LOC`, e.g., `SGLang`, `vLLM-Omni`, `LightX2V`, `FastVideo`) bury core systems primitives beneath thick multi-node orchestration layers.
- **Minimal offline engines** (`Rising0321/nano-vllm-omni`, ~1.1k LOC) cover single-clip offline generation only—lacking persistent sessions, causal rolling KV/sinks, streaming 3D VAEs, mid-stream interactivity, and SLO pacing.

**`nano-live`** fills the exact unoccupied niche—**the `nano-vllm` of real-time streaming video & interactive world models**:
1. **Glass-box readability**: Every file maps 1-to-1 to a textbook streaming-video systems primitive (`kv_cache.py`, `session.py`, `scheduler.py`, `runner.py`, `pipeline.py`, `wan_dit.py`, `stream_vae.py`). An engineer can read the entire runtime end-to-end in an afternoon.
2. **Zero framework black-boxes on the hot path**: No `diffusers`, `peft`, `vllm`, or `sglang` inside `nanolive/`. Own every hot-path tensor, static memory slab, CUDA Graph boundary, and cross-stage transport handle.
3. **Pure open-source, public-first**: Default to publicly downloadable, un-gated streaming checkpoints (`LongLive-1.3B` / `Self-Forcing` on `Wan2.1-T2V-1.3B`, runnable on a single 24GB GPU), with native architecture compatibility for `Wan2.2-TI2V-5B` (`LongLive-2.0-5B`, `4×16×16` 48-ch VAE) and interactive action models (`Matrix-Game 2.0`).
4. **Roofline-driven optimization**: Every optimization targets a proven bottleneck in `batch=1`, 1–4 step small-chunk streaming (**Causal 3D VAE decode = 35–55%**, **CPU kernel launch & unfused ops = 10–30%**, **Compute-bound Linear/Attn + KV L2 thrashing**) and rejects low-ROI offline myths.

---

## 2. Requirements

### 2.1 Functional Requirements (FR)

| ID | Requirement | Target Acceptance |
|---|---|---|
| **FR-1** | **From-Scratch Hot-Path Models** | Stateless `CausalWanDiT` (`Wan2.1-1.3B` & `Wan2.2-5B` unified via `WanConfig`, Day-1 per-frame `t: [B, F]` AdaLN, optional `ConditionAdapter` with zero-overhead `None` fast path), externalized-state `StreamingCausalVAEDecoder` (`Wan2.1` 16-ch & `Wan2.2` 48-ch + swappable `LightVAE`/`TAEHV` protocol), and direct `safetensors`/`.pt` weight loader with packed `QKVLinear`. Zero `diffusers`/`peft` in `nanolive/`. |
| **FR-2** | **Static Rolling KV Arena & Multi-Bank StatePool** | Pre-allocated `[2, L, B, total_slots, H, D]` static slab partitioned into `[Sink \| Ring \| WorkingTail]` (+ optional `anchor_slots`), in-place Triton `scatter_kv_chunk` writes, zero `clone()`/`torch.cat`, named multi-bank `StreamStatePool` (`self_attn`, `cross_attn`, optional plugin banks), dual **`RoPEPolicy`** (`POST_ROPE_REWIND` solving the Wan 1024-frame cliff + `PRE_ROPE_RELATIVISTIC`), and LongLive `kv_recache()`. |
| **FR-3** | **Unified Dual Streaming Schedules** | Support both **Block-Causal AR + Clean Commit** (`M = 1`, minimum TTFT & Action-to-Frame Latency; M0 flagship) and **Rolling-FIFO / Stream-Batch** (`M = K` with per-frame `t: [B, M*C]`, amortized throughput; M2) sharing 100% of `CausalWanDiT`, `StaticRollingKVCache`, and `Runner`, plus optional Chunk-0 TTFT Boost. |
| **FR-4** | **Zero-Overhead Execution Layer (M1)** | Dual-variant `CUDAGraphRunner` (`graph_denoise` + `graph_commit(skip_head=True)`) sharing one `torch.cuda.graph_pool_handle()`, valid Chunk 0 through Chunk $\infty$, passing `torch.cuda.set_sync_debug_mode("error")`; plus compute-scaling `FP8 W8A8` linears via `torch._scaled_mm`. |
| **FR-5** | **1-GPU Overlap & 2-GPU Disaggregated VAE Pipeline (M1)** | Unified `AsyncVAEPipeline` supporting **Mode A**: single-GPU `dit_stream \|\| vae_stream` (`cuda.Event` + pinned async D2H), and **Mode B**: **2-GPU Disaggregated `GPU0: DiT -> GPU1: Stream-VAE`** over zero-pickle CUDA IPC / POSIX SHM (`put/get/cleanup`) to eliminate SM/HBM contention and frame jitter. |
| **FR-6** | **Interactive Session & Pacing Control Plane** | `StreamSession` owning all mutable state outside `nn.Module`s, `ControlQueue` (timestamped `ControlEvent` with `None` for absent modalities), **`PacingBuffer`** (constant-FPS emission + `drop_stale` / `smooth_cut` preemption), live `update_prompt()` via `kv_recache()`, `fork()`/`reset()`, and 6-metric SLO telemetry (**TTFT, Action-to-Frame Latency, Steady FPS, P99 Jitter, VRAM Drift, PSNR/LPIPS**). |

### 2.2 Non-Functional Requirements (NFR)

- **Code Footprint**: Core package `nanolive/` strictly **`<= 3,000 LOC`** (each file `<= 300 LOC`, excluding blank lines, comments, docstrings, `tests/`, `bench.py`, `examples/`).
- **Numerical Fidelity**: BF16 mode matches official `Self-Forcing` / `LongLive` single-step & rollout output at **`PSNR >= 35 dB`**; chunked `StreamingCausalVAE` matches monolithic decode at **`max_abs_diff < 1e-4`** (FP32).
- **Long-Horizon Memory Invariance**: Continuous generation over `100+` chunks exhibits **`< 1 MiB`** allocated/reserved VRAM drift after warmup.
- **100% CPU-Verifiable Core Invariants**: Every core systems invariant (ring wrap, sink immutability, RoPE rewind, packed-QKV parity, causal-KV attention parity, chunked VAE parity, PacingBuffer preemption, zero forbidden imports) runs deterministically on CPU CI without requiring a GPU.

### 2.3 Explicit Non-Goals (Roofline-Verified Out of Scope)

- **No** multi-node cluster orchestration, K8s/Ray, or RDMA (Mooncake/NIXL) control planes (single-node 1–2 GPU cleanly demonstrates stage disaggregation).
- **No** offline optimizations proven harmful or negative-ROI for 1–4 step small-chunk streaming:
  - **No TeaCache / TaylorSeer / PAB** (breaks 4-step trajectory, compounds AR drift, breaks CUDA Graph);
  - **No 3D block-sparse attention (STA / VSA / Radial)** at 480p small chunks (rolling KV already bounds $N_{kv} \le 15\text{k}$; tile overhead exceeds Amdahl ceiling);
  - **No small-chunk TP / Ulysses SP** on 1.3B–5B (60–120 collectives/step + sub-ridge GEMMs yield negative scaling);
  - **No W4A16 weight-only quant** (`4×8×8` even at 1f has $N_q = 1560$, compute-bound; dequant slows GEMMs down).
- **No** training / distillation code, model zoo sprawl, or heavy WebUI/WebRTC/ffmpeg stacks inside `nanolive/` core (thin WebSocket `/v1/realtime_video/generate` server lives only in `examples/`).

---

## 3. System Architecture & Data Flow

```text
                    +-------------------------------------------+
                    |         User / Interactive Client         |
                    |  engine.create_session(cfg, prompt=...)   |
                    |  for rgb in engine.stream(session, N):... |
                    |  session.push_control(ControlEvent(...))  |
                    +---------------------+---------------------+
                                          |
                          +---------------v---------------+
                          |     StreamSession (State)     |
                          | - StreamStatePool (KV banks)  |
                          | - VAEStreamState (feat_cache) |
                          | - ControlQueue (timestamped)  |
                          | - PacingBuffer (preemption)   |
                          +---------------+---------------+
                                          |
                   +----------------------v----------------------+
                   |      Unified Scheduler (Pluggable)          |
                   |  [A] BlockCausalScheduler (M=1, min A2F)    |
                   |  [B] RollingFIFOScheduler (M=K, max FPS)    |
                   |  + Chunk-0 TTFT Boost                       |
                   +----------------------+----------------------+
                                          | writes StepMeta (static GPU int32)
                                          | & per-frame t: [B, F]
              +---------------------------v---------------------------+
              |       ExecutionRunner (GPU 0, dit_stream)             |
              |  M0: EagerRunner  |  M1: Dual-Variant CUDAGraphRunner |
              |  [CausalWanDiT: PackedQKV / FP8 / FA-with-KVCache]    |
              +------+-----------------------------------------+------+
                     | Triton scatter_kv_chunk                 | record(latent_ready_evt)
                     v                                         | (BEFORE t=0 KV commit!)
      +--------------+--------------+                          v
      |   StaticRollingKVCache      |         +----------------+----------------+
      | [Sink | Ring | WorkingTail] |         |    Cross-Stage Relay (0-Pickle) |
      |  0 clone / 0 cat / 0 sync   |         |  Mode A: 1-GPU cuda.Event       |
      |  RoPEPolicy: Rewind | Rel   |         |  Mode B: 2-GPU CUDA IPC / SHM   |
      |  + LongLive kv_recache()    |         +----------------+----------------+
      +-----------------------------+                          |
                                                               v
                                              +----------------+----------------+
                                              |  StreamingVAE (GPU 0 or GPU 1)  |
                                              |  Wan2.1/2.2 Causal3D | LightVAE |
                                              |  TAEHV + Steady Graph + Pin D2H |
                                              +----------------+----------------+
                                                               |
                                                               v
                                              PacingBuffer -> Yield RGB Chunk
```

---

## 4. Directory Structure & Core LOC Budget

```text
nano-live/
├── DESIGN.md                       # This document (v0.2 living spec)
├── ENGINEERING.md                  # Guardrails, hot-path hygiene, test gates
├── README.md                       # Concise overview, 8-line quickstart, benchmark table
├── pyproject.toml                  # Minimal dependencies
├── bench.py                        # 6-metric SLO ablation ladder + NVTX (M1)
├── examples/
│   ├── stream_mp4.py               # Minimal streaming + live prompt-switch demo (M1/M2)
│   └── ws_server.py                # Thin /v1/realtime_video/generate WebSocket server (M2)
├── tests/                          # 100% CPU-runnable Tier-1 invariant & parity suite
│   ├── test_kv_cache.py            # Ring wrap (65 chunks), sink, RoPE rewind/rel, fork
│   ├── test_stream_vae.py          # Chunked vs monolithic VAE parity (Wan2.1 & Wan2.2)
│   ├── test_wan_dit_and_loader.py  # PackedQKV, per-frame t, skip_head, causal KV parity, loader
│   ├── test_runner_and_fp8.py      # CUDAGraphRunner, selective FP8, flow_shift, VAE loader
│   ├── test_pipeline_and_tiny_vae.py # DualStream, SHM relay 0-leak, Disaggregated, TAEHV parity
│   ├── test_rolling_fifo_and_adapters.py # RollingFIFO rewind/recache/A2F, ActionConditionAdapter
│   ├── test_scheduler_session.py   # E2E M0 loop, PacingBuffer preemption, AST/LOC guardrails
│   └── test_bench_and_examples.py  # bench.py dry-run, stream_mp4.py, ws_server.py protocol
└── nanolive/                       # Core runtime (STRICT BUDGET: <= 3,000 code LOC, <= 300/file)
    ├── __init__.py                 # Public facade exports
    ├── config.py                   # WanConfig (1.3B / 5B), VAEConfig, RoPEPolicy, Stream/EngineConfig
    ├── context.py                  # StepMeta (static GPU int32) + ControlEvent (None when absent)
    ├── engine/
    │   ├── engine.py               # StreamEngine orchestrator + 1-chunk DiT||VAE pipelining
    │   ├── kv_cache.py             # StaticRollingKVCache + StreamStatePool + RoPE rewind + recache
    │   ├── session.py              # StreamSession + ControlQueue + PacingBuffer + SLO telemetry
    │   ├── scheduler.py            # BlockCausalScheduler (M=1) & RollingFIFOScheduler (M=K)
    │   ├── runner.py               # ExecutionRunner + Dual-Variant CUDAGraphRunner (weakref safe)
    │   ├── pipeline.py             # Sync + Mode A 1-GPU Dual-Stream + Mode B 2-GPU Disagg VAE
    │   └── shm.py                  # SharedMemoryRelay (zero-pickle /dev/shm put/get/cleanup)
    ├── layers/
    │   ├── linear.py               # PackedQKVLinear + FP8Linear (torch._scaled_mm) + quantizer
    │   ├── kernels.py              # Triton scatter_kv_chunk & rope_rewind (+ CPU fallback)
    │   └── attention.py            # 3D Wan RoPE, flash_attn_with_kvcache/static SDPA, CrossAttn
    └── models/
        ├── loader.py               # meta init + direct DiT/VAE/TAEHV loaders & QKV packing
        ├── wan_dit.py              # Stateless CausalWanDiT (1.3B & 5B, per-frame t, hooks)
        ├── stream_vae.py           # Stateless StreamingCausalVAEDecoder (Wan2.1 & Wan2.2)
        ├── tiny_vae.py             # Stateless TinyStreamingVAEDecoder (TAEHV/TAEW22 compatible)
        ├── adapters.py             # Reference Step-0 zero-perturbation ActionConditionAdapter
        └── text_encoder.py         # Cold-path lazy UMT5PromptEncoder
```

---

## 5. Core Contracts & Invariants

### 5.1 Unified `WanConfig` (1.3B Flagship + 5B Compatible)

| Field | `Wan2.1-T2V-1.3B` (M0 Flagship: `LongLive-1.3B` / `Self-Forcing`) | `Wan2.2-TI2V-5B` (M2 Extension: `LongLive-2.0-5B`) |
|---|---:|---:|
| `num_layers` / `dim` / `ffn_dim` | `30` / `1536` / `8960` | `30` / `3072` / `14336` |
| `num_heads` / `head_dim` | `12` / `128` | `24` / `128` |
| `in_dim` / `out_dim` / `patch_size` | `16` / `16` / `(1, 2, 2)` | `48` / `48` / `(1, 2, 2)` |
| VAE compression (`T×H×W`) | `4×8×8` (`Wan2.1_VAE`, 16-ch) | `4×16×16` (`Wan2.2_VAE`, 48-ch, `patch_size=2`) |
| Resolution & tokens/latent | `480×832` $\to$ `30×52 = 1,560` tok/lat | `704×1280` $\to$ `22×40 = 880` tok/lat (`480×864` $\to$ `405`) |

### 5.2 `StepMeta` Contract (Zero Host Sync Inside Graph)

```python
@dataclass
class StepMeta:
    write_offset: torch.Tensor      # [B] int32 — token offset where scatter_kv_chunk writes
    attn_seqlens: torch.Tensor      # [B] int32 — valid KV length passed to attention
    frame_indices: torch.Tensor     # [B, F] int64 — logical frame indices for RoPE
    grid_thw: tuple[int, int, int]  # (F_active, H_p, W_p)
    valid_hist_tokens: int = 0      # CPU mirror for state inspection only
    is_commit: bool = False         # Static variant selector (denoise vs commit(skip_head))
    skip_head: bool = False         # Skip final Head projection during clean KV commit pass
```

### 5.3 `StaticRollingKVCache` Three-State Transition Table & Dual `RoPEPolicy`

Physical buffer shape per layer: `[2, B, total_slots, H, D]` where `total_slots = sink_tokens + ring_tokens + chunk_tokens`.

| Phase | `write_offset` | `attn_seqlens` | Cursor Update |
|---|---|---|---|
| **Ramp-up** (`valid_hist < sink + ring`) | `valid_hist` | `valid_hist + chunk_tokens` | Advance `valid_hist += chunk_tokens` **only on commit** |
| **Steady Denoise** (steps $1 \dots S$) | `sink + ring` (`WorkingTail`) | `sink + ring + chunk_tokens` | None (tail overwritten in-place each step; past KV read-only) |
| **Steady Commit** ($t = t_{\text{ctx}}$, `skip_head=True`) | `sink + ring_head` (oldest ring slot) | `sink + ring` | Advance `ring_head = (ring_head + chunk_tokens) % ring_tokens` |

- **`RoPEPolicy.POST_ROPE_REWIND` (default for `Self-Forcing` / `LongLive-1.3B`)**: Keys are rotated before caching; when `logical_frame + chunk_frames >= t_refresh` (preventing Wan's 1024-frame cliff), non-sink ring slots `[sink : sink + ring]` undergo an $O(1)$ in-place complex phase shift by `freqs_t[-delta]` while preserving sink slots at `[0 .. sink_frames - 1]`.
- **`RoPEPolicy.PRE_ROPE_RELATIVISTIC`**: Stores un-roped `K` in the ring and applies window-relative temporal indices on read (exact compatibility with relativistic/EchoRoPE checkpoints and non-contiguous keyframe anchor retrieval).
- **`kv_recache(new_context, clean_latents)`**: Invalidates `CrossAttnCache`, preserves global sink slots `[0 : sink]` under write-protection, and refreshes non-sink rolling slots `[sink : ...]` via one `t = context_noise` forward conditioned on the new prompt.

### 5.4 Externalized `VAEStreamState` & Exact Chunk Boundary Mapping

`StreamingCausalVAEDecoder` holds **zero mutable state** on `self`. All per-`CausalConv3d` temporal caches (`CACHE_T = 2`) plus the Frame-0 `'Rep'` upsample sentinel live in `VAEStreamState`. Decoding `C` latent frames yields:
- **Chunk 0** (fresh state): `1 + 4 * (C - 1)` pixel frames (e.g., `C = 3` $\to$ `9` frames; `C = 1` $\to$ `1` frame).
- **Subsequent chunks**: `4 * C` pixel frames (e.g., `C = 3` $\to$ `12` frames; `C = 1` $\to$ `4` frames).

---

## 6. Milestones & Benchmark Ablation Matrix

| Milestone | Scope | Hard Verification Gate |
|---|---|---|
| **M0 — Clean Glass-Box Core (Current)** | `config`, `context`, `layers/{kernels,linear,attention}`, `engine/{kv_cache,session,scheduler,runner,pipeline}`, `models/{wan_dit,stream_vae,loader}`, full CPU CI suite | 1) All Tier-1 CPU unit & parity tests green (Ring wrap 60+ chunks, sink protection, RoPE rewind/rel, VAE chunk vs full `< 1e-4`, causal KV attention parity, QKV packing loader, PacingBuffer preemption, `kv_recache`, zero forbidden imports);<br>2) GPU parity on `Self-Forcing` / `LongLive-1.3B`: **`PSNR >= 35 dB`**, **100+ chunks `< 1 MiB` VRAM drift**. |
| **M1 — Single-GPU Stack + 2-GPU Disagg** | Dual-variant `CUDAGraphRunner` (`sync_debug="error"`), `FP8Linear` (`_scaled_mm`), Mode A 1-GPU dual-stream + Mode B **2-GPU Disaggregated `DiT -> VAE`**, `LightVAE`/`TAEHV` adapter, `bench.py` | Complete 6-metric SLO ablation table + `nsys --cuda-graph-trace=node` timeline proving zero CPU launch bubbles and overlapped VAE execution. |
| **M2 — Interactivity & Dual-Paradigm** | `RollingFIFOScheduler` (`M = K`, per-frame `t`), live prompt-switch + A2F latency benchmark (`BlockCausal` vs `RollingFIFO`), `examples/ws_server.py`, second public checkpoint (`Matrix-Game 2.0` or `LongLive-2.0-5B`) | Smooth mid-stream prompt transition + published README ablation table & Roofline analysis. |

### Target `bench.py` 6-Metric SLO Scorecard
1. `Official Eager Baseline` (`Self-Forcing` / `LongLive-1.3B`)
2. `nano-live M0` (Zero-copy Ring KV + Packed QKV + Cross-Attn Cache)
3. `+ Dual-Variant CUDAGraph` (`denoise` + `commit(skip_head=True)`)
4. `+ FP8 W8A8` (`torch._scaled_mm`)
5. `+ Mode A: 1-GPU Dual-Stream Async VAE` (`dit_stream || vae_stream`)
6. `+ Mode B: 2-GPU Disaggregated Pipeline` (`GPU0: DiT -> GPU1: Stream-VAE`)
7. `+ LightVAE / TAEHV` (Quality vs. Latency Pareto point)
8. `BlockCausal (M=1)` vs. `RollingFIFO (M=K)` (A2F Latency vs. Steady FPS frontier)

Metrics logged per row: **TTFT (ms)**, **Action-to-Frame Latency (ms)**, **Steady FPS**, **P99 Frame Jitter (ms)**, **Peak VRAM & 100-Chunk Drift (MiB)**, **PSNR / LPIPS vs. BF16 Reference**.

---

## 7. Change Log

| Date | Version | Summary |
|---|---|---|
| 2026-12-16 | v0.1 | Initial top-level architecture, contracts, and M0–M2 gates. |
| 2026-12-18 | v0.2 | Incorporated 4-way deep research: Day-1 per-frame `t:[B,F]` for unified AR/Rolling-FIFO, dual `RoPEPolicy`, multi-bank `StreamStatePool`, `PacingBuffer` + A2F latency, M1 2-GPU Disaggregated `DiT -> VAE`, and Wan2.1/2.2 dual-VAE parity contract. |
