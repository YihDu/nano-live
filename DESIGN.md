# nano-live: Top-Level Architecture Design

> **Status**: v0.1 (Draft — Living Document)  
> **Scope**: Minimal, readable, high-performance real-time streaming video generation inference engine (~1,800–2,200 core LOC).

---

## 1. Vision & Design Philosophy

Modern video generation is shifting from offline full-clip synthesis to **real-time streaming & interactive generation** (`Self-Forcing`, `CausVid`, `LongLive`, `StreamDiffusionV2`, `Matrix-Game`). Yet existing codebases fall into two extremes:
- **Research repositories** (`13k–16k+ LOC`) tangle training, distillation, logging, and eager inference full of `.clone()` / `.item()` host syncs and blocking VAE decoding.
- **Production frameworks** (`50k–300k+ LOC`, e.g., `SGLang`, `vLLM-Omni`, `LightX2V`) bury core systems primitives beneath thick multi-node orchestration layers.

**`nano-live`** follows the philosophy of `nano-vllm`:
1. **Glass-box readability**: Every file maps 1-to-1 to a textbook streaming-video systems concept (`kv_cache.py`, `scheduler.py`, `runner.py`, `async_vae.py`, `wan_dit.py`, `stream_vae.py`). An engineer should be able to read the entire runtime end-to-end in an afternoon.
2. **Zero framework black-boxes on the hot path**: No `diffusers` or `peft` inside the inference loop. Own every hot-path tensor, memory slab, CUDA Graph boundary, and CUDA stream event.
3. **General & public-first**: Default to publicly downloadable, un-gated open-source checkpoints (`gdhe17/Self-Forcing` on `Wan2.1-T2V-1.3B`, runnable on a single 24GB GPU; architecture-compatible with `Wan2.2-5B` / `LongLive-2.0-5B`). No hardcoding to private research models.
4. **Profiler-driven optimization**: Every optimization targets a measured bottleneck in `batch=1`, 1–4 step, small-chunk streaming (HBM weight/KV bandwidth, Python CPU launch overhead, blocking 3D VAE decode) and must pass numerical parity checks.

---

## 2. Requirements

### 2.1 Functional Requirements (FR)

| ID | Requirement | Target Acceptance |
|---|---|---|
| **FR-1** | **From-Scratch Hot-Path Models** | Clean PyTorch `CausalWanDiT` (`1.3B` & `5B` via `WanConfig`), externalized-state `StreamingCausalVAEDecoder` (+ optional `TAEHV`), and direct `safetensors`/`.pt` weight loader with packed `QKVLinear`. Zero `diffusers` imports in `nanolive/`. |
| **FR-2** | **Static Rolling KV Arena** | Pre-allocated `[2, L, B, total_slots, H, D]` static slab partitioned into `[Sink \| Ring \| WorkingTail]`, in-place Triton `scatter_kv_chunk` writes, zero `clone()` / `torch.cat`, Cross-Attn KV caching, and infinite-horizon RoPE handling (periodic in-place temporal rewind or un-roped window-relative RoPE). |
| **FR-3** | **Unified Dual Streaming Schedules** | Support both **Block-Causal + Clean Commit** (`Self-Forcing` / `LongLive`) and **Stream-Batch Diagonal Queue** (`StreamDiffusionV2`) via swappable `Scheduler` classes sharing 100% of the same `CausalWanDiT`, `RollingKVCache`, and `Runner`. |
| **FR-4** | **Zero-Overhead Execution Layer** | Dual-variant `CUDAGraph` (`graph_denoise` + `graph_commit(skip_head=True)`) sharing one `torch.cuda.graph_pool_handle()`, valid from Chunk 0 through Chunk $\infty$ with zero recaptures; optional Hopper/Ada `FP8 W8A8` linears via `torch._scaled_mm`. |
| **FR-5** | **End-to-End Async Overlap** | Single-GPU dual-stream pipeline (`dit_stream \|\| vae_stream`) synchronized via `cuda.Event`s + `pin_memory` async D2H, hiding chunk $t$'s 3D VAE decode behind chunk $t$'s KV commit and chunk $t+1$'s DiT denoising. |
| **FR-6** | **Interactive Session Primitives** | `StreamSession` owning all mutable GPU state outside `nn.Module`s (`KV slot`, `VAEStreamState`, prompt/control queue), supporting live mid-stream `update_prompt()` via **`kv_recache()`** (write-protecting global sink frames) and state `fork()` / `reset()`. |

### 2.2 Non-Functional Requirements (NFR)

- **Code Footprint**: Core package `nanolive/` strictly `<= 2,200 LOC` (excluding `tests/`, `bench.py`, `examples/`).
- **Numerical Fidelity**: BF16 mode matches official `Self-Forcing` single-step & rollout output at **`PSNR >= 35 dB`** (same seed, same prompt, same weights).
- **Long-Horizon Memory Invariance**: Continuous generation over `100+` chunks exhibits **`< 1 MiB`** allocated/reserved VRAM drift after warmup.
- **Fair Cross-Framework Speedup**: Head-to-head `bench.py` on identical GPU + checkpoint beats eager official `Self-Forcing` on **TTFT**, **Steady FPS**, and **P99 Inter-Frame Jitter**.

### 2.3 Explicit Non-Goals (Out of Scope)

To protect `nano-*` clarity and avoid low-ROI detours:
- **No** multi-node cluster orchestration, K8s/Ray, or RDMA (Mooncake/NIXL) control planes.
- **No** offline bidirectional optimizations that hurt 1–4 step small-chunk streaming: **no TeaCache / step-skipping**, **no 3D block-sparse attention (STA/VSA)**, **no small-chunk TP / Ulysses SP**.
- **No** rewriting cold-path or hardware-library primitives: reuse `transformers` (`UMT5EncoderModel` / `AutoTokenizer`), `flash_attn.flash_attn_with_kvcache`, `torch._scaled_mm`, and `safetensors`.
- **No** WebUI, WebRTC frontend, or video muxing inside `nanolive/` (engine yields raw RGB frame tensors; MP4/WebSocket live only in `examples/`).
- **No** private model coupling inside `nanolive/` core (extensibility via optional lightweight `BlockHook` protocol only).

---

## 3. System Architecture & Data Flow

```text
                    +-------------------------------------------+
                    |           User / Interactive Loop         |
                    |  engine.create_session(prompt)            |
                    |  for chunk in session.stream(): ...       |
                    |  session.update_prompt(new_prompt)        |
                    +---------------------+---------------------+
                                          |
                          +---------------v---------------+
                          |     StreamSession (State)     |
                          | - KV cursor / sink / ring idx |
                          | - CrossAttnCache (per prompt) |
                          | - VAEStreamState (feat_cache) |
                          | - Prompt / Event Queue        |
                          +---------------+---------------+
                                          |
                   +----------------------v----------------------+
                   |      Scheduler (Pluggable Strategy)         |
                   |  [A] BlockCausalScheduler (B=1, S + commit) |
                   |  [B] StreamBatchScheduler (B=S, 1 step/tick)|
                   +----------------------+----------------------+
                                          | writes StepMeta (GPU static int32)
              +---------------------------v---------------------------+
              |         CUDAGraphRunner (dit_stream)                  |
              |  graph_denoise(x, t, meta)  |  graph_commit(skip_head)|
              |  [CausalWanDiT: PackedQKV / FP8 / FlashAttn+KVCache]  |
              +------+-----------------------------------------+------+
                     | Triton scatter_kv_chunk                 | record(latent_ready_evt)
                     v                                         | (BEFORE t=0 KV commit!)
      +--------------+--------------+                          v
      |   StaticRollingKVCache      |         +----------------+----------------+
      | [Sink | Ring | WorkingTail] |         |    AsyncVAEDecoder (vae_stream) |
      |  0 clone / 0 cat / 0 sync   |         |  wait(latent_ready_evt)         |
      |  + RoPE Rewind / kv_recache |         |  StreamingCausalVAE / TAEHV     |
      +-----------------------------+         |  uint8 -> pin_memory async D2H  |
                                              +----------------+----------------+
                                                               |
                                                               v
                                                       Yield RGB Chunk
```

---

## 4. Planned Directory Structure & LOC Budget

```text
nano-live/
├── DESIGN.md                       # This document (living architecture spec)
├── ENGINEERING.md                  # Engineering rules, hot-path guardrails, test gates
├── README.md                       # Concise overview, 8-line quickstart, benchmark table
├── pyproject.toml                  # Package metadata & minimal dependencies
├── bench.py                        # Fair ablation & cross-framework benchmark suite
├── examples/
│   └── stream_demo.py              # Minimal streaming + live prompt-switch MP4 demo
├── tests/                          # Fast CPU unit tests (parity, ring wrap, VAE cache)
└── nanolive/                       # Core runtime (STRICT BUDGET: <= 2,200 LOC)
    ├── __init__.py                 # Public facade exports (StreamEngine, StreamConfig)
    ├── config.py           (~ 90)  # WanConfig (1.3B / 5B), StreamConfig, EngineConfig
    ├── context.py          (~ 60)  # StepMeta: static GPU int32 metadata for CUDA Graph
    ├── engine/
    │   ├── kv_cache.py     (~240)  # StaticRollingKVCache + RoPE rewind + CrossAttnCache
    │   ├── session.py      (~170)  # StreamSession (externalized state, fork, recache)
    │   ├── scheduler.py    (~180)  # BlockCausalScheduler & StreamBatchScheduler
    │   ├── runner.py       (~210)  # Dual-variant CUDAGraphRunner + Flow Matching step
    │   └── async_vae.py    (~140)  # Dual-stream dit||vae overlap + pinned D2H ring
    ├── layers/
    │   ├── linear.py       (~130)  # PackedQKVLinear + FP8Linear (torch._scaled_mm)
    │   ├── kernels.py      (~180)  # Triton scatter_kv_chunk (+ V1 fused AdaLN / RoPE)
    │   └── attention.py    (~130)  # flash_attn_with_kvcache + cached CrossAttention
    └── models/
        ├── loader.py       (~130)  # meta init + safetensors/.pt loader (QKV packing)
        ├── wan_dit.py      (~260)  # Zero-sync CausalWanDiT (1.3B & 5B unified)
        └── stream_vae.py   (~260)  # Stateless StreamingCausalVAEDecoder (+ TAEHV)
```

---

## 5. Core Contracts & Invariants

### 5.1 Unified `WanConfig` (1.3B Default + 5B Compatible)

| Field | `Wan2.1-T2V-1.3B` (M0 Flagship: `Self-Forcing` / `LongLive-1.3B`) | `Wan2.2-TI2V-5B` (M2 Extension: `LongLive-2.0-5B`) |
|---|---:|---:|
| `num_layers` / `dim` / `ffn_dim` | `30` / `1536` / `8960` | `30` / `3072` / `14336` |
| `num_heads` / `head_dim` | `12` / `128` | `24` / `128` |
| `in_dim` / `out_dim` / `patch_size` | `16` / `16` / `(1, 2, 2)` | `48` / `48` / `(1, 2, 2)` |
| VAE compression (`T×H×W`) | `4×8×8` (`Wan2.1_VAE`, 32 `CausalConv3d`) | `4×16×16` (`Wan2.2_VAE`, 34 `CausalConv3d`) |
| Typical resolution & tokens/latent | `480×832` $\to$ `30×52 = 1,560` tok/lat | `480×864` $\to$ `15×27 = 405` tok/lat |

### 5.2 `StepMeta` Contract (Zero Host Sync Inside Graph)

All dynamic per-step/per-chunk control integers live in pre-allocated static GPU tensors copied once via non-blocking `copy_()` before `graph.replay()`:
```python
@dataclass
class StepMeta:
    write_offset: torch.Tensor   # [B] int32 — token offset where scatter_kv_chunk writes
    attn_seqlens: torch.Tensor   # [B] int32 — valid KV length passed to flash_attn_with_kvcache
    rope_start_frame: torch.Tensor  # [B] int32 — logical frame index for current chunk RoPE
    is_commit: bool              # Static graph variant selector (denoise vs commit graph)
```

### 5.3 `StaticRollingKVCache` Three-State Transition Table

Physical buffer shape: `[2, num_layers, B, total_slots, num_heads, head_dim]` where `total_slots = sink_tokens + ring_tokens + chunk_tokens`.

| Phase | `write_offset` | `attn_seqlens` | CPU Cursor Update |
|---|---|---|---|
| **Ramp-up** (`valid_hist < sink + ring`) | `valid_hist` | `valid_hist + chunk_tokens` | Advance `valid_hist += chunk_tokens` **only on commit** |
| **Steady Denoise** (steps $1 \dots S$) | `sink + ring` (`WorkingTail`) | `sink + ring + chunk_tokens` | None (tail overwritten in-place each step) |
| **Steady Commit** ($t = 0$, `skip_head=True`) | `sink + ring_head` (oldest ring slot) | `sink + ring` (or full) | Advance `ring_head = (ring_head + chunk_tokens) % ring_tokens` |

- **RoPE Rewind Invariant**: When `logical_frame >= t_refresh` (for absolute-RoPE checkpoints like `Self-Forcing`), rewind `logical_frame` to `window_frames` and complex-multiply non-sink ring slots `[sink : sink + ring]` in-place by `freqs_temporal[-delta]`, preserving sink slots `[0 : sink]` at `0 .. sink_frames - 1`.
- **`kv_recache(new_prompt)` Invariant**: Zero `CrossAttnCache`, re-encode new prompt once, slice the most recent `min(window_frames, total_frames)` clean latents, and run one `t=0` forward writing only to `[sink : ...]` (write-protecting global sink slots `[0 : sink]`).

### 5.4 Dual-Scheduler Contract

Both schedulers drive the exact same `CausalWanDiT` and `StaticRollingKVCache`:
- **`BlockCausalScheduler`**: `B = 1` (or concurrent sessions). Per chunk: $S$ calls to `runner.denoise(x, t_s, meta)` $\to$ `async_vae.submit(x)` $\to$ 1 call to `runner.commit(x, t=0, meta)`. Minimum TTFT & action latency.
- **`StreamBatchScheduler`**: `B = S` (shift register of $S$ chunks at noise levels $[t_0, \dots, t_{S-1}]$). Per tick: 1 batched call to `runner.denoise(x_batch, t_vec, meta_batch)` $\to$ pop row `S-1` to `async_vae.submit()` and shift rows `0..S-2` forward with re-noising. Amortizes weight reads across $S$ steps for maximum steady FPS.

### 5.5 Externalized `VAEStreamState`

`StreamingCausalVAEDecoder` holds **zero mutable state** on `self`. All temporal conv caches (`CACHE_T = 2`, 32/34 layers) plus the Frame-0 `'Rep'` temporal-upsample flag live inside `VAEStreamState`, enabling multi-session weight sharing, `session.fork()`, and thread/stream-safe dual-stream overlap (`dit_stream` $\to$ `latent_ready_evt` $\to$ `vae_stream`).

---

## 6. Milestones & Benchmark Ablation Matrix

### Milestones

| Milestone | Scope | Hard Verification Gate |
|---|---|---|
| **M0 — Clean Glass-Box Core** | `config`, `context`, `loader`, `wan_dit`, `kv_cache` (+ Triton `scatter_kv_chunk`), `stream_vae`, `BlockCausalScheduler`, CPU unit tests | Load public `gdhe17/Self-Forcing` with zero `diffusers` in runtime; **PSNR $\ge 35\text{ dB}$** vs official repo; **100+ chunks `< 1 MiB` VRAM drift**. |
| **M1 — Single-GPU Systems Stack** | Dual-variant `CUDAGraphRunner` (`set_sync_debug_mode("error")`), `AsyncVAEDecoder` (`dit_stream \|\| vae_stream`), `FP8Linear` (`_scaled_mm`), `StreamBatchScheduler`, `bench.py` | Full ablation table + `torch.profiler` breakdown on target GPU; measurable E2E FPS & P99 jitter wins over official `Self-Forcing` with preserved PSNR. |
| **M2 — Interactive & Extensions** | `kv_recache()` live prompt switch, `TAEHV` fast decoder comparison, `Wan2.2-5B` (`LongLive-2.0-5B`) config validation, `examples/stream_demo.py` | Smooth mid-stream prompt transition clip + complete README benchmark table & architecture diagram. |

### Target `bench.py` Ablation Table (Single GPU, Same Weights & Seed)

1. `Official Self-Forcing` (baseline: eager + `.clone()` shift + sync VAE)
2. `nano-live (M0)`: Zero-copy Ring KV + Packed QKV + Cross-Attn Cache
3. `+ Dual-Variant CUDAGraph` (`denoise` + `commit(skip_head)`)
4. `+ Dual-Stream Async VAE Overlap` (`dit_stream || vae_stream`)
5. `+ FP8 W8A8` (`torch._scaled_mm`)
6. `+ Stream-Batch Scheduler` (throughput vs latency trade-off)
7. *(Optional)* `+ TAEHV Decoder` (quality vs latency Pareto point)

Metrics reported per row: **TTFT (ms)**, **Steady FPS**, **P50 / P99 Chunk Latency (ms)**, **P99 Frame Jitter (ms)**, **Peak VRAM & 100-Chunk Drift (MiB)**, **PSNR / SSIM vs Baseline**.

---

## 7. Open Design Questions & Change Log

- **Open #1**: In M1, verify via `torch.profiler` whether fused Triton `Norm + 6-way AdaLN` gives $>5\%$ E2E gain over `@torch.compile` before adding kernel complexity.
- **Open #2**: Decide whether `StreamBatchScheduler` uses Same-Step KV (zero commit pass, `StreamDiffusionV2` style) or optional Clean-Commit pass for quality comparison on `Self-Forcing` weights.

| Date | Version | Summary |
|---|---|---|
| 2026-12-16 | v0.1 | Initial top-level architecture, contracts, scope boundaries, and M0–M2 gates. |
