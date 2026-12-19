# nano-live: Engineering Standards & Guardrails

This document defines the strict engineering rules for `nano-live`. Every commit, module, and benchmark must obey these constraints so the codebase stays crisp, interview-defensible, and verifiable.

---

## 1. Codebase Discipline & Size Budget

1. **Core LOC Ceiling**: All production code under `nanolive/` must stay **`<= 3,000 LOC`** (blank lines, comments, and docstrings excluded when auditing, with every individual file **`<= 300 LOC`**). Never add speculative abstractions for unconfirmed future models.
2. **Single-File Readability**: Target **`<= 300 LOC`** per file. Each file owns one orthogonal systems concept (e.g., `kv_cache.py` manages KV memory & indexing; it never runs tokenization or ODE stepping).
3. **Flat Over Deep**: Prefer plain `@dataclass` state structs, explicit functions, and shallow modules over deep inheritance trees, registries, or metaclass magic.

---

## 2. Rewrite vs. Reuse Boundary (Hard Dependency Rules)

| Layer | Allowed Imports | Forbidden in `nanolive/` Core |
|---|---|---|
| **Hot Path** (`wan_dit`, `stream_vae`, `kv_cache`, `runner`, `scheduler`, `layers`) | `torch`, `triton`, `flash_attn` (`flash_attn_with_kvcache`), `safetensors`, Python stdlib | **`diffusers`**, **`peft`**, **`accelerate`**, **`vllm`**, **`sglang`**, `cv2`, `ffmpeg` subprocesses |
| **Cold Path** (Session init / prompt encode only) | `transformers` (`UMT5EncoderModel`, `AutoTokenizer`), `huggingface_hub` | Calling `transformers` inside the per-chunk/per-step loop |
| **Examples / Bench** (`examples/`, `bench.py`) | `imageio` / `av`, `matplotlib` (optional) | Mixing demo/export code back into `nanolive/` |

---

## 3. GPU Hot-Path & CUDA Graph Hygiene (Zero-Tolerance Rules)

Any function executed inside `runner.denoise()` or `runner.commit()` **MUST** satisfy all five rules:

1. **Zero Host-Device Syncs**: Never call `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `print(tensor)`, or `torch.cuda.synchronize()` inside model forward, attention, or KV cache updates. All graph-captured runners must pass warmup under `torch.cuda.set_sync_debug_mode("error")`.
2. **Zero Per-Step Allocation / Copy on KV Cache**: Never run `torch.cat` or `.clone()` on historical K/V tensors. Write new chunks in-place via `scatter_kv_chunk` into pre-allocated static buffers.
3. **Static Tensor Shapes**: Every graph-captured step receives fixed-shape tensor addresses (`x`, `t`, `context`, `StepMeta`). Dynamic sequence lengths are passed via GPU `int32` tensors (`meta.attn_seqlens`, `meta.write_offset`), never via Python slicing that alters tensor shapes.
4. **Precision Preservation**: Keep numerically sensitive parameters and math in **`float32`**: `time_embedder`, AdaLN `scale_shift_table`, `LayerNorm`/`RMSNorm` stats, Flow Matching Euler accumulation (`x = x + dt * v`), and RoPE complex phases. Never blindly `.to(bf16)` the whole module tree.
5. **Stateless `nn.Module`s**: Never attach mutable inference caches (`self._feat_map`, `self.kv_cache`) to `nn.Module` instances. Pass explicit `StaticRollingKVCache`, `CrossAttnCache`, and `VAEStreamState` objects from `StreamSession`.

---

## 4. Typing, Shape Documentation & Style

- **Type Annotations**: All public classes, methods, and dataclass fields must have explicit Python type hints (`from __future__ import annotations`).
- **Tensor Shape Comments**: Annotate non-trivial tensor inputs, outputs, and reshapes inline using consistent symbols:
  - `B` (batch / sessions / stream-batch steps), `F` (latent frames), `C` (latent channels), `H, W` (latent spatial), `L` (token length `F * H_p * W_p`), `N` (heads), `D` (head_dim).
  - Example: `k: torch.Tensor  # [B, L_chunk, N, D]`
- **Error Handling**: Fail fast with explicit `ValueError` / `AssertionError` at session/config validation boundaries; never silently pad, truncate, or synthesize fake inputs when an expected tensor/weight key is missing.

---

## 5. Two-Tier Verification Protocol

### Tier 1 — Fast CPU Unit Tests (`tests/`, runs on every change)
Run via:
```bash
python -m unittest discover -s tests -v
```
Required test coverage:
- `test_kv_cache.py`: Ramp-up $\to$ steady-state ring wrap-around over 60+ chunks, sink protection, non-mutating denoise vs commit pointer advancement, O(1) RoPE rewind & `PRE_ROPE_RELATIVISTIC` slot invariants.
- `test_stream_vae.py`: Streaming chunk-by-chunk decode vs full-clip decode numerical equivalence (`max_abs_diff < 1e-4` in FP32) for Wan2.1 & Wan2.2 including Frame-0 `'Rep'` boundary.
- `test_wan_dit_and_loader.py`: Packed QKV `.pt`/`.safetensors` loading parity, per-frame `t:[B,F]`, `skip_head=True`, block-causal KV attention parity, FP32 sensitive params, and `PRE_ROPE_RELATIVISTIC` rollout.
- `test_runner_and_fp8.py`: `CUDAGraphRunner` static-buffer & weakref eviction, selective `FP8Linear` quantization, flow-shift warping, and Wan2.1/Wan2.2 VAE checkpoint loading.
- `test_pipeline_and_tiny_vae.py`: `DualStreamVAEPipeline`, `SharedMemoryRelay` (`unlink=False/True`, zero `/dev/shm` leaks on abort), `DisaggregatedVAEPipeline` deadlock-free close, and `TinyStreamingVAEDecoder` (TAEHV) parity.
- `test_rolling_fifo_and_adapters.py`: `RollingFIFOScheduler` infinite rewind, prompt recache, M-chunk A2F tracking, zero dead priming graphs, and Step-0 zero-perturbation `ActionConditionAdapter`.
- `test_scheduler_session.py` & `test_bench_and_examples.py`: E2E `StreamEngine`, `PacingBuffer` preemption, AST import/sync/LOC guardrails, `bench.py --dry-run-cpu`, `examples/stream_mp4.py`, and `examples/ws_server.py`.

### Tier 2 — GPU Parity & Honest Benchmarking (`bench.py`)
1. **Parity Before Speed**: No optimization (Triton kernel, CUDA Graph, FP8, async VAE) may be merged into default mode without first logging its numerical parity (`max_abs_diff`, `cosine_sim`, and rollout `PSNR`/`SSIM` vs BF16 baseline).
2. **Honest Reporting**:
   - Always distinguish CPU unit tests from GPU benchmark results.
   - Never fabricate metrics, sample counts, or hardware numbers.
   - Every benchmark run emits a JSON record containing: git SHA, GPU name, PyTorch/CUDA/Triton versions, checkpoint ID, resolution, chunk size, step count, warmup count, timed iterations, and all SLO metrics (`TTFT`, `Steady FPS`, `P50/P99 chunk ms`, `P99 jitter`, `Peak VRAM`, `100-chunk drift`, `PSNR`).
   - Never inflate speedups via hidden prompt-cache hits in steady-state loops or un-timed synchronization cheats; always measure end-to-end with `torch.cuda.Event(enable_timing=True)` / wall-clock after explicit `synchronize()` at benchmark boundaries.

---

## 6. Asset Separation & Git Hygiene

- **No Large Binaries in Git**: Never commit `.pt`, `.pth`, `.safetensors`, `.bin`, `.mp4`, `.gif` (except tiny README comparison strips if explicitly desired), or profiler traces. Keep all model checkpoints outside the repository and pass paths via CLI flags or `NANOLIVE_MODEL_DIR`.
- **Atomic Commits**: One commit per cohesive unit (e.g., `feat(kv): static rolling KV arena + CPU wrap tests`, `feat(dit): from-scratch CausalWanDiT + QKV loader`).
