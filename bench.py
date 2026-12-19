#!/usr/bin/env python3
"""nano-live 6-metric SLO ablation benchmark & NVTX/nsys profiling harness.

Supports both real GPU checkpoint benchmarking (Wan2.1-1.3B / Wan2.2-5B / LongLive /
Self-Forcing) and ``--dry-run-cpu`` for fast end-to-end verification on CPU nodes.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch

from nanolive import (
    CausalWanDiT,
    ControlEvent,
    EngineConfig,
    PreemptionPolicy,
    RoPEPolicy,
    StreamConfig,
    StreamEngine,
    StreamingCausalVAEDecoder,
    TinyStreamingVAEDecoder,
    UMT5PromptEncoder,
    VAEConfig,
    WanConfig,
)
from nanolive.engine.session import StreamTelemetry


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _triton_version() -> str:
    try:
        import triton

        return str(triton.__version__)
    except Exception:
        return "not-installed"


def _compute_psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute PSNR (dB) on [-1, 1] RGB frames (peak range = 2.0)."""
    t_min = min(a.shape[2], b.shape[2])
    mse = (a[:, :, :t_min].float() - b[:, :, :t_min].float()).pow(2).mean().item()
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((2.0**2) / mse))


def _nvtx_range(name: str, enabled: bool):
    return torch.cuda.nvtx.range(name) if (enabled and torch.cuda.is_available()) else nullcontext()


def _sync_devices(devices: list[torch.device]) -> None:
    for dev in devices:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)


def _total_vram_mib(devices: list[torch.device]) -> float:
    return sum(
        torch.cuda.memory_allocated(dev) / (1024**2) for dev in devices if dev.type == "cuda"
    )


def _mock_prompt_encoder(text_len: int, text_dim: int):
    def encode(prompt: str) -> torch.Tensor:
        g = torch.Generator().manual_seed(abs(hash(prompt)) % (2**31))
        return torch.randn(1, text_len, text_dim, generator=g)

    return encode


def _build_configs(args: argparse.Namespace) -> tuple[WanConfig, VAEConfig, StreamConfig]:
    if args.dry_run_cpu:
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wb = WanConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=wb.dim, ffn_dim=wb.ffn_dim, num_heads=wb.num_heads, num_layers=wb.num_layers,
            in_dim=vae_cfg.z_dim, out_dim=vae_cfg.z_dim, freq_dim=wb.freq_dim,
            text_dim=wb.text_dim, text_len=wb.text_len, rope_max_seq_len=64,
        )
        scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4,
            denoising_steps=(1000.0, 500.0), rope_policy=RoPEPolicy.POST_ROPE_REWIND,
            rope_refresh_frame=32, preemption=PreemptionPolicy.DROP_STALE,
        )
        return wan_cfg, vae_cfg, scfg

    if args.preset == "wan22_5b":
        wan_cfg, vae_cfg = WanConfig.wan22_5b(), VAEConfig.wan22()
        h, w = args.height or 704, args.width or 1280
    else:
        wan_cfg, vae_cfg = WanConfig.wan21_1_3b(), VAEConfig.wan21()
        h, w = args.height or 480, args.width or 832

    scfg = StreamConfig(
        height=h, width=w, chunk_frames=args.chunk_frames,
        sink_frames=args.sink_frames, window_frames=args.window_frames,
        denoising_steps=tuple(float(x) for x in args.steps.split(",")),
        flow_shift=args.flow_shift, rope_policy=RoPEPolicy(args.rope_policy),
        preemption=PreemptionPolicy.DROP_STALE,
    )
    return wan_cfg, vae_cfg, scfg


def _run_rung(
    name: str,
    ecfg: EngineConfig,
    scfg: StreamConfig,
    *,
    warmup: int,
    iters: int,
    seed: int,
    ctx_init: torch.Tensor,
    ctx_switch: torch.Tensor,
    ref_frames: torch.Tensor | None,
    dit_template: dict[str, torch.Tensor] | None,
    vae_template: dict[str, torch.Tensor] | None,
    use_nvtx: bool,
    use_cuda_profiler: bool,
    dry_run_cpu: bool,
) -> tuple[dict[str, Any], torch.Tensor]:
    dit_dev = torch.device(ecfg.device)
    vae_dev = torch.device(ecfg.resolved_vae_device())
    devices = [dit_dev] if dit_dev == vae_dev else [dit_dev, vae_dev]

    dit_override: CausalWanDiT | None = None
    if dit_template is not None:
        dit_override = CausalWanDiT(ecfg.wan)
        dit_override.load_state_dict(dit_template, strict=True)

    vae_override: torch.nn.Module | None = None
    if dry_run_cpu and ecfg.vae_backend == "tiny":
        vae_override = TinyStreamingVAEDecoder(ecfg.vae, decoder_channels=(16, 8, 8))
    elif vae_template is not None and ecfg.vae_backend == "causal3d":
        vae_override = StreamingCausalVAEDecoder(ecfg.vae)
        vae_override.load_state_dict(vae_template, strict=True)

    with StreamEngine(ecfg, dit=dit_override, vae=vae_override) as engine:
        # Single warm session: eliminates double KV slab allocation and cold CUDA Graph capture during timing.
        session = engine.create_session(scfg, context_embeds=ctx_init, seed=seed)

        with _nvtx_range(f"{name}/warmup", use_nvtx):
            for _chunk in engine.stream(session, num_chunks=warmup):
                del _chunk
        _sync_devices(devices)

        vram_start_mib = _total_vram_mib(devices)
        for dev in devices:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)

        if use_cuda_profiler and dit_dev.type == "cuda":
            torch.cuda.profiler.start()
        _sync_devices(devices)

        # Phase 1: Uninterrupted steady-state window (clean FPS, P99 jitter, VRAM drift, apples-to-apples PSNR).
        t_wall_0 = time.perf_counter()
        session.telemetry = StreamTelemetry(session_start_s=t_wall_0)
        collected: list[torch.Tensor] = []
        with _nvtx_range(f"{name}/steady", use_nvtx):
            for chunk in engine.stream(session, num_chunks=iters):
                collected.append(chunk.frames.detach().cpu())
                del chunk
        _sync_devices(devices)
        wall_s = time.perf_counter() - t_wall_0

        if use_cuda_profiler and dit_dev.type == "cuda":
            torch.cuda.profiler.stop()

        vram_end_mib = _total_vram_mib(devices)
        peak_dit_mib = (
            torch.cuda.max_memory_allocated(dit_dev) / (1024**2) if dit_dev.type == "cuda" else 0.0
        )
        peak_vae_mib = (
            torch.cuda.max_memory_allocated(vae_dev) / (1024**2)
            if (vae_dev.type == "cuda" and vae_dev != dit_dev) else 0.0
        )
        steady_summary = session.telemetry.summary()

        # Phase 2: Dedicated interactive prompt-switch probe (measures true Action-to-Frame Latency without skewing PSNR).
        evt = session.push_control(ControlEvent(context_embeds=ctx_switch))
        max_probe = len(scfg.denoising_steps) + 2
        with _nvtx_range(f"{name}/a2f_probe", use_nvtx):
            for _ in range(max_probe):
                probe_chunk = engine.step_session(session)
                if probe_chunk.control_event_id == evt.event_id:
                    break
        _sync_devices(devices)
        a2f_summary = session.telemetry.summary()

    all_rgb = torch.cat(collected, dim=2)
    total_pix = int(all_rgb.shape[2])
    psnr = None if ref_frames is None else _compute_psnr(all_rgb, ref_frames)

    row = {
        "rung": name,
        "scheduler": ecfg.scheduler,
        "quant": ecfg.quant,
        "cuda_graph": ecfg.use_cuda_graph,
        "vae_backend": ecfg.vae_backend,
        "vae_pipeline": ecfg.vae_pipeline,
        "vae_device": ecfg.resolved_vae_device(),
        "ttft_ms": round(steady_summary["ttft_ms"] or 0.0, 2),
        "a2f_p50_ms": round(a2f_summary["action_to_frame_p50_ms"], 2),
        "steady_fps": round(total_pix / max(wall_s, 1e-6), 2),
        "p50_chunk_ms": round(steady_summary["p50_chunk_ms"], 2),
        "p99_chunk_ms": round(steady_summary["p99_chunk_ms"], 2),
        "p99_jitter_ms": round(steady_summary["p99_jitter_ms"], 2),
        "peak_vram_mib": round(peak_dit_mib, 1),
        "vae_peak_vram_mib": round(peak_vae_mib, 1),
        "vram_drift_mib": round(vram_end_mib - vram_start_mib, 2),
        "psnr_db": round(psnr, 2) if psnr is not None else "Ref",
    }
    return row, all_rgb


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Rung | TTFT (ms) | A2F P50 (ms) | Steady FPS | P99 Chunk (ms) | "
        "P99 Jitter (ms) | Peak VRAM (MiB) | VRAM Drift (MiB) | PSNR (dB) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| `{r['rung']}` | {r['ttft_ms']:.2f} | {r['a2f_p50_ms']:.2f} | "
            f"{r['steady_fps']:.2f} | {r['p99_chunk_ms']:.2f} | {r['p99_jitter_ms']:.2f} | "
            f"{r['peak_vram_mib']:.1f} | {r['vram_drift_mib']:.2f} | {r['psnr_db']} |"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="nano-live 6-metric SLO ablation suite")
    p.add_argument("--dry-run-cpu", action="store_true", help="Run tiny-model ladder on CPU")
    p.add_argument("--preset", choices=("wan21_1_3b", "wan22_5b"), default="wan21_1_3b")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--vae-path", type=str, default=None)
    p.add_argument("--tiny-vae-path", type=str, default=None)
    p.add_argument("--text-encoder-path", type=str, default=None)
    p.add_argument("--tokenizer-path", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--vae-device", type=str, default=None, help="Set e.g. cuda:1 for 2-GPU Mode B")
    p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="bf16")
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--chunk-frames", type=int, default=3)
    p.add_argument("--sink-frames", type=int, default=3)
    p.add_argument("--window-frames", type=int, default=9)
    p.add_argument("--steps", type=str, default="1000,750,500,250")
    p.add_argument("--flow-shift", type=float, default=5.0)
    p.add_argument("--rope-policy", choices=("post_rope_rewind", "pre_rope_relativistic", "monotonic_absolute"), default="post_rope_rewind")
    p.add_argument("--warmup", type=int, default=4, help="Warmup chunks (>= (sink+window)/chunk for full steady KV)")
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rungs", type=str, default="all", help="Comma-separated rung names or 'all'")
    p.add_argument("--nvtx", action="store_true")
    p.add_argument("--cuda-profiler", action="store_true")
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    wan_cfg, vae_cfg, scfg = _build_configs(args)
    device = "cpu" if args.dry_run_cpu else args.device
    dtype = "fp32" if args.dry_run_cpu else args.dtype
    vae_dev_2gpu = args.vae_device or device

    if args.text_encoder_path and not args.dry_run_cpu:
        enc = UMT5PromptEncoder(
            args.text_encoder_path, tokenizer_path=args.tokenizer_path,
            text_len=wan_cfg.text_len, device="cpu", dtype=torch.bfloat16,
        )
        ctx_init = enc("A cyberpunk street at night, neon reflections on wet asphalt")
        ctx_switch = enc("Heavy snow falling on the cyberpunk neon street")
    else:
        enc = _mock_prompt_encoder(wan_cfg.text_len, wan_cfg.text_dim)
        ctx_init = enc("prompt-a")
        ctx_switch = enc("prompt-b")

    # Share synthetic weights whenever real checkpoint paths are omitted so FP8/Graph PSNR is fair.
    dit_tpl: dict[str, torch.Tensor] | None = None
    vae_tpl: dict[str, torch.Tensor] | None = None
    if args.dry_run_cpu or args.model_path is None:
        torch.manual_seed(args.seed)
        dit_tpl = {k: v.clone() for k, v in CausalWanDiT(wan_cfg).state_dict().items()}
    if args.dry_run_cpu or args.vae_path is None:
        torch.manual_seed(args.seed + 1)
        vae_tpl = {k: v.clone() for k, v in StreamingCausalVAEDecoder(vae_cfg).state_dict().items()}

    ladder: list[tuple[str, EngineConfig]] = [
        ("m0_sync", EngineConfig(wan=wan_cfg, vae=vae_cfg, device=device, dtype=dtype, model_path=args.model_path, vae_path=args.vae_path)),
        ("m1_cuda_graph", EngineConfig(wan=wan_cfg, vae=vae_cfg, device=device, dtype=dtype, use_cuda_graph=True, model_path=args.model_path, vae_path=args.vae_path)),
        ("m1_fp8", EngineConfig(wan=wan_cfg, vae=vae_cfg, device=device, dtype=dtype, quant="fp8", use_cuda_graph=True, model_path=args.model_path, vae_path=args.vae_path)),
        ("m1_dual_stream", EngineConfig(wan=wan_cfg, vae=vae_cfg, device=device, dtype=dtype, use_cuda_graph=True, vae_pipeline="dual_stream", pin_d2h=True, model_path=args.model_path, vae_path=args.vae_path)),
        ("m1_disagg_vae", EngineConfig(wan=wan_cfg, vae=vae_cfg, device=device, vae_device=vae_dev_2gpu, dtype=dtype, use_cuda_graph=True, vae_pipeline="disaggregated", model_path=args.model_path, vae_path=args.vae_path)),
        ("m1_fp8_disagg", EngineConfig(wan=wan_cfg, vae=vae_cfg, device=device, vae_device=vae_dev_2gpu, dtype=dtype, quant="fp8", use_cuda_graph=True, vae_pipeline="disaggregated", model_path=args.model_path, vae_path=args.vae_path)),
        ("m1_tiny_vae", EngineConfig(wan=wan_cfg, vae=vae_cfg, device=device, dtype=dtype, use_cuda_graph=True, vae_backend="tiny", vae_pipeline="dual_stream", pin_d2h=True, model_path=args.model_path, vae_path=args.tiny_vae_path)),
        ("m1_fp8_tiny_vae", EngineConfig(wan=wan_cfg, vae=vae_cfg, device=device, dtype=dtype, quant="fp8", use_cuda_graph=True, vae_backend="tiny", vae_pipeline="dual_stream", pin_d2h=True, model_path=args.model_path, vae_path=args.tiny_vae_path)),
        ("m2_rolling_fifo", EngineConfig(wan=wan_cfg, vae=vae_cfg, device=device, dtype=dtype, scheduler="rolling_fifo", use_cuda_graph=True, vae_pipeline="dual_stream", pin_d2h=True, model_path=args.model_path, vae_path=args.vae_path)),
    ]
    selected = None if args.rungs == "all" else set(args.rungs.split(","))

    rows: list[dict[str, Any]] = []
    ref_rgb: torch.Tensor | None = None
    for name, ecfg in ladder:
        if selected is not None and name not in selected:
            continue
        if name in ("m1_tiny_vae", "m1_fp8_tiny_vae") and not args.dry_run_cpu and args.vae_path is not None and args.tiny_vae_path is None:
            if selected is not None:
                raise SystemExit(f"{name} requires --tiny-vae-path when benchmarking real checkpoints.")
            print(f"[bench] skipping {name} (pass --tiny-vae-path to benchmark TAEHV)", file=sys.stderr)
            continue
        row, rgb = _run_rung(
            name, ecfg, scfg, warmup=args.warmup, iters=args.iters, seed=args.seed,
            ctx_init=ctx_init, ctx_switch=ctx_switch, ref_frames=ref_rgb,
            dit_template=dit_tpl, vae_template=vae_tpl,
            use_nvtx=args.nvtx, use_cuda_profiler=args.cuda_profiler,
            dry_run_cpu=args.dry_run_cpu,
        )
        if ref_rgb is None:
            ref_rgb = rgb
        rows.append(row)

    print(_format_markdown_table(rows))
    dev_obj = torch.device(device)
    gpu_name = (
        torch.cuda.get_device_name(dev_obj)
        if (not args.dry_run_cpu and dev_obj.type == "cuda" and torch.cuda.is_available())
        else "cpu"
    )
    report = {
        "git_sha": _git_sha(),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_version": _triton_version(),
        "preset": "dry_run_cpu" if args.dry_run_cpu else args.preset,
        "model_path": args.model_path,
        "vae_path": args.vae_path,
        "tiny_vae_path": args.tiny_vae_path,
        "resolution": [scfg.height, scfg.width],
        "chunk_frames": scfg.chunk_frames,
        "steps": list(scfg.denoising_steps),
        "warmup": args.warmup,
        "iters": args.iters,
        "results": rows,
    }
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
