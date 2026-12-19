#!/usr/bin/env python3
"""Multi-GPU Tensor Parallelism (TP=2/4 + optional Split VAE) & Batch Scaling benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from nanolive import EngineConfig, StreamConfig, StreamEngine, VAEConfig, WanConfig
from nanolive.models.stream_vae import VAEStreamState


class _NullVAE(nn.Module):
    """Zero-cost placeholder VAE for non-zero TP ranks."""

    num_cache_slots = 0

    def decode_chunk(self, z: torch.Tensor, state: VAEStreamState) -> torch.Tensor:
        return z.new_empty((z.shape[0], 3, 1, 1, 1))


def _build_preset(preset: str, height: int, width: int) -> tuple[WanConfig, VAEConfig, StreamConfig]:
    if preset == "wan22_5b":
        wan_cfg, vae_cfg = WanConfig.wan22_5b(), VAEConfig.wan22()
        h, w = height or 704, width or 1280
    else:
        wan_cfg, vae_cfg = WanConfig.wan21_1_3b(), VAEConfig.wan21()
        h, w = height or 480, width or 832
    scfg = StreamConfig(
        height=h, width=w, chunk_frames=3, sink_frames=3, window_frames=9,
        denoising_steps=(1000.0, 750.0, 500.0, 250.0), flow_shift=5.0,
    )
    return wan_cfg, vae_cfg, scfg


def run_batch_mode(args: argparse.Namespace) -> int:
    wan_cfg, vae_cfg, scfg = _build_preset(args.preset, args.height, args.width)
    batches = [int(x) for x in args.batches.split(",")]
    rows: list[dict[str, Any]] = []
    device = torch.device(args.device)
    torch.manual_seed(42)
    ctx_base = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)

    vae_path = args.tiny_vae_path if args.vae_backend == "tiny" else args.vae_path
    ecfg = EngineConfig(
        wan=wan_cfg, vae=vae_cfg, device=args.device, dtype="bf16",
        quant=args.quant, use_cuda_graph=args.cuda_graph,
        vae_backend=args.vae_backend, vae_pipeline=args.vae_pipeline, pin_d2h=True,
        model_path=args.model_path, vae_path=vae_path,
    )
    with StreamEngine(ecfg) as engine:
        for b in batches:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            sess = engine.create_session(scfg, context_embeds=ctx_base, batch_size=b, seed=42)
            for _c in engine.stream(sess, num_chunks=args.warmup):
                del _c
            torch.cuda.synchronize(device)
            vram_0 = torch.cuda.memory_allocated(device) / (1024**2)

            t0 = time.perf_counter()
            total_pix = 0
            first_ms = 0.0
            for idx, c in enumerate(engine.stream(sess, num_chunks=args.iters)):
                if idx == 0:
                    torch.cuda.synchronize(device)
                    first_ms = (time.perf_counter() - t0) * 1000.0
                total_pix += int(c.frames.shape[2])
                del c
            torch.cuda.synchronize(device)
            wall_s = time.perf_counter() - t0
            vram_1 = torch.cuda.memory_allocated(device) / (1024**2)
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
            per_stream_fps = total_pix / max(wall_s, 1e-6)
            row = {
                "batch_size": b,
                "vae_backend": args.vae_backend,
                "quant": args.quant,
                "per_stream_fps": round(per_stream_fps, 2),
                "aggregate_fps": round(per_stream_fps * b, 2),
                "chunk_ms": round((wall_s / args.iters) * 1000.0, 2),
                "first_chunk_ms": round(first_ms, 2),
                "peak_vram_mib": round(peak_mib, 1),
                "vram_drift_mib": round(vram_1 - vram_0, 2),
            }
            rows.append(row)
            print("[batch]", json.dumps(row), flush=True)
            del sess
            engine._runners.clear()
            gc.collect()

    payload = {
        "mode": "batch_scaling",
        "gpu_name": torch.cuda.get_device_name(device),
        "preset": args.preset,
        "resolution": [scfg.height, scfg.width],
        "results": rows,
    }
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def run_tp_mode(args: argparse.Namespace) -> int:
    rank = int(os.environ["LOCAL_RANK"])
    tp_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    try:
        wan_cfg, vae_cfg, scfg = _build_preset(args.preset, args.height, args.width)
        dit_dev = f"cuda:{rank}"
        use_split_vae = bool(args.vae_device) and args.vae_device != dit_dev
        vae_dev = args.vae_device if (rank == 0 and args.vae_device) else dit_dev
        vae_pipe = "disaggregated" if (rank == 0 and use_split_vae) else ("dual_stream" if rank == 0 else "sync")
        vae_path = args.tiny_vae_path if args.vae_backend == "tiny" else args.vae_path

        torch.manual_seed(42)
        ctx = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)

        rows: list[dict[str, Any]] = []
        configs = [
            ("tp_bf16", "none"),
            ("tp_fp8", "fp8"),
        ]
        for tag, quant in configs:
            ecfg = EngineConfig(
                wan=wan_cfg, vae=vae_cfg, device=dit_dev, vae_device=vae_dev,
                dtype="bf16", quant=quant, use_cuda_graph=args.cuda_graph,
                vae_backend=args.vae_backend, vae_pipeline=vae_pipe, pin_d2h=(rank == 0 and not use_split_vae),
                model_path=args.model_path, vae_path=(vae_path if rank == 0 else None),
            )
            vae_override = None if rank == 0 else _NullVAE()
            with StreamEngine(ecfg, vae=vae_override, tp_rank=rank, tp_size=tp_size) as engine:
                sess = engine.create_session(scfg, context_embeds=ctx, seed=42)
                dist.barrier()
                for _c in engine.stream(sess, num_chunks=args.warmup):
                    del _c
                torch.cuda.synchronize(rank)
                if rank == 0 and use_split_vae:
                    torch.cuda.synchronize(torch.device(vae_dev))
                dist.barrier()

                torch.cuda.reset_peak_memory_stats(rank)
                vram_0 = torch.cuda.memory_allocated(rank) / (1024**2)
                t0 = time.perf_counter()
                total_pix = 0
                first_ms = 0.0
                for idx, c in enumerate(engine.stream(sess, num_chunks=args.iters)):
                    if idx == 0 and rank == 0:
                        first_ms = (time.perf_counter() - t0) * 1000.0
                    total_pix += int(c.frames.shape[2])
                    del c
                torch.cuda.synchronize(rank)
                if rank == 0 and use_split_vae:
                    torch.cuda.synchronize(torch.device(vae_dev))
                dist.barrier()
                wall_s = time.perf_counter() - t0
                vram_1 = torch.cuda.memory_allocated(rank) / (1024**2)
                peak_mib = torch.cuda.max_memory_allocated(rank) / (1024**2)

                if rank == 0:
                    fps = total_pix / max(wall_s, 1e-6)
                    row = {
                        "name": f"{tag}_tp{tp_size}" + ("_split_vae" if use_split_vae else ""),
                        "tp_size": tp_size,
                        "quant": quant,
                        "cuda_graph": args.cuda_graph,
                        "vae_backend": args.vae_backend,
                        "vae_device": vae_dev,
                        "steady_fps": round(fps, 2),
                        "chunk_ms": round((wall_s / args.iters) * 1000.0, 2),
                        "first_chunk_ms": round(first_ms, 2),
                        "rank0_peak_vram_mib": round(peak_mib, 1),
                        "rank0_vram_drift_mib": round(vram_1 - vram_0, 2),
                    }
                    rows.append(row)
                    print("[tp]", json.dumps(row), flush=True)
                engine._runners.clear()
                del sess
            del engine
            gc.collect()
            torch.cuda.synchronize(rank)
            torch.cuda.empty_cache()

        if rank == 0 and args.output_json:
            payload = {
                "mode": "tensor_parallel",
                "gpu_name": torch.cuda.get_device_name(0),
                "preset": args.preset,
                "resolution": [scfg.height, scfg.width],
                "tp_size": tp_size,
                "vae_device": args.vae_device or "cuda:0",
                "results": rows,
            }
            Path(args.output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        dist.barrier()
    finally:
        dist.destroy_process_group()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="nano-live TP=2/4 & Batch Scaling benchmark")
    p.add_argument("--mode", choices=("tp", "batch"), required=True)
    p.add_argument("--preset", choices=("wan21_1_3b", "wan22_5b"), default="wan22_5b")
    p.add_argument("--model-path", required=True)
    p.add_argument("--vae-path", default=None)
    p.add_argument("--tiny-vae-path", default=None)
    p.add_argument("--vae-backend", choices=("causal3d", "tiny"), default="causal3d")
    p.add_argument("--vae-pipeline", choices=("sync", "dual_stream"), default="dual_stream")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--vae-device", default=None, help="Dedicated VAE GPU for TP+SplitVAE, e.g. cuda:2")
    p.add_argument("--quant", choices=("none", "fp8"), default="none")
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--batches", default="1,2,4")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--output-json", default=None)
    args = p.parse_args()
    return run_tp_mode(args) if args.mode == "tp" else run_batch_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
