#!/usr/bin/env python3
"""Minimal streaming video generation + mid-stream prompt-switch demo."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

from nanolive import (
    ControlEvent,
    EngineConfig,
    StreamConfig,
    StreamEngine,
    UMT5PromptEncoder,
    VAEConfig,
    WanConfig,
)


def _mock_encoder(text_len: int, text_dim: int):
    def encode(prompt: str) -> torch.Tensor:
        g = torch.Generator().manual_seed(abs(hash(prompt)) % (2**31))
        return torch.randn(1, text_len, text_dim, generator=g)

    return encode


def _save_mp4(frames_bcthw: torch.Tensor, output_path: Path, fps: float) -> None:
    import imageio.v3 as iio

    # Convert [1, 3, T, H, W] in [-1, 1] -> [T, H, W, 3] uint8 in FP32 to avoid BF16 rounding.
    vid = ((frames_bcthw[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8)
    vid_thwc = vid.permute(1, 2, 3, 0).contiguous().cpu().numpy()
    iio.imwrite(str(output_path), vid_thwc, fps=fps)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="nano-live streaming + mid-stream prompt switch demo")
    p.add_argument("--mock-cpu", action="store_true", help="Run tiny model on CPU without checkpoints")
    p.add_argument("--preset", choices=("wan21_1_3b", "wan22_5b"), default="wan21_1_3b")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--vae-path", type=str, default=None)
    p.add_argument("--text-encoder-path", type=str, default=None)
    p.add_argument("--tokenizer-path", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--vae-device", type=str, default=None)
    p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="bf16")
    p.add_argument("--quant", choices=("none", "fp8"), default="none")
    p.add_argument("--prompt", type=str, default="A neon cyberpunk street at night")
    p.add_argument("--switch-prompt", type=str, default="Heavy snow falling on the neon street")
    p.add_argument("--switch-chunk", type=int, default=2)
    p.add_argument("--num-chunks", type=int, default=4)
    p.add_argument("--scheduler", choices=("block_causal", "rolling_fifo"), default="block_causal")
    p.add_argument("--vae-pipeline", choices=("sync", "dual_stream", "disaggregated"), default="sync")
    p.add_argument("--output", type=str, default=None, help="Optional .mp4 output path")
    p.add_argument("--fps", type=float, default=16.0)
    args = p.parse_args(argv)

    if args.mock_cpu:
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wb = WanConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=wb.dim, ffn_dim=wb.ffn_dim, num_heads=wb.num_heads, num_layers=wb.num_layers,
            in_dim=vae_cfg.z_dim, out_dim=vae_cfg.z_dim, freq_dim=wb.freq_dim,
            text_dim=wb.text_dim, text_len=wb.text_len, rope_max_seq_len=64,
        )
        scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4,
            denoising_steps=(1000.0, 500.0), rope_refresh_frame=32,
        )
        ecfg = EngineConfig(
            wan=wan_cfg, vae=vae_cfg, device="cpu", dtype="fp32",
            scheduler=args.scheduler, vae_pipeline=args.vae_pipeline,
        )
        encoder = _mock_encoder(wan_cfg.text_len, wan_cfg.text_dim)
    else:
        if not args.text_encoder_path:
            p.error("--text-encoder-path is required unless --mock-cpu is set")
        if args.preset == "wan22_5b":
            wan_cfg, vae_cfg, h, w = WanConfig.wan22_5b(), VAEConfig.wan22(), 704, 1280
        else:
            wan_cfg, vae_cfg, h, w = WanConfig.wan21_1_3b(), VAEConfig.wan21(), 480, 832
        scfg = StreamConfig(height=h, width=w, chunk_frames=3, sink_frames=3, window_frames=9)
        ecfg = EngineConfig(
            wan=wan_cfg, vae=vae_cfg, device=args.device, vae_device=args.vae_device,
            dtype=args.dtype, quant=args.quant, scheduler=args.scheduler,
            vae_pipeline=args.vae_pipeline, use_cuda_graph=True,
            model_path=args.model_path, vae_path=args.vae_path,
        )
        encoder = UMT5PromptEncoder(
            args.text_encoder_path, tokenizer_path=args.tokenizer_path,
            text_len=wan_cfg.text_len, device="cpu", dtype=torch.bfloat16,
        )

    chunks: list[torch.Tensor] = []
    with StreamEngine(ecfg, prompt_encoder=encoder) as engine:
        session = engine.create_session(scfg, prompt=args.prompt, seed=42)
        for idx, chunk in enumerate(engine.stream(session, num_chunks=args.num_chunks)):
            chunks.append(chunk.frames.detach().cpu())
            print(f"[chunk {chunk.chunk_index}] shape={tuple(chunk.frames.shape)} event_id={chunk.control_event_id}")
            if idx + 1 == args.switch_chunk and args.switch_prompt:
                session.push_control(ControlEvent(prompt=args.switch_prompt))
                print(f"  -> queued live prompt switch (kv_recache): {args.switch_prompt!r}")
        print("SLO Summary:", session.telemetry.summary())

    if args.output and chunks:
        _save_mp4(torch.cat(chunks, dim=2), Path(args.output), fps=args.fps)
        print(f"Saved MP4 to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
