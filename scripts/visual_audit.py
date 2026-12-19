#!/usr/bin/env python3
"""End-to-end visual audit: real UMT5 + Wan2.2-5B streaming decode (Causal3D VAE vs TAEW22)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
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
from nanolive.models.loader import load_tiny_vae
from nanolive.models.stream_vae import VAEStreamState


def _to_uint8_thwc(frames_bcthw: torch.Tensor) -> np.ndarray:
    vid = ((frames_bcthw[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8)
    return vid.permute(1, 2, 3, 0).contiguous().cpu().numpy()


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    t = min(a.shape[2], b.shape[2])
    mse = (a[:, :, :t].float() - b[:, :, :t].float()).pow(2).mean().item()
    return 99.0 if mse <= 1e-12 else float(10.0 * math.log10(4.0 / mse))


def main() -> int:
    p = argparse.ArgumentParser(description="Visual sanity audit for nano-live on real Wan2.2 weights")
    p.add_argument("--model-path", required=True)
    p.add_argument("--vae-path", required=True)
    p.add_argument("--tiny-vae-path", required=True)
    p.add_argument("--text-encoder-path", required=True)
    p.add_argument("--tokenizer-path", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=864)
    p.add_argument("--num-chunks", type=int, default=4)
    p.add_argument("--num-steps", type=int, default=20)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wan_cfg, vae_cfg = WanConfig.wan22_5b(), VAEConfig.wan22()
    steps = tuple(float(x) for x in torch.linspace(1000.0, 1000.0 / args.num_steps, args.num_steps).tolist())
    scfg = StreamConfig(
        height=args.height, width=args.width, chunk_frames=3, sink_frames=3, window_frames=9,
        denoising_steps=steps, flow_shift=5.0,
    )

    enc = UMT5PromptEncoder(
        args.text_encoder_path, tokenizer_path=args.tokenizer_path,
        text_len=wan_cfg.text_len, device="cpu", dtype=torch.bfloat16,
    )
    prompt_a = "A golden retriever running across a sunlit green park, cinematic smooth motion"
    prompt_b = "Heavy white snow falling gently over the park, winter sunlight"
    ctx_a = enc(prompt_a)
    ctx_b = enc(prompt_b)
    del enc

    # Decode identical denoised chunks via Causal3D VAE and TAEW22 for apples-to-apples visual comparison.
    ecfg = EngineConfig(
        wan=wan_cfg, vae=vae_cfg, device=args.device, dtype="bf16",
        quant="fp8", use_cuda_graph=True, vae_pipeline="sync",
        model_path=args.model_path, vae_path=args.vae_path,
    )
    tiny_vae = load_tiny_vae(vae_cfg, args.tiny_vae_path, device=args.device, dtype=torch.bfloat16)
    tiny_state = VAEStreamState.create(tiny_vae.num_cache_slots)

    frames_3d: list[torch.Tensor] = []
    frames_tiny: list[torch.Tensor] = []
    with StreamEngine(ecfg) as engine:
        session = engine.create_session(scfg, context_embeds=ctx_a, seed=42)
        orig_submit = engine.vae_pipeline.submit

        def tap_submit(latent: torch.Tensor, vae_state: VAEStreamState):
            with torch.inference_mode():
                rgb_t = tiny_vae.decode_chunk(latent, tiny_state)
            frames_tiny.append(rgb_t.detach().cpu())
            return orig_submit(latent, vae_state)

        engine.vae_pipeline.submit = tap_submit  # type: ignore[method-assign]
        for idx in range(args.num_chunks):
            if idx == args.num_chunks // 2:
                session.push_control(ControlEvent(context_embeds=ctx_b))
            chunk = engine.step_session(session)
            frames_3d.append(chunk.frames.detach().cpu())

    vid_3d = torch.cat(frames_3d, dim=2)
    vid_tiny = torch.cat(frames_tiny, dim=2)
    psnr_val = _psnr(vid_3d, vid_tiny)

    arr_3d = _to_uint8_thwc(vid_3d)
    arr_tiny = _to_uint8_thwc(vid_tiny)

    try:
        import imageio.v3 as iio

        iio.imwrite(str(out_dir / "wan22_causal3d.mp4"), arr_3d, fps=16)
        iio.imwrite(str(out_dir / "wan22_taew22.mp4"), arr_tiny, fps=16)

        # Save 4-frame side-by-side contact sheet (top: Causal3D VAE, bottom: TAEW22)
        picks = np.linspace(0, min(len(arr_3d), len(arr_tiny)) - 1, 4, dtype=int)
        top_row = np.concatenate([arr_3d[i] for i in picks], axis=1)
        bot_row = np.concatenate([arr_tiny[i] for i in picks], axis=1)
        grid = np.concatenate([top_row, bot_row], axis=0)
        iio.imwrite(str(out_dir / "vae_vs_taew22_contact.png"), grid)
    except Exception as exc:
        print(f"[visual_audit] imageio export skipped: {exc}")

    summary = {
        "frames": int(vid_3d.shape[2]),
        "height": args.height,
        "width": args.width,
        "num_steps": args.num_steps,
        "all_finite_3d": bool(torch.isfinite(vid_3d).all().item()),
        "all_finite_tiny": bool(torch.isfinite(vid_tiny).all().item()),
        "pixel_std_3d": round(float(arr_3d.std()), 2),
        "pixel_std_tiny": round(float(arr_tiny.std()), 2),
        "psnr_causal3d_vs_taew22_db": round(psnr_val, 2),
    }
    (out_dir / "visual_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[visual_audit]", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
