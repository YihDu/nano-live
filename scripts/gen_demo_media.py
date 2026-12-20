#!/usr/bin/env python3
"""Generate real causal streaming video demos (MP4/GIF/contact strips) with LongLive-1.3B & ABot-World-5B."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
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
from nanolive.models.loader import load_causal_wan_dit, load_tiny_vae
from nanolive.models.stream_vae import VAEStreamState


def _to_uint8_thwc(frames_bcthw: torch.Tensor) -> np.ndarray:
    vid = ((frames_bcthw[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8)
    return vid.permute(1, 2, 3, 0).contiguous().cpu().numpy()


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    t = min(a.shape[2], b.shape[2])
    mse = (a[:, :, :t].float() - b[:, :, :t].float()).pow(2).mean().item()
    return 99.0 if mse <= 1e-12 else float(10.0 * math.log10(4.0 / mse))


def _save_gif(arr_thwc: np.ndarray, out_path: Path, width: int = 480, fps: int = 12, stride: int = 1) -> None:
    imgs: list[Image.Image] = []
    h, w = arr_thwc.shape[1], arr_thwc.shape[2]
    target_h = int(round(h * (width / w)))
    for i in range(0, len(arr_thwc), stride):
        im = Image.fromarray(arr_thwc[i]).resize((width, target_h), Image.Resampling.LANCZOS)
        imgs.append(im.quantize(colors=192, method=Image.Quantize.FASTOCTREE))
    imgs[0].save(
        str(out_path), save_all=True, append_images=imgs[1:],
        duration=int(round(1000 / fps)), loop=0, optimize=True,
    )


def _save_labeled_strip(
    frames: list[np.ndarray], labels: list[str], out_path: Path, thumb_w: int = 320
) -> None:
    h, w = frames[0].shape[0], frames[0].shape[1]
    thumb_h = int(round(h * (thumb_w / w)))
    bar_h = 28
    pad = 6
    total_w = len(frames) * thumb_w + (len(frames) + 1) * pad
    canvas = Image.new("RGB", (total_w, thumb_h + bar_h + pad * 2), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    for idx, (fr, lbl) in enumerate(zip(frames, labels)):
        x = pad + idx * (thumb_w + pad)
        im = Image.fromarray(fr).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, pad + bar_h))
        draw.text((x + 6, pad + 7), lbl, fill=(15, 23, 42))
    canvas.save(str(out_path))


def _save_dual_row_compare(
    top_frames: list[np.ndarray],
    bot_frames: list[np.ndarray],
    top_label: str,
    bot_label: str,
    out_path: Path,
    thumb_w: int = 300,
) -> None:
    h, w = top_frames[0].shape[0], top_frames[0].shape[1]
    thumb_h = int(round(h * (thumb_w / w)))
    pad = 6
    hdr = 26
    n = len(top_frames)
    total_w = n * thumb_w + (n + 1) * pad
    total_h = (hdr + thumb_h) * 2 + pad * 3
    canvas = Image.new("RGB", (total_w, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, pad + 5), top_label, fill=(15, 23, 42))
    draw.text((pad + 4, pad * 2 + hdr + thumb_h + 5), bot_label, fill=(37, 99, 235))
    for i in range(n):
        x = pad + i * (thumb_w + pad)
        canvas.paste(Image.fromarray(top_frames[i]).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (x, pad + hdr))
        canvas.paste(
            Image.fromarray(bot_frames[i]).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS),
            (x, pad * 2 + hdr * 2 + thumb_h),
        )
    canvas.save(str(out_path))


def run_longlive_demo(args: argparse.Namespace) -> dict:
    import imageio.v3 as iio

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wan_cfg, vae_cfg = WanConfig.wan21_1_3b(), VAEConfig.wan21()
    scfg = StreamConfig(
        height=480, width=832, chunk_frames=3, sink_frames=3, window_frames=9,
        denoising_steps=(1000.0, 750.0, 500.0, 250.0), flow_shift=5.0,
    )

    enc = UMT5PromptEncoder(
        args.text_encoder_path, tokenizer_path=args.tokenizer_path,
        text_len=wan_cfg.text_len, device="cpu", dtype=torch.bfloat16,
    )
    prompt_a = (
        "A serene Japanese garden with a wooden bridge over a koi pond in warm golden autumn sunlight, "
        "maple leaves floating gently, slow cinematic camera glide, photorealistic, high detail"
    )
    prompt_b = (
        "Heavy white snow falling gently over the Japanese garden and wooden bridge, snow-covered trees "
        "and crisp winter light, slow cinematic camera glide, photorealistic, high detail"
    )
    ctx_a = enc(prompt_a)
    ctx_b = enc(prompt_b)
    del enc

    tiny_vae = load_tiny_vae(vae_cfg, args.tiny_vae_path, device=args.device, dtype=torch.bfloat16)

    def _run_once(quant: str, capture_tiny: bool = False) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        ecfg = EngineConfig(
            wan=wan_cfg, vae=vae_cfg, device=args.device, dtype="bf16",
            quant=quant, use_cuda_graph=True, vae_pipeline="sync",
            model_path=args.model_path, vae_path=args.vae_path,
        )
        tiny_state = VAEStreamState.create(tiny_vae.num_cache_slots)
        frames_3d: list[torch.Tensor] = []
        frames_tiny: list[torch.Tensor] = []

        with StreamEngine(ecfg) as engine:
            session = engine.create_session(scfg, context_embeds=ctx_a, seed=args.seed)
            if capture_tiny:
                orig_submit = engine.vae_pipeline.submit

                def tap_submit(latent: torch.Tensor, vae_state: VAEStreamState):
                    with torch.inference_mode():
                        rgb_t = tiny_vae.decode_chunk(latent, tiny_state)
                    frames_tiny.append(rgb_t.detach().cpu())
                    return orig_submit(latent, vae_state)

                engine.vae_pipeline.submit = tap_submit  # type: ignore[method-assign]

            torch.cuda.synchronize(args.device)
            t0 = time.perf_counter()
            for idx in range(args.num_chunks):
                if idx == args.switch_chunk:
                    session.push_control(ControlEvent(context_embeds=ctx_b))
                chunk = engine.step_session(session)
                frames_3d.append(chunk.frames.detach().cpu())
            torch.cuda.synchronize(args.device)
            wall_s = time.perf_counter() - t0

        vid_3d = torch.cat(frames_3d, dim=2)
        vid_tiny = torch.cat(frames_tiny, dim=2) if capture_tiny else None
        fps = int(vid_3d.shape[2]) / max(wall_s, 1e-6)
        return vid_3d, vid_tiny, fps

    vid_bf16, vid_tiny, fps_bf16 = _run_once("none", capture_tiny=True)
    vid_fp8, _, fps_fp8 = _run_once("fp8", capture_tiny=False)

    assert vid_tiny is not None
    psnr_fp8 = _psnr(vid_bf16, vid_fp8)
    psnr_tiny = _psnr(vid_bf16, vid_tiny)

    arr_bf16 = _to_uint8_thwc(vid_bf16)
    arr_fp8 = _to_uint8_thwc(vid_fp8)
    arr_tiny = _to_uint8_thwc(vid_tiny)

    iio.imwrite(str(out_dir / "longlive_bf16_prompt_switch.mp4"), arr_bf16, fps=16)
    iio.imwrite(str(out_dir / "longlive_fp8_prompt_switch.mp4"), arr_fp8, fps=16)
    iio.imwrite(str(out_dir / "longlive_taew21_prompt_switch.mp4"), arr_tiny, fps=16)
    _save_gif(arr_bf16, out_dir / "longlive_prompt_switch.gif", width=448, fps=12, stride=2)

    n = len(arr_bf16)
    picks = [2, n // 4, (n // 2) - 4, (n // 2) + 8, (3 * n) // 4, n - 2]
    picks = [max(0, min(n - 1, p)) for p in picks]
    labels = [
        f"f={picks[0]} · Prompt A (Autumn)",
        f"f={picks[1]} · Prompt A",
        f"f={picks[2]} · Pre-Switch",
        f"f={picks[3]} · kv_recache -> Snow",
        f"f={picks[4]} · Prompt B (Winter)",
        f"f={picks[5]} · Prompt B (End)",
    ]
    _save_labeled_strip([arr_bf16[i] for i in picks], labels, out_dir / "longlive_prompt_switch_strip.png")

    cmp_picks = [2, n // 3, (2 * n) // 3, n - 2]
    _save_dual_row_compare(
        [arr_bf16[i] for i in cmp_picks],
        [arr_tiny[i] for i in cmp_picks],
        f"Wan2.1 Causal 3D VAE (BF16, reference)",
        f"TAEW21 Tiny Streaming VAE (PSNR = {psnr_tiny:.2f} dB)",
        out_dir / "longlive_3d_vs_taew21.png",
    )
    _save_dual_row_compare(
        [arr_bf16[i] for i in cmp_picks],
        [arr_fp8[i] for i in cmp_picks],
        f"BF16 CUDA Graph (reference)",
        f"2-Kernel Triton W8A8 FP8 (PSNR = {psnr_fp8:.2f} dB)",
        out_dir / "longlive_bf16_vs_fp8.png",
    )

    summary = {
        "model": "LongLive-1.3B",
        "frames": int(n),
        "switch_chunk": args.switch_chunk,
        "fps_bf16_incl_warmup": round(fps_bf16, 2),
        "fps_fp8_incl_warmup": round(fps_fp8, 2),
        "psnr_bf16_vs_fp8_db": round(psnr_fp8, 2),
        "psnr_3d_vs_taew21_db": round(psnr_tiny, 2),
        "pixel_std_bf16": round(float(arr_bf16.std()), 2),
    }
    (out_dir / "longlive_demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[longlive_demo]", json.dumps(summary), flush=True)
    return summary


def run_abot5b_demo(args: argparse.Namespace) -> dict:
    import imageio.v3 as iio

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wan_cfg, vae_cfg = WanConfig.wan22_5b(), VAEConfig.wan22()
    scfg = StreamConfig(
        height=480, width=864, chunk_frames=3, sink_frames=3, window_frames=9,
        denoising_steps=(1000.0, 750.0, 500.0, 250.0), flow_shift=5.0,
    )

    enc = UMT5PromptEncoder(
        args.text_encoder_path, tokenizer_path=args.tokenizer_path,
        text_len=wan_cfg.text_len, device="cpu", dtype=torch.bfloat16,
    )
    prompt = "First-person walk forward through a sunlit European cobblestone street lined with cafes, smooth camera motion, realistic lighting"
    ctx = enc(prompt)
    del enc

    # strict=False ignores only the 6 optional act_control_adapter.* keys in ABot-World-0-5B-LF.
    dit = load_causal_wan_dit(wan_cfg, args.model_path, device=args.device, dtype=torch.bfloat16, strict=False)
    tiny_vae = load_tiny_vae(vae_cfg, args.tiny_vae_path, device=args.device, dtype=torch.bfloat16)
    tiny_state = VAEStreamState.create(tiny_vae.num_cache_slots)

    ecfg = EngineConfig(
        wan=wan_cfg, vae=vae_cfg, device=args.device, dtype="bf16",
        quant="fp8", use_cuda_graph=True, vae_pipeline="sync",
        vae_path=args.vae_path,
    )
    frames_3d: list[torch.Tensor] = []
    frames_tiny: list[torch.Tensor] = []
    with StreamEngine(ecfg, dit=dit) as engine:
        session = engine.create_session(scfg, context_embeds=ctx, seed=args.seed)
        orig_submit = engine.vae_pipeline.submit

        def tap_submit(latent: torch.Tensor, vae_state: VAEStreamState):
            with torch.inference_mode():
                rgb_t = tiny_vae.decode_chunk(latent, tiny_state)
            frames_tiny.append(rgb_t.detach().cpu())
            return orig_submit(latent, vae_state)

        engine.vae_pipeline.submit = tap_submit  # type: ignore[method-assign]
        for _ in range(args.num_chunks):
            chunk = engine.step_session(session)
            frames_3d.append(chunk.frames.detach().cpu())

    vid_3d = torch.cat(frames_3d, dim=2)
    vid_tiny = torch.cat(frames_tiny, dim=2)
    psnr_val = _psnr(vid_3d, vid_tiny)
    arr_3d = _to_uint8_thwc(vid_3d)
    arr_tiny = _to_uint8_thwc(vid_tiny)

    iio.imwrite(str(out_dir / "abot5b_causal3d.mp4"), arr_3d, fps=16)
    iio.imwrite(str(out_dir / "abot5b_taew22.mp4"), arr_tiny, fps=16)
    _save_gif(arr_3d, out_dir / "abot5b_rollout.gif", width=448, fps=12, stride=2)

    n = len(arr_3d)
    picks = [2, n // 3, (2 * n) // 3, n - 2]
    _save_dual_row_compare(
        [arr_3d[i] for i in picks],
        [arr_tiny[i] for i in picks],
        "Wan2.2-5B (ABot-World-0-5B-LF) · Causal 3D VAE",
        f"TAEW22 Tiny Streaming VAE (PSNR = {psnr_val:.2f} dB)",
        out_dir / "abot5b_3d_vs_taew22.png",
    )

    summary = {
        "model": "ABot-World-0-5B-LF",
        "frames": int(n),
        "psnr_3d_vs_taew22_db": round(psnr_val, 2),
        "pixel_std_3d": round(float(arr_3d.std()), 2),
        "pixel_std_tiny": round(float(arr_tiny.std()), 2),
    }
    (out_dir / "abot5b_demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[abot5b_demo]", json.dumps(summary), flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Generate coherent causal streaming video demos")
    p.add_argument("--mode", choices=("longlive", "abot5b"), required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--vae-path", required=True)
    p.add_argument("--tiny-vae-path", required=True)
    p.add_argument("--text-encoder-path", required=True)
    p.add_argument("--tokenizer-path", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-chunks", type=int, default=8)
    p.add_argument("--switch-chunk", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.mode == "longlive":
        run_longlive_demo(args)
    else:
        run_abot5b_demo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
