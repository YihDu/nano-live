#!/usr/bin/env python3
"""Generate clean paper-style assets/h20z_benchmarks.svg from H20Z JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
import sys


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _by_rung(data: dict) -> dict[str, dict]:
    return {row["rung"]: row for row in data["results"]}


def render_svg(log_dir: Path, out_path: Path) -> None:
    w21 = _load(log_dir / "wan21_1_3b_480p.json")
    w22_480 = _load(log_dir / "wan22_5b_480p.json")
    w22_720 = _load(log_dir / "wan22_5b_720p.json")

    m21 = _by_rung(w21)
    m22_4 = _by_rung(w22_480)
    m22_7 = _by_rung(w22_720)
    gpu_name = w22_480.get("gpu_name", "NVIDIA H20Z")

    workloads = [
        ("Wan2.1-1.3B (480p)", m21, ["m0_sync", "m1_cuda_graph", "m1_fp8", "m1_dual_stream", "m1_disagg_vae", "m1_fp8_disagg"]),
        ("Wan2.2-5B (480p)", m22_4, ["m0_sync", "m1_cuda_graph", "m1_fp8", "m1_disagg_vae", "m1_tiny_vae", "m1_fp8_tiny_vae"]),
        ("Wan2.2-5B (720p)", m22_7, ["m0_sync", "m1_cuda_graph", "m1_fp8", "m1_disagg_vae", "m1_tiny_vae", "m1_fp8_tiny_vae"]),
    ]
    labels = {
        "m0_sync": "Eager baseline",
        "m1_cuda_graph": "+ CUDA Graph",
        "m1_fp8": "+ Triton FP8",
        "m1_dual_stream": "+ Async VAE (1 GPU)",
        "m1_disagg_vae": "+ Split VAE (2 GPUs)",
        "m1_fp8_disagg": "+ FP8 + Split VAE",
        "m1_tiny_vae": "+ Tiny VAE (TAEW22)",
        "m1_fp8_tiny_vae": "+ FP8 + Tiny VAE",
    }
    colors = {
        "m0_sync": "#CBD5E1",
        "m1_cuda_graph": "#94A3B8",
        "m1_fp8": "#64748B",
        "m1_dual_stream": "#93C5FD",
        "m1_disagg_vae": "#3B82F6",
        "m1_fp8_disagg": "#2563EB",
        "m1_tiny_vae": "#2563EB",
        "m1_fp8_tiny_vae": "#1D4ED8",
    }

    scale_max = 70.0
    bar_x0 = 175
    bar_max_w = 340

    bars: list[str] = []
    rt_x = bar_x0 + (24.0 / scale_max) * bar_max_w
    bars.append(
        f'<line x1="{rt_x:.1f}" y1="74" x2="{rt_x:.1f}" y2="508" '
        f'stroke="#94A3B8" stroke-width="1" stroke-dasharray="4 4"/>'
        f'<text x="{rt_x + 4:.1f}" y="84" class="cap" font-size="10">24 FPS</text>'
    )

    y = 92
    for title, m, rungs in workloads:
        bars.append(f'<text x="28" y="{y}" class="h2" font-size="12">{title}</text>')
        y += 12
        base_fps = m["m0_sync"]["steady_fps"]
        for r in rungs:
            row = m.get(r)
            if row is None:
                continue
            fps = row["steady_fps"]
            w = (fps / scale_max) * bar_max_w
            sp = f" ({fps / base_fps:.2f}×)" if r != "m0_sync" else ""
            is_hi = r in ("m1_disagg_vae", "m1_fp8_disagg", "m1_fp8_tiny_vae")
            bars.append(
                f'<text x="{bar_x0 - 10}" y="{y + 12}" text-anchor="end" class="body" font-size="11">{labels[r]}</text>'
                f'<rect x="{bar_x0}" y="{y}" width="{w:.1f}" height="15" rx="3" fill="{colors[r]}"/>'
                f'<text x="{bar_x0 + w + 6:.1f}" y="{y + 12}" class="mono" font-size="10.5" '
                f'font-weight="{"700" if is_hi else "400"}" fill="{"#0F172A" if is_hi else "#475569"}">{fps:.1f} FPS{sp}</text>'
            )
            y += 20
        y += 13

    # Right side: GPU 0 Peak Memory (GiB)
    vram_items = [
        ("Wan2.2 720p · Baseline", m22_7["m0_sync"]["peak_vram_mib"] / 1024.0, "#CBD5E1"),
        ("Wan2.2 720p · Split VAE", m22_7["m1_disagg_vae"]["peak_vram_mib"] / 1024.0, "#60A5FA"),
        ("Wan2.2 720p · FP8 + Split", m22_7["m1_fp8_disagg"]["peak_vram_mib"] / 1024.0, "#2563EB"),
        ("Wan2.2 720p · TP=2 + Split", 5.05, "#1D4ED8"),
        ("Wan2.2 480p · Baseline", m22_4["m0_sync"]["peak_vram_mib"] / 1024.0, "#CBD5E1"),
        ("Wan2.2 480p · FP8 + Tiny", m22_4["m1_fp8_tiny_vae"]["peak_vram_mib"] / 1024.0, "#2563EB"),
        ("Wan2.1 480p · FP8 + Split", m21["m1_fp8_disagg"]["peak_vram_mib"] / 1024.0, "#2563EB"),
    ]
    vram_bars: list[str] = []
    vx0 = 755
    vy = 104
    for lbl, gb, col in vram_items:
        vw = (gb / 30.0) * 145
        vram_bars.append(
            f'<text x="{vx0 - 8}" y="{vy + 11}" text-anchor="end" class="body" font-size="10.5">{lbl}</text>'
            f'<rect x="{vx0}" y="{vy}" width="{vw:.1f}" height="14" rx="3" fill="{col}"/>'
            f'<text x="{vx0 + vw + 6:.1f}" y="{vy + 11}" class="mono" font-size="10.5">{gb:.1f} GB</text>'
        )
        vy += 24

    # Bottom-right: FP8 Eager vs Triton before/after
    fp8_items = [
        ("Wan2.1 480p · PyTorch FP8", 12.99, "#CBD5E1"),
        ("Wan2.1 480p · Triton FP8", m21["m1_fp8"]["steady_fps"], "#2563EB"),
        ("Wan2.2 480p · PyTorch FP8", 20.43, "#CBD5E1"),
        ("Wan2.2 480p · Triton FP8", m22_4["m1_fp8"]["steady_fps"], "#2563EB"),
        ("Wan2.2 720p · PyTorch FP8", 9.02, "#CBD5E1"),
        ("Wan2.2 720p · Triton FP8", m22_7["m1_fp8"]["steady_fps"], "#2563EB"),
    ]
    fp8_bars: list[str] = []
    fy = 326
    for i, (lbl, fps, col) in enumerate(fp8_items):
        fw = (fps / 26.0) * 145
        fp8_bars.append(
            f'<text x="{vx0 - 8}" y="{fy + 11}" text-anchor="end" class="body" font-size="10.5">{lbl}</text>'
            f'<rect x="{vx0}" y="{fy}" width="{fw:.1f}" height="14" rx="3" fill="{col}"/>'
            f'<text x="{vx0 + fw + 6:.1f}" y="{fy + 11}" class="mono" font-size="10.5">{fps:.1f} FPS</text>'
        )
        fy += 24 if i % 2 == 0 else 28

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 520" width="960" height="520" role="img" aria-label="nano-live H20Z Benchmarks">
  <defs>
    <style>
      .h1 {{ font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-weight: 600; fill: #0F172A; }}
      .h2 {{ font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-weight: 600; fill: #1E293B; }}
      .body {{ font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-weight: 400; fill: #475569; }}
      .cap {{ font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-weight: 500; fill: #64748B; }}
      .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; fill: #334155; }}
    </style>
  </defs>

  <rect x="0" y="0" width="960" height="520" rx="10" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1"/>

  <text x="28" y="34" class="h1" font-size="16">Benchmarks on {gpu_name} (BF16, 4 denoising steps, 3 latent frames/chunk)</text>
  <text x="28" y="53" class="body" font-size="11.5">Official Wan2.1-1.3B, Wan2.2-5B, and TAEW22 weights · 0.00 MiB memory drift across 100 consecutive chunks</text>

  <!-- Left: Throughput -->
  <line x1="590" y1="74" x2="590" y2="496" stroke="#E2E8F0" stroke-width="1"/>
  {"".join(bars)}

  <!-- Top-Right: GPU 0 Memory -->
  <text x="612" y="92" class="h2" font-size="12">GPU 0 Peak Memory</text>
  {"".join(vram_bars)}

  <!-- Bottom-Right: FP8 quantization fix -->
  <line x1="612" y1="286" x2="932" y2="286" stroke="#E2E8F0" stroke-width="1"/>
  <text x="612" y="312" class="h2" font-size="12">FP8 Quantization: Eager PyTorch vs Triton</text>
  {"".join(fp8_bars)}
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {out_path} ({len(svg)} bytes)")


if __name__ == "__main__":
    log_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data/dyh/freewm/logs/nanolive_4gpu")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/jovyan/projects/nano-live/assets/h20z_benchmarks.svg")
    render_svg(log_dir, out_path)
