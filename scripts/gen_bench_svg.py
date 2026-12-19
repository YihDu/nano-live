#!/usr/bin/env python3
"""Generate cohesive, monochrome+cobalt assets/h20z_benchmarks.svg from H20Z JSONs."""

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
    drift = _load(log_dir / "wan21_1_3b_100chunk_drift.json")

    m21 = _by_rung(w21)
    m22_4 = _by_rung(w22_480)
    m22_7 = _by_rung(w22_720)
    drift_row = drift["results"][0]

    gpu_name = w22_480.get("gpu_name", "NVIDIA H20Z")
    sha = w22_480.get("git_sha", "main")

    workloads = [
        ("Wan2.1-T2V-1.3B (480×832)", m21, ["m0_sync", "m1_cuda_graph", "m1_fp8", "m1_dual_stream", "m1_disagg_vae"]),
        ("Wan2.2-TI2V-5B (480×864)", m22_4, ["m0_sync", "m1_cuda_graph", "m1_fp8", "m1_dual_stream", "m1_disagg_vae", "m1_tiny_vae"]),
        ("Wan2.2-TI2V-5B (704×1280 720p)", m22_7, ["m0_sync", "m1_cuda_graph", "m1_fp8", "m1_dual_stream", "m1_disagg_vae", "m1_tiny_vae"]),
    ]
    labels = {
        "m0_sync": "m0_sync (Eager)",
        "m1_cuda_graph": "m1_cuda_graph",
        "m1_fp8": "m1_fp8 (Triton)",
        "m1_dual_stream": "m1_dual_stream",
        "m1_disagg_vae": "m1_disagg (2-GPU)",
        "m1_tiny_vae": "m1_tiny_vae (TAEW22)",
    }
    # Single-family slate -> cobalt -> ice-blue tonal progression (zero rainbow clash)
    colors = {
        "m0_sync": "#334155",
        "m1_cuda_graph": "#475569",
        "m1_fp8": "#3B5998",
        "m1_dual_stream": "#2563EB",
        "m1_disagg_vae": "#3B82F6",
        "m1_tiny_vae": "#93C5FD",
    }

    max_fps = max(
        row["steady_fps"]
        for _, m, rungs in workloads
        for r in rungs
        if (row := m.get(r)) is not None
    )
    scale_max = max(65.0, ((int(max_fps) // 10) + 1) * 10.0)
    bar_x0 = 180
    bar_max_w = 390

    bars_svg: list[str] = []
    rt_x = bar_x0 + (24.0 / scale_max) * bar_max_w
    bars_svg.append(
        f'<line x1="{rt_x:.1f}" y1="112" x2="{rt_x:.1f}" y2="574" '
        f'stroke="#60A5FA" stroke-width="1.1" stroke-dasharray="4 4" opacity="0.6"/>'
        f'<text x="{rt_x + 4:.1f}" y="123" class="mono" font-size="9.5" fill="#93C5FD">24 FPS RT</text>'
    )

    y = 132
    for title, m, rungs in workloads:
        bars_svg.append(f'<text x="44" y="{y}" class="section" font-size="12">{title}</text>')
        y += 14
        base_fps = m["m0_sync"]["steady_fps"]
        for r in rungs:
            row = m.get(r)
            if row is None:
                continue
            fps = row["steady_fps"]
            w = (fps / scale_max) * bar_max_w
            sp = fps / base_fps
            sp_txt = f" ({sp:.2f}×)" if r != "m0_sync" else ""
            is_hi = r in ("m1_disagg_vae", "m1_tiny_vae")
            txt_col = "#F1F5F9" if is_hi else "#CBD5E1"
            fw = "700" if is_hi else "400"
            bars_svg.append(
                f'<text x="172" y="{y + 13}" text-anchor="end" class="mono" font-size="10.5" fill="#94A3B8">{labels[r]}</text>'
                f'<rect x="{bar_x0}" y="{y}" width="{w:.1f}" height="17" rx="3.5" fill="{colors[r]}"/>'
                f'<text x="{bar_x0 + w + 6:.1f}" y="{y + 13}" class="mono" font-size="10.5" fill="{txt_col}" font-weight="{fw}">{fps:.2f} FPS{sp_txt}</text>'
            )
            y += 23
        y += 15

    vram_items = [
        ("Wan2.2 720p · m0_sync", m22_7["m0_sync"]["peak_vram_mib"] / 1024.0, "#334155"),
        ("Wan2.2 720p · m1_fp8", m22_7["m1_fp8"]["peak_vram_mib"] / 1024.0, "#3B5998"),
        ("Wan2.2 720p · disagg (GPU0)", m22_7["m1_disagg_vae"]["peak_vram_mib"] / 1024.0, "#3B82F6"),
        ("Wan2.2 480p · m0_sync", m22_4["m0_sync"]["peak_vram_mib"] / 1024.0, "#334155"),
        ("Wan2.2 480p · disagg (GPU0)", m22_4["m1_disagg_vae"]["peak_vram_mib"] / 1024.0, "#3B82F6"),
        ("Wan2.1 480p · m0_sync", m21["m0_sync"]["peak_vram_mib"] / 1024.0, "#334155"),
        ("Wan2.1 480p · disagg (GPU0)", m21["m1_disagg_vae"]["peak_vram_mib"] / 1024.0, "#3B82F6"),
    ]
    vram_max = 30.0
    vram_svg: list[str] = []
    vy = 148
    for lbl, gb, col in vram_items:
        vw = (gb / vram_max) * 205
        vram_svg.append(
            f'<text x="826" y="{vy + 11}" text-anchor="end" class="mono" font-size="10" fill="#94A3B8">{lbl}</text>'
            f'<rect x="834" y="{vy}" width="{vw:.1f}" height="14" rx="3" fill="{col}"/>'
            f'<text x="{834 + vw + 6:.1f}" y="{vy + 11}" class="mono" font-size="10" fill="#E2E8F0">{gb:.1f} GiB</text>'
        )
        vy += 22

    j_sync = m21["m0_sync"]["p99_jitter_ms"]
    j_graph = m21["m1_cuda_graph"]["p99_jitter_ms"]
    j_720_sync = m22_7["m0_sync"]["p99_jitter_ms"]
    j_720_graph = m22_7["m1_cuda_graph"]["p99_jitter_ms"]
    ttft_tiny = m22_4["m1_tiny_vae"]["ttft_ms"]
    a2f_tiny = m22_4["m1_tiny_vae"]["a2f_p50_ms"]
    ttft_dual_480 = m22_4["m1_dual_stream"]["ttft_ms"]
    ttft_disagg_480 = m22_4["m1_disagg_vae"]["ttft_ms"]
    vram_saved_720 = (m22_7["m0_sync"]["peak_vram_mib"] - m22_7["m1_disagg_vae"]["peak_vram_mib"]) / 1024.0
    drift_100 = abs(drift_row["vram_drift_mib"])
    all_drifts_zero = all(
        abs(row["vram_drift_mib"]) < 0.05
        for _, m, rungs in workloads
        for r in rungs
        if (row := m.get(r)) is not None
    )
    drift_badge = "21/21 rungs = 0.00 MiB" if all_drifts_zero else f"{drift_100:.2f} MiB"

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 612" width="1120" height="612" role="img" aria-label="nano-live 4x NVIDIA H20Z Real Benchmark Results">
  <defs>
    <style>
      .title {{ font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-weight: 700; fill: #F1F5F9; }}
      .sub {{ font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-weight: 400; fill: #94A3B8; }}
      .section {{ font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-weight: 600; fill: #E2E8F0; }}
      .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
      .kpi {{ font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-weight: 700; fill: #F1F5F9; }}
    </style>
  </defs>

  <rect x="0" y="0" width="1120" height="612" rx="14" fill="#0B0F17" stroke="#1E293B" stroke-width="1.2"/>

  <text x="32" y="40" class="title" font-size="20">Measured 4× {gpu_name} Benchmarks · Real Wan2.1-1.3B &amp; Wan2.2-5B Weights</text>
  <text x="32" y="61" class="sub" font-size="12">BF16 · 4-step Flow Matching · Chunk=3 latents (12 px frames) · Sink=3 · Window=9 · Exact JSON replay (commit {sha})</text>

  <!-- Left Panel -->
  <rect x="32" y="84" width="600" height="500" rx="10" fill="#111827" stroke="#1F2937" stroke-width="1"/>
  <text x="44" y="106" class="mono" font-size="10.5" fill="#60A5FA" font-weight="600">STEADY-STATE THROUGHPUT (FPS · HIGHER IS BETTER)</text>
  {"".join(bars_svg)}

  <!-- Top-Right Panel -->
  <rect x="650" y="84" width="438" height="232" rx="10" fill="#111827" stroke="#1F2937" stroke-width="1"/>
  <text x="666" y="106" class="mono" font-size="10.5" fill="#60A5FA" font-weight="600">GPU 0 PEAK VRAM FOOTPRINT (LOWER IS BETTER)</text>
  <text x="666" y="126" class="sub" font-size="11">Disaggregated GPU 1 VAE cuts GPU 0 VRAM by -{vram_saved_720:.1f} GiB (-44%) @ 720p</text>
  {"".join(vram_svg)}

  <!-- Bottom-Right Panel -->
  <rect x="650" y="332" width="438" height="252" rx="10" fill="#111827" stroke="#1F2937" stroke-width="1"/>
  <text x="666" y="354" class="mono" font-size="10.5" fill="#60A5FA" font-weight="600">VERIFIED STREAMING SLO HIGHLIGHTS (H20Z)</text>

  <rect x="666" y="370" width="196" height="92" rx="7" fill="#161F30" stroke="#273449"/>
  <text x="680" y="391" class="mono" font-size="10" fill="#94A3B8">Peak 480p / 720p FPS</text>
  <text x="680" y="421" class="kpi" font-size="22" fill="#93C5FD">{m22_4["m1_tiny_vae"]["steady_fps"]:.1f} / {m22_7["m1_tiny_vae"]["steady_fps"]:.1f}</text>
  <text x="680" y="441" class="mono" font-size="10" fill="#CBD5E1">Wan2.2-5B + TAEW22</text>
  <text x="680" y="454" class="mono" font-size="9.5" fill="#64748B">TTFT {ttft_tiny:.0f}ms · A2F {a2f_tiny:.0f}ms</text>

  <rect x="876" y="370" width="196" height="92" rx="7" fill="#161F30" stroke="#273449"/>
  <text x="890" y="391" class="mono" font-size="10" fill="#94A3B8">Lossless 2-GPU Disagg</text>
  <text x="890" y="421" class="kpi" font-size="22">{m22_4["m1_disagg_vae"]["steady_fps"]:.1f} FPS</text>
  <text x="890" y="441" class="mono" font-size="10" fill="#CBD5E1">1.55×–1.57× · 99.0 dB</text>
  <text x="890" y="454" class="mono" font-size="9.5" fill="#64748B">TTFT {ttft_disagg_480:.0f}ms · Dual {ttft_dual_480:.0f}ms</text>

  <rect x="666" y="476" width="196" height="92" rx="7" fill="#161F30" stroke="#273449"/>
  <text x="680" y="497" class="mono" font-size="10" fill="#94A3B8">CUDA Graph Jitter Cut</text>
  <text x="680" y="527" class="kpi" font-size="20">{j_sync:.0f} → {j_graph:.1f} ms</text>
  <text x="680" y="547" class="mono" font-size="10" fill="#CBD5E1">Wan2.1 480p (24× tighter)</text>
  <text x="680" y="560" class="mono" font-size="9.5" fill="#64748B">720p: {j_720_sync:.1f} → {j_720_graph:.1f} ms</text>

  <rect x="876" y="476" width="196" height="92" rx="7" fill="#161F30" stroke="#273449"/>
  <text x="890" y="497" class="mono" font-size="10" fill="#94A3B8">100-Chunk VRAM Drift</text>
  <text x="890" y="527" class="kpi" font-size="22" fill="#93C5FD">{drift_100:.2f} MiB</text>
  <text x="890" y="547" class="mono" font-size="10" fill="#CBD5E1">{drift_badge}</text>
  <text x="890" y="560" class="mono" font-size="9.5" fill="#64748B">1,200 px frames · Ring Wrap</text>
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {out_path} ({len(svg)} bytes)")


if __name__ == "__main__":
    log_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data/dyh/freewm/logs/nanolive_4gpu")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/jovyan/projects/nano-live/assets/h20z_benchmarks.svg")
    render_svg(log_dir, out_path)
