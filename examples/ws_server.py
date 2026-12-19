#!/usr/bin/env python3
"""Minimal /v1/realtime_video/generate WebSocket server (mirroring SGLang Realtime protocol).

Protocol:
  Client -> Server:
    1. {"type": "init", "prompt": "...", "seed": 42}
    2. (async, anytime) {"type": "control", "prompt": "...", "action": [...]}
    3. {"type": "stop"} or socket close -> clean session teardown
  Server -> Client:
    - JSON {"type": "chunk", "chunk_index": i, "frames": T, "height": H, "width": W, "event_id": e}
    - Binary payload: raw uint8 RGB bytes [T, H, W, 3]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from typing import Any

from aiohttp import WSMsgType, web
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

ACTIVE_SESSIONS_KEY: web.AppKey[set[str]] = web.AppKey("active_sessions", set)


def _frames_to_rgb_bytes(frames_bcthw: torch.Tensor) -> bytes:
    vid = ((frames_bcthw[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8)
    return vid.permute(1, 2, 3, 0).contiguous().cpu().numpy().tobytes()


def create_realtime_app(engine: StreamEngine, default_stream_cfg: StreamConfig) -> web.Application:
    """Build an aiohttp web.Application exposing ``/v1/realtime_video/generate``."""
    app = web.Application()
    active_sessions: set[str] = set()
    app[ACTIVE_SESSIONS_KEY] = active_sessions
    # Serialize engine step_session + control pushes across threads/clients cleanly.
    engine_lock = asyncio.Lock()

    async def _on_cleanup(_app: web.Application) -> None:
        engine.close()

    app.on_cleanup.append(_on_cleanup)

    async def handle_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        session = None
        stop_evt = asyncio.Event()
        pending_controls: list[ControlEvent] = []

        try:
            try:
                init_msg = await ws.receive_json()
            except (json.JSONDecodeError, TypeError, ValueError):
                await ws.send_json({"type": "error", "detail": "Invalid JSON in init message"})
                return ws
            if not isinstance(init_msg, dict) or init_msg.get("type") != "init":
                await ws.send_json({"type": "error", "detail": "First message must have type='init'"})
                return ws

            prompt = init_msg.get("prompt", "")
            seed = init_msg.get("seed", 42)
            max_chunks = int(init_msg.get("max_chunks", 0))
            async with engine_lock:
                session = engine.create_session(default_stream_cfg, prompt=prompt, seed=seed)
            active_sessions.add(session.session_id)
            await ws.send_json({"type": "ready", "session_id": session.session_id})

            async def recv_controls() -> None:
                async for msg in ws:
                    if msg.type == WSMsgType.TEXT:
                        try:
                            data: Any = json.loads(msg.data)
                            if not isinstance(data, dict):
                                raise ValueError("control payload must be a JSON object")
                        except (json.JSONDecodeError, TypeError, ValueError):
                            await ws.send_json({"type": "error", "detail": "Malformed control JSON"})
                            continue
                        if data.get("type") == "stop":
                            stop_evt.set()
                            return
                        if data.get("type") == "control":
                            act_raw = data.get("action")
                            act_t = torch.tensor(act_raw, dtype=torch.float32) if act_raw is not None else None
                            # Stamp network arrival time immediately for honest A2F latency.
                            pending_controls.append(
                                ControlEvent(
                                    prompt=data.get("prompt"),
                                    action=act_t,
                                    timestamp_s=time.perf_counter(),
                                )
                            )
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        stop_evt.set()
                        return
                stop_evt.set()

            ctrl_task = asyncio.create_task(recv_controls())
            try:
                emitted = 0
                while not stop_evt.is_set() and (max_chunks <= 0 or emitted < max_chunks):
                    async with engine_lock:
                        while pending_controls:
                            session.push_control(pending_controls.pop(0))
                        chunk = await asyncio.to_thread(engine.step_session, session)
                    rgb_bytes = _frames_to_rgb_bytes(chunk.frames)
                    await ws.send_json(
                        {
                            "type": "chunk",
                            "chunk_index": chunk.chunk_index,
                            "frames": int(chunk.frames.shape[2]),
                            "height": int(chunk.frames.shape[3]),
                            "width": int(chunk.frames.shape[4]),
                            "event_id": chunk.control_event_id,
                            "nbytes": len(rgb_bytes),
                        }
                    )
                    await ws.send_bytes(rgb_bytes)
                    emitted += 1
                await ws.send_json({"type": "summary", "telemetry": session.telemetry.summary()})
            finally:
                stop_evt.set()
                ctrl_task.cancel()
                try:
                    await ctrl_task
                except asyncio.CancelledError:
                    pass
        finally:
            if session is not None:
                active_sessions.discard(session.session_id)
            if not ws.closed:
                await ws.close()
        return ws

    app.router.add_get("/v1/realtime_video/generate", handle_ws)
    return app


def _mock_encoder(text_len: int, text_dim: int):
    def encode(prompt: str) -> torch.Tensor:
        g = torch.Generator().manual_seed(abs(hash(prompt)) % (2**31))
        return torch.randn(1, text_len, text_dim, generator=g)

    return encode


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="nano-live WebSocket server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--mock-cpu", action="store_true")
    p.add_argument("--preset", choices=("wan21_1_3b", "wan22_5b"), default="wan21_1_3b")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--vae-path", type=str, default=None)
    p.add_argument("--text-encoder-path", type=str, default=None)
    p.add_argument("--tokenizer-path", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--vae-device", type=str, default=None)
    p.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="bf16")
    p.add_argument("--quant", choices=("none", "fp8"), default="none")
    p.add_argument("--scheduler", choices=("block_causal", "rolling_fifo"), default="block_causal")
    p.add_argument("--vae-pipeline", choices=("sync", "dual_stream", "disaggregated"), default="dual_stream")
    args = p.parse_args(argv)

    if args.mock_cpu:
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wb = WanConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=wb.dim, ffn_dim=wb.ffn_dim, num_heads=wb.num_heads, num_layers=wb.num_layers,
            in_dim=vae_cfg.z_dim, out_dim=vae_cfg.z_dim, freq_dim=wb.freq_dim,
            text_dim=wb.text_dim, text_len=wb.text_len, rope_max_seq_len=64,
        )
        scfg = StreamConfig(height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4, denoising_steps=(1000.0,))
        ecfg = EngineConfig(wan=wan_cfg, vae=vae_cfg, device="cpu", dtype="fp32", scheduler=args.scheduler)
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

    engine = StreamEngine(ecfg, prompt_encoder=encoder)
    app = create_realtime_app(engine, scfg)
    web.run_app(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
