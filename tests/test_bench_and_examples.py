"""Tier-1 CPU tests for bench.py, examples/stream_mp4.py, and examples/ws_server.py."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from aiohttp.test_utils import TestClient, TestServer

import bench
from examples import stream_mp4
from examples.ws_server import ACTIVE_SESSIONS_KEY, _mock_encoder, create_realtime_app
from nanolive import EngineConfig, StreamConfig, StreamEngine, VAEConfig, WanConfig


class TestBenchAndExamples(unittest.TestCase):
    def test_bench_dry_run_cpu_writes_valid_6metric_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "bench_report.json"
            rc = bench.main(
                ["--dry-run-cpu", "--warmup", "2", "--iters", "3", "--output-json", str(out_json)]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            for key in (
                "git_sha", "gpu_name", "torch_version", "triton_version",
                "resolution", "chunk_frames", "steps", "results",
            ):
                self.assertIn(key, payload)
            rungs = {r["rung"]: r for r in payload["results"]}
            for expected in (
                "m0_sync", "m1_cuda_graph", "m1_fp8", "m1_dual_stream",
                "m1_disagg_vae", "m1_tiny_vae", "m2_rolling_fifo",
            ):
                self.assertIn(expected, rungs)
                self.assertGreater(rungs[expected]["steady_fps"], 0.0)
                self.assertGreater(rungs[expected]["ttft_ms"], 0.0)
                self.assertGreater(rungs[expected]["a2f_p50_ms"], 0.0)
            # Fair apples-to-apples PSNR invariants across exact BF16/FP32 rungs & shared FP8 weights.
            self.assertEqual(rungs["m0_sync"]["psnr_db"], "Ref")
            self.assertGreaterEqual(rungs["m1_cuda_graph"]["psnr_db"], 90.0)
            self.assertGreaterEqual(rungs["m1_dual_stream"]["psnr_db"], 90.0)
            self.assertGreaterEqual(rungs["m1_disagg_vae"]["psnr_db"], 90.0)
            self.assertGreaterEqual(rungs["m1_fp8"]["psnr_db"], 25.0)

    def test_stream_mp4_example_mock_cpu(self) -> None:
        rc = stream_mp4.main(["--mock-cpu", "--num-chunks", "3", "--switch-chunk", "2"])
        self.assertEqual(rc, 0)

    def test_ws_server_realtime_protocol_malformed_json_and_teardown(self) -> None:
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wb = WanConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=wb.dim, ffn_dim=wb.ffn_dim, num_heads=wb.num_heads, num_layers=wb.num_layers,
            in_dim=vae_cfg.z_dim, out_dim=vae_cfg.z_dim, freq_dim=wb.freq_dim,
            text_dim=wb.text_dim, text_len=wb.text_len, rope_max_seq_len=64,
        )
        scfg = StreamConfig(height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4, denoising_steps=(1000.0,))

        async def _run() -> None:
            engine = StreamEngine(
                EngineConfig(wan=wan_cfg, vae=vae_cfg, device="cpu", dtype="fp32"),
                prompt_encoder=_mock_encoder(wan_cfg.text_len, wan_cfg.text_dim),
            )
            app = create_realtime_app(engine, scfg)
            async with TestClient(TestServer(app)) as client:
                async with client.ws_connect("/v1/realtime_video/generate") as ws:
                    await ws.send_json({"type": "init", "prompt": "sunny beach", "max_chunks": 3, "seed": 7})
                    ready = await ws.receive_json()
                    self.assertEqual(ready["type"], "ready")
                    self.assertEqual(len(app[ACTIVE_SESSIONS_KEY]), 1)

                    received_chunks = 0
                    saw_error = False
                    while True:
                        msg = await ws.receive()
                        if msg.type.name == "TEXT":
                            data = json.loads(msg.data)
                            if data["type"] == "error":
                                saw_error = True
                            elif data["type"] == "chunk":
                                bin_msg = await ws.receive()
                                self.assertEqual(len(bin_msg.data), data["nbytes"])
                                received_chunks += 1
                                if received_chunks == 1:
                                    # Send malformed JSON + valid control; server must stay alive!
                                    await ws.send_str("{bad-json")
                                    await ws.send_json({"type": "control", "prompt": "snowy storm"})
                            elif data["type"] == "summary":
                                self.assertGreater(data["telemetry"]["total_pixel_frames"], 0)
                                break
                    self.assertEqual(received_chunks, 3)
                    self.assertTrue(saw_error)
                await asyncio.sleep(0.05)
                self.assertEqual(len(app[ACTIVE_SESSIONS_KEY]), 0)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
