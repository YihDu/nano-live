"""Tier-1 CPU E2E tests for StreamEngine, BlockCausalScheduler, PacingBuffer, kv_recache, and guardrails."""

from __future__ import annotations

import ast
from pathlib import Path
import time
import unittest

import torch

from nanolive import (
    BufferedChunk,
    ControlEvent,
    EngineConfig,
    PacingBuffer,
    PreemptionPolicy,
    RoPEPolicy,
    StreamConfig,
    StreamEngine,
    VAEConfig,
    WanConfig,
)


def _mock_prompt_encoder(text_len: int, text_dim: int):
    def encode(prompt: str) -> torch.Tensor:
        g = torch.Generator().manual_seed(abs(hash(prompt)) % (2**31))
        return torch.randn(1, text_len, text_dim, generator=g)

    return encode


class TestSchedulerSessionAndGuardrails(unittest.TestCase):
    def _make_engine(self) -> tuple[StreamEngine, WanConfig, VAEConfig]:
        wan = WanConfig.tiny_for_test("wan21")
        vae = VAEConfig.tiny_for_test("wan21")
        # Align Wan z_dim with tiny VAE z_dim=4 for fast E2E CPU test.
        wan_aligned = WanConfig(
            dim=wan.dim,
            ffn_dim=wan.ffn_dim,
            num_heads=wan.num_heads,
            num_layers=wan.num_layers,
            in_dim=vae.z_dim,
            out_dim=vae.z_dim,
            freq_dim=wan.freq_dim,
            text_dim=wan.text_dim,
            text_len=wan.text_len,
            rope_max_seq_len=64,
            vae_variant="wan21",
        )
        engine = StreamEngine(
            EngineConfig(wan=wan_aligned, vae=vae, device="cpu", dtype="fp32"),
            prompt_encoder=_mock_prompt_encoder(wan_aligned.text_len, wan_aligned.text_dim),
        )
        return engine, wan_aligned, vae

    def test_e2e_stream_ttft_boost_and_kv_recache_preserves_sink(self) -> None:
        torch.manual_seed(0)
        engine, _, _ = self._make_engine()
        scfg = StreamConfig(
            height=16,
            width=16,
            chunk_frames=2,
            first_chunk_frames=1,  # TTFT boost on chunk 0 -> 1 pixel frame (aligns with sink_frames=1)
            sink_frames=1,
            window_frames=4,
            denoising_steps=(1000.0, 500.0),
            rope_policy=RoPEPolicy.POST_ROPE_REWIND,
            rope_refresh_frame=14,
            preemption=PreemptionPolicy.DROP_STALE,
        )
        session = engine.create_session(scfg, prompt="sunny street", seed=42)

        chunks = list(engine.stream(session, num_chunks=5))
        self.assertEqual(chunks[0].frames.shape, (1, 3, 1, 16, 16))
        for c in chunks[1:]:
            self.assertEqual(c.frames.shape, (1, 3, 8, 16, 16))
            self.assertTrue(torch.isfinite(c.frames).all())

        # Snapshot sink tokens & cross-attn cache before mid-stream prompt switch.
        kv = session.state_pool.self_attn
        sink_before = kv.slab[:, :, :, : kv.sink_tokens].clone()
        cross_before = session.state_pool.cross_attn.layers[0].k.clone()

        # Push prompt switch (absent camera_pose/action remain strictly None).
        evt = ControlEvent(prompt="heavy snow at night")
        self.assertIsNone(evt.camera_pose)
        self.assertIsNone(evt.action)
        session.push_control(evt)

        next_chunk = engine.step_session(session)
        self.assertTrue(torch.isfinite(next_chunk.frames).all())

        # LongLive kv_recache invariants: sink bit-exact preserved, cross-attn refreshed.
        self.assertTrue(torch.equal(kv.slab[:, :, :, : kv.sink_tokens], sink_before))
        self.assertFalse(torch.allclose(session.state_pool.cross_attn.layers[0].k, cross_before))

        summary = session.telemetry.summary()
        self.assertIsNotNone(summary["ttft_ms"])
        self.assertGreater(summary["action_to_frame_p50_ms"], 0.0)
        self.assertEqual(summary["total_pixel_frames"], 1 + 5 * 8)

    def test_pacing_buffer_preemption_policies(self) -> None:
        now = time.perf_counter()
        dummy = torch.zeros(1, 3, 4, 8, 8)

        buf_drop = PacingBuffer(policy=PreemptionPolicy.DROP_STALE, max_chunks=4)
        for i in range(3):
            buf_drop.push(BufferedChunk(dummy, i, 0, now))
        self.assertEqual(buf_drop.preempt(), 3)
        self.assertEqual(len(buf_drop), 0)

        buf_smooth = PacingBuffer(policy=PreemptionPolicy.SMOOTH_CUT, max_chunks=4)
        for i in range(3):
            buf_smooth.push(BufferedChunk(dummy, i, 0, now))
        self.assertEqual(buf_smooth.preempt(), 2)
        self.assertEqual(len(buf_smooth), 1)
        head = buf_smooth.pop()
        assert head is not None
        self.assertEqual(head.chunk_index, 0)

    def test_session_fork_isolation(self) -> None:
        engine, _, _ = self._make_engine()
        scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4, denoising_steps=(1000.0,)
        )
        parent = engine.create_session(scfg, prompt="forest", seed=1)
        _ = engine.step_session(parent)
        child = parent.fork("branch-1")
        child.push_control(ControlEvent(prompt="desert"))
        _ = engine.step_session(child)
        self.assertEqual(parent.chunk_index, 1)
        self.assertEqual(child.chunk_index, 2)
        self.assertFalse(
            torch.equal(parent.state_pool.self_attn.slab, child.state_pool.self_attn.slab)
        )

    def test_engineering_guardrails_imports_syncs_and_loc_budget(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        pkg_root = repo_root / "nanolive"
        forbidden_imports = {"diffusers", "peft", "accelerate", "vllm", "sglang", "cv2"}
        hot_path_files = {
            "wan_dit.py", "attention.py", "kv_cache.py", "kernels.py",
            "linear.py", "stream_vae.py", "tiny_vae.py", "scheduler.py",
            "context.py", "runner.py", "adapters.py",
        }
        forbidden_sync_attrs = {"item", "tolist", "cpu", "numpy"}

        total_code_lines = 0
        for py_file in sorted(pkg_root.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))

            # Exclude docstrings, blanks, and comments per ENGINEERING.md Section 1.
            doc_lines: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if (
                        node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    ):
                        for ln in range(node.body[0].lineno, (node.body[0].end_lineno or node.body[0].lineno) + 1):
                            doc_lines.add(ln)
            file_code_lines = 0
            for idx, line in enumerate(src.splitlines(), 1):
                stripped = line.strip()
                if idx not in doc_lines and stripped and not stripped.startswith("#"):
                    file_code_lines += 1
                    total_code_lines += 1
            self.assertLessEqual(file_code_lines, 300, f"{py_file} code LOC {file_code_lines} exceeded 300")

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_imports, f"Forbidden import {top} in {py_file}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden_imports, f"Forbidden import {top} in {py_file}")
                elif py_file.name in hot_path_files and isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_sync_attrs:
                        self.fail(f"Host-sync call .{node.func.attr}() in hot path {py_file}:{node.lineno}")

        self.assertLessEqual(total_code_lines, 3000, f"Core LOC {total_code_lines} exceeded 3000")


if __name__ == "__main__":
    unittest.main()
