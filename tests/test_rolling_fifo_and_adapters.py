"""Tier-1 CPU tests for RollingFIFOScheduler (M=K), ActionConditionAdapter, and Carbon M2 invariants."""

from __future__ import annotations

import unittest

import torch

from nanolive import (
    ActionConditionAdapter,
    CausalWanDiT,
    ControlEvent,
    EngineConfig,
    RollingFIFOScheduler,
    StreamConfig,
    StreamEngine,
    VAEConfig,
    WanConfig,
)
from nanolive.context import StepMeta
from nanolive.engine import CUDAGraphRunner


class TestRollingFIFOAndAdapters(unittest.TestCase):
    def _configs(self, rope_max_seq_len: int = 64) -> tuple[WanConfig, VAEConfig, StreamConfig]:
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wb = WanConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=wb.dim, ffn_dim=wb.ffn_dim, num_heads=wb.num_heads, num_layers=wb.num_layers,
            in_dim=vae_cfg.z_dim, out_dim=vae_cfg.z_dim, freq_dim=wb.freq_dim,
            text_dim=wb.text_dim, text_len=wb.text_len, rope_max_seq_len=rope_max_seq_len,
        )
        scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4,
            denoising_steps=(1000.0, 750.0, 500.0),
            rope_refresh_frame=min(20, rope_max_seq_len),
        )
        return wan_cfg, vae_cfg, scfg

    def test_rolling_fifo_infinite_rewind_recache_a2f_and_no_dead_graphs(self) -> None:
        torch.manual_seed(21)
        wan_cfg, vae_cfg, scfg = self._configs(rope_max_seq_len=20)
        ecfg = EngineConfig(wan=wan_cfg, vae=vae_cfg, scheduler="rolling_fifo", use_cuda_graph=True)
        ctx_a = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)
        ctx_b = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)

        with StreamEngine(ecfg) as engine:
            session = engine.create_session(scfg, context_embeds=ctx_a, seed=5)
            # Run 12 chunks (> rope_max_seq_len=20) -> proves P0-1 rewind triggers before M*C overflow.
            outs = list(engine.stream(session, num_chunks=12))
            self.assertEqual(outs[0].frames.shape, (1, 3, 5, 16, 16))
            for o in outs[1:]:
                self.assertEqual(o.frames.shape, (1, 3, 8, 16, 16))
                self.assertTrue(torch.isfinite(o.frames).all())
            self.assertGreaterEqual(session.state_pool.self_attn.rewind_count, 2)

            # Verify P1-3: priming did NOT capture dead transient (n_active < M) CUDA Graph variants!
            runner = engine._get_runner(scfg.latent_spatial_hw(vae_cfg))
            self.assertIsInstance(runner, CUDAGraphRunner)
            active_chunks_captured = {k[4] for k in runner._variants if k[0] == "denoise"}
            self.assertEqual(active_chunks_captured, {3})

            # Verify P1-4: action event propagates M=3 ticks through FIFO before stamping emitted chunk.
            action_evt = session.push_control(ControlEvent(action=torch.randn(1, 6)))
            emitted_ids = [engine.step_session(session).control_event_id for _ in range(3)]
            self.assertNotEqual(emitted_ids[0], action_evt.event_id)
            self.assertEqual(emitted_ids[-1], action_evt.event_id)

            # Verify P1-1 & fork: prompt switch clears stale FIFO window cleanly.
            forked = session.fork("fifo-branch")
            forked.push_control(ControlEvent(context_embeds=ctx_b))
            out_fork = engine.step_session(forked)
            self.assertTrue(torch.isfinite(out_fork.frames).all())
            self.assertFalse(
                torch.equal(
                    session.state_pool.extra_banks[RollingFIFOScheduler.BANK_KEY],
                    forked.state_pool.extra_banks[RollingFIFOScheduler.BANK_KEY],
                )
            )

    def test_rolling_fifo_rejects_nonuniform_and_partial_sink_preserved(self) -> None:
        wan_cfg, vae_cfg, _ = self._configs()
        bad_scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, first_chunk_frames=1,
            sink_frames=1, window_frames=4, denoising_steps=(1000.0, 500.0),
        )
        ctx = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)
        with StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, scheduler="rolling_fifo")) as eng:
            with self.assertRaises(ValueError):
                eng.create_session(bad_scfg, context_embeds=ctx)

        # P1-2: sink_frames=3 not divisible by chunk_frames=2 fails fast.
        with self.assertRaises(ValueError):
            StreamConfig(height=16, width=16, chunk_frames=2, sink_frames=3, window_frames=4)

        # P1-2: partial sink (sink_frames=4, chunk_frames=2, recache after 1 chunk) preserves 2 sink frames.
        scfg_p = StreamConfig(height=16, width=16, chunk_frames=2, sink_frames=4, window_frames=4, denoising_steps=(1000.0,))
        with StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg)) as eng:
            sess = eng.create_session(scfg_p, context_embeds=ctx, seed=1)
            _ = eng.step_session(sess)
            kv = sess.state_pool.self_attn
            kept_before = kv.slab[:, :, :, : kv.valid_hist_tokens].clone()
            sess.push_control(ControlEvent(context_embeds=torch.randn_like(ctx)))
            _ = eng.step_session(sess)
            self.assertTrue(torch.equal(kv.slab[:, :, :, : kept_before.shape[3]], kept_before))

    def test_action_adapter_3d_frames_zero_perturbation_and_graph_active(self) -> None:
        torch.manual_seed(33)
        wan_cfg, vae_cfg, scfg = self._configs()
        adapter = ActionConditionAdapter(model_dim=wan_cfg.dim, action_dim=6, camera_dim=12)
        dit_base = CausalWanDiT(wan_cfg).eval()
        dit_adapt = CausalWanDiT(wan_cfg, condition_adapter=adapter).eval()
        dit_adapt.load_state_dict(dit_base.state_dict(), strict=False)

        x = torch.randn(1, wan_cfg.in_dim, 2, 4, 4)
        t = torch.tensor([500.0])
        ctx = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)
        meta = StepMeta.allocate(1, active_frames=2, grid_hw=(2, 2), device="cpu")
        meta.update_(write_offset=0, attn_seqlens=8, start_frame=0, valid_hist_tokens=0, is_commit=False)

        # Test both 2D [B, dim] and 3D per-frame [B, F, dim] controls (guards P0-2!).
        act_3d = torch.randn(1, 2, 6)
        cam_3d = torch.randn(1, 2, 12)
        with torch.inference_mode():
            y_base = dit_base(x, t, ctx, meta)
            y_none = dit_adapt(x, t, ctx, meta, camera_pose=None, action=None)
            y_step0 = dit_adapt(x, t, ctx, meta, camera_pose=cam_3d, action=act_3d)

        assert y_base is not None and y_none is not None and y_step0 is not None
        self.assertTrue(torch.equal(y_base, y_none))
        self.assertLess((y_base - y_step0).abs().max().item(), 1e-6)

        # E2E: active 3D controls keep CUDAGraphRunner replaying + reuse action_history in-place.
        with StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, use_cuda_graph=True), dit=dit_adapt) as eng:
            sess = eng.create_session(scfg, context_embeds=ctx, seed=2)
            sess.push_control(ControlEvent(action=act_3d, camera_pose=None))
            _ = eng.step_session(sess)
            ptr1 = sess.state_pool.extra_banks[ActionConditionAdapter.BANK_KEY].data_ptr()
            _ = eng.step_session(sess)
            ptr2 = sess.state_pool.extra_banks[ActionConditionAdapter.BANK_KEY].data_ptr()
            self.assertEqual(ptr1, ptr2)  # Zero per-step reallocation!
            self.assertIsNone(sess.active_camera_pose)
            runner = eng._get_runner(scfg.latent_spatial_hw(vae_cfg))
            self.assertIsInstance(runner, CUDAGraphRunner)
            self.assertGreater(runner.replay_count, 0)


if __name__ == "__main__":
    unittest.main()
