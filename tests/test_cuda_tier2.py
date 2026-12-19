"""Tier-2 CUDA verification suite (auto-skipped on CPU nodes; runs on GPU pods)."""

from __future__ import annotations

from pathlib import Path
import unittest

import torch

from nanolive import (
    CausalWanDiT,
    ControlEvent,
    EngineConfig,
    RoPEPolicy,
    StreamConfig,
    StreamEngine,
    StreamingCausalVAEDecoder,
    VAEConfig,
    WanConfig,
)
from nanolive.context import StepMeta
from nanolive.engine import (
    CUDAGraphRunner,
    DisaggregatedVAEPipeline,
    DualStreamVAEPipeline,
    SyncVAEPipeline,
)
from nanolive.layers.attention import _sdpa_static_attention
from nanolive.layers.kernels import quantize_fp8_dynamic, scatter_kv_chunk
from nanolive.layers.linear import FP8Linear
from nanolive.models.stream_vae import VAEStreamState


@unittest.skipUnless(torch.cuda.is_available(), "Tier-2 CUDA tests require a CUDA GPU")
class TestCUDATier2(unittest.TestCase):
    def _tiny_configs(self) -> tuple[WanConfig, VAEConfig, StreamConfig]:
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wb = WanConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=128, ffn_dim=256, num_heads=4, num_layers=2,
            in_dim=vae_cfg.z_dim, out_dim=vae_cfg.z_dim, freq_dim=32,
            text_dim=64, text_len=8, rope_max_seq_len=64,
        )
        scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4,
            denoising_steps=(1000.0, 500.0), rope_policy=RoPEPolicy.POST_ROPE_REWIND,
            rope_refresh_frame=24,
        )
        return wan_cfg, vae_cfg, scfg

    def test_triton_scatter_kv_chunk_matches_pytorch_cuda(self) -> None:
        torch.manual_seed(0)
        b, total_slots, l_chunk, h, d = 2, 32, 8, 4, 32
        kv_triton = torch.zeros((2, b, total_slots, h, d), dtype=torch.bfloat16, device="cuda:0")
        kv_ref = kv_triton.clone()
        k_new = torch.randn((b, l_chunk, h, d), dtype=torch.bfloat16, device="cuda:0")
        v_new = torch.randn((b, l_chunk, h, d), dtype=torch.bfloat16, device="cuda:0")
        offsets = torch.tensor([4, 16], dtype=torch.int32, device="cuda:0")

        scatter_kv_chunk(kv_triton, k_new, v_new, offsets)
        for bi in range(b):
            off = int(offsets[bi].item())
            kv_ref[0, bi, off : off + l_chunk] = k_new[bi]
            kv_ref[1, bi, off : off + l_chunk] = v_new[bi]
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(kv_triton, kv_ref))

    def test_fp8_scaled_mm_cuda_bf16_and_fp32(self) -> None:
        torch.manual_seed(1)
        x_q = torch.randn(64, 256, device="cuda:0", dtype=torch.bfloat16) * 3.5
        q_tri, s_tri = quantize_fp8_dynamic(x_q)
        s_ref = (x_q.abs().amax().float() / 448.0).clamp(min=1e-12).reshape(1)
        q_ref = (x_q.float() / s_ref).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        self.assertLess((s_tri - s_ref).abs().max().item(), 1e-5)
        self.assertLess((q_tri.float() - q_ref.float()).abs().max().item(), 1e-3)
        q_zero, s_zero = quantize_fp8_dynamic(torch.zeros(16, 32, device="cuda:0", dtype=torch.bfloat16))
        self.assertAlmostEqual(s_zero.item(), 1e-12, places=15)
        self.assertEqual(q_zero.float().abs().max().item(), 0.0)

        lin = torch.nn.Linear(128, 256, bias=True, device="cuda:0", dtype=torch.bfloat16)
        fp8 = FP8Linear.from_linear(lin).to("cuda:0")
        cap = torch.cuda.get_device_capability("cuda:0")
        if cap >= (8, 9):
            self.assertTrue(fp8._use_scaled_mm)

        x_bf16 = torch.randn(2, 16, 128, device="cuda:0", dtype=torch.bfloat16)
        y_ref = lin(x_bf16)
        y_fp8 = fp8(x_bf16)
        rel_err = (y_ref.float() - y_fp8.float()).norm() / y_ref.float().norm().clamp(min=1e-6)
        self.assertLess(rel_err.item(), 0.08)

        # Verify FP32 input + bias does not crash cuBLASLt _scaled_mm.
        x_fp32 = x_bf16.float()
        y_fp32 = fp8(x_fp32)
        self.assertEqual(y_fp32.dtype, torch.float32)
        self.assertTrue(torch.isfinite(y_fp32).all())

    def test_cuda_graph_runner_strict_sync_and_100_chunk_vram_drift(self) -> None:
        torch.manual_seed(2)
        wan_cfg, vae_cfg, scfg = self._tiny_configs()
        dit_a = CausalWanDiT(wan_cfg).eval()
        dit_b = CausalWanDiT(wan_cfg).eval()
        dit_b.load_state_dict(dit_a.state_dict())
        vae_a = StreamingCausalVAEDecoder(vae_cfg).eval()
        vae_b = StreamingCausalVAEDecoder(vae_cfg).eval()
        vae_b.load_state_dict(vae_a.state_dict())

        ctx = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim, device="cuda:0", dtype=torch.bfloat16)
        with (
            StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, device="cuda:0", dtype="bf16", use_cuda_graph=False), dit=dit_a, vae=vae_a) as e_eager,
            StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, device="cuda:0", dtype="bf16", use_cuda_graph=True), dit=dit_b, vae=vae_b) as e_graph,
        ):
            s_e = e_eager.create_session(scfg, context_embeds=ctx, seed=9)
            s_g = e_graph.create_session(scfg, context_embeds=ctx, seed=9)
            for _ in range(10):  # crosses ring wrap + RoPE rewind!
                out_e = e_eager.step_session(s_e)
                out_g = e_graph.step_session(s_g)
                max_diff = (out_e.frames.float() - out_g.frames.float()).abs().max().item()
                self.assertLess(max_diff, 2e-2)

            runner = e_graph._get_runner(scfg.latent_spatial_hw(vae_cfg))
            self.assertIsInstance(runner, CUDAGraphRunner)
            self.assertGreater(runner.replay_count, 20)

            # 100-chunk continuous VRAM drift gate (< 1 MiB).
            torch.cuda.synchronize("cuda:0")
            vram_start = torch.cuda.memory_allocated("cuda:0") / (1024**2)
            for _ in e_graph.stream(s_g, num_chunks=100):
                pass
            torch.cuda.synchronize("cuda:0")
            vram_end = torch.cuda.memory_allocated("cuda:0") / (1024**2)
            self.assertLess(abs(vram_end - vram_start), 1.0, f"VRAM drift={vram_end - vram_start:.2f} MiB")

    def test_dual_stream_pin_d2h_and_2gpu_disaggregated_cuda_parity(self) -> None:
        torch.manual_seed(3)
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        vae_0 = StreamingCausalVAEDecoder(vae_cfg).to(device="cuda:0", dtype=torch.bfloat16).eval()
        chunks = [torch.randn(1, vae_cfg.z_dim, 2, 4, 4, device="cuda:0", dtype=torch.bfloat16) for _ in range(6)]

        sync_p = SyncVAEPipeline(vae_0, "cuda:0")
        dual_p = DualStreamVAEPipeline(vae_0, "cuda:0", pin_d2h=True)
        st_sync = VAEStreamState.create(vae_0.num_cache_slots)
        st_dual = VAEStreamState.create(vae_0.num_cache_slots)

        outs_sync = [sync_p.collect(sync_p.submit(z, st_sync)).cpu() for z in chunks]
        outs_dual = [dual_p.collect(dual_p.submit(z, st_dual)) for z in chunks]
        # Verify zero ping-pong host aliasing across all 6 retained chunks.
        for a, b in zip(outs_sync, outs_dual):
            self.assertLess((a.float() - b.float()).abs().max().item(), 1e-2)

        if torch.cuda.device_count() >= 2:
            vae_1 = StreamingCausalVAEDecoder(vae_cfg).to(device="cuda:1", dtype=torch.bfloat16).eval()
            vae_1.load_state_dict(vae_0.state_dict())
            for use_shm in (False, True):
                before_shm = set(Path("/dev/shm").glob("nanolive_*")) if Path("/dev/shm").exists() else set()
                disagg_p = DisaggregatedVAEPipeline(vae_1, "cuda:1", use_shm=use_shm)
                st_dis = VAEStreamState.create(vae_1.num_cache_slots)
                try:
                    outs_dis = [disagg_p.collect(disagg_p.submit(z, st_dis)).cpu() for z in chunks]
                finally:
                    disagg_p.close()
                for a, b in zip(outs_sync, outs_dis):
                    self.assertLess((a.float() - b.float()).abs().max().item(), 1e-2)
                if Path("/dev/shm").exists():
                    after_shm = set(Path("/dev/shm").glob("nanolive_*"))
                    self.assertEqual(after_shm - before_shm, set(), f"Leaked SHM segments (use_shm={use_shm})")

    def test_fp8_cuda_graph_and_mid_stream_kv_recache_cuda(self) -> None:
        torch.manual_seed(4)
        wan_cfg, vae_cfg, scfg = self._tiny_configs()
        ctx_a = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim, device="cuda:0", dtype=torch.bfloat16)
        ctx_b = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim, device="cuda:0", dtype=torch.bfloat16)
        ecfg = EngineConfig(
            wan=wan_cfg, vae=vae_cfg, device="cuda:0", dtype="bf16",
            quant="fp8", use_cuda_graph=True,
        )
        with StreamEngine(ecfg) as engine:
            session = engine.create_session(scfg, context_embeds=ctx_a, seed=11)
            out0 = engine.step_session(session)
            self.assertTrue(torch.isfinite(out0.frames).all())
            sink_before = session.state_pool.self_attn.layers[0].kv_buf[:, :, : scfg.sink_frames * scfg.tokens_per_latent_frame(wan_cfg, vae_cfg)].clone()

            evt = session.push_control(ControlEvent(context_embeds=ctx_b))
            out1 = engine.step_session(session)
            self.assertEqual(out1.control_event_id, evt.event_id)
            self.assertTrue(torch.isfinite(out1.frames).all())
            # Sink tokens stay immutable across live kv_recache under FP8 + CUDA Graphs.
            sink_after = session.state_pool.self_attn.layers[0].kv_buf[:, :, : scfg.sink_frames * scfg.tokens_per_latent_frame(wan_cfg, vae_cfg)]
            self.assertTrue(torch.equal(sink_before, sink_after))
            runner = engine._get_runner(scfg.latent_spatial_hw(vae_cfg))
            self.assertIsInstance(runner, CUDAGraphRunner)
            self.assertGreater(runner.replay_count, 0)


if __name__ == "__main__":
    unittest.main()
