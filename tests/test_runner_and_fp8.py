"""Tier-1 CPU tests for CUDAGraphRunner, selective FP8 quantization, and VAE checkpoint loading."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn

from nanolive.config import EngineConfig, StreamConfig, VAEConfig, WanConfig
from nanolive.engine import CUDAGraphRunner, StreamEngine, resolve_denoising_steps
from nanolive.layers.linear import FP8Linear, apply_fp8_quantization
from nanolive.models.loader import load_streaming_vae, pack_wan_state_dict
from nanolive.models.stream_vae import StreamingCausalVAEDecoder
from nanolive.models.wan_dit import CausalWanDiT


def _official_wan_vae_state(vae: StreamingCausalVAEDecoder, flat_wan21: bool) -> dict[str, torch.Tensor]:
    """Convert StreamingCausalVAEDecoder state_dict into official Wan2.1/Wan2.2 VAE checkpoint format."""
    out: dict[str, torch.Tensor] = {}
    blocks_per_stage = vae.config.num_res_blocks + 1
    stage_stride = blocks_per_stage + 1
    for k, v in vae.state_dict().items():
        nk = k.replace(".residual.5.", ".residual.6.")
        if nk.startswith("post_quant_conv."):
            out["conv2." + nk[len("post_quant_conv.") :]] = v.clone()
        elif nk.startswith("head_norm."):
            out["decoder.head.0." + nk[len("head_norm.") :]] = v.clone()
        elif nk.startswith("head_conv."):
            out["decoder.head.2." + nk[len("head_conv.") :]] = v.clone()
        elif flat_wan21 and nk.startswith("upsamples."):
            parts = nk.split(".")
            stage, local = int(parts[1]), int(parts[3])
            flat_idx = stage * stage_stride + local
            out[f"decoder.upsamples.{flat_idx}." + ".".join(parts[4:])] = v.clone()
        else:
            out["decoder." + nk] = v.clone()
    # Include dummy encoder weights to verify loader skips encoder cleanly.
    out["encoder.conv1.weight"] = torch.zeros(1)
    return out


class TestRunnerFP8AndVAELoader(unittest.TestCase):
    def test_apply_fp8_quantization_preserves_sensitive_layers(self) -> None:
        torch.manual_seed(0)
        cfg = WanConfig.tiny_for_test("wan21")
        dit = CausalWanDiT(cfg).eval()
        dit.ensure_fp32_sensitive_params()

        replaced = apply_fp8_quantization(dit)
        # Per block: qkv + o + cross(q,k,v,o) + ffn(0,2) = 8 linears * num_layers
        self.assertEqual(replaced, 8 * cfg.num_layers)
        self.assertIsInstance(dit.blocks[0].self_attn.qkv.qkv, FP8Linear)
        self.assertIsInstance(dit.blocks[0].ffn[0], FP8Linear)

        # Sensitive layers MUST stay standard nn.Linear / nn.Conv3d in FP32/BF16.
        self.assertIsInstance(dit.patch_embedding, nn.Conv3d)
        self.assertIsInstance(dit.time_embedding[0], nn.Linear)
        self.assertIsInstance(dit.time_projection[1], nn.Linear)
        self.assertIsInstance(dit.text_embedding[0], nn.Linear)
        self.assertIsInstance(dit.head.head, nn.Linear)
        self.assertEqual(dit.time_embedding[0].weight.dtype, torch.float32)
        self.assertEqual(dit.blocks[0].modulation.dtype, torch.float32)
        self.assertEqual(dit.head.modulation.dtype, torch.float32)

    def test_cuda_graph_runner_parity_and_fp8_engine_e2e(self) -> None:
        torch.manual_seed(3)
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wan_base = WanConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=wan_base.dim,
            ffn_dim=wan_base.ffn_dim,
            num_heads=wan_base.num_heads,
            num_layers=wan_base.num_layers,
            in_dim=vae_cfg.z_dim,
            out_dim=vae_cfg.z_dim,
            freq_dim=wan_base.freq_dim,
            text_dim=wan_base.text_dim,
            text_len=wan_base.text_len,
            rope_max_seq_len=64,
        )
        dit_eager = CausalWanDiT(wan_cfg).eval()
        dit_graph = CausalWanDiT(wan_cfg).eval()
        dit_graph.load_state_dict(dit_eager.state_dict())
        vae_a = StreamingCausalVAEDecoder(vae_cfg).eval()
        vae_b = StreamingCausalVAEDecoder(vae_cfg).eval()
        vae_b.load_state_dict(vae_a.state_dict())

        eng_eager = StreamEngine(
            EngineConfig(wan=wan_cfg, vae=vae_cfg, use_cuda_graph=False), dit=dit_eager, vae=vae_a
        )
        eng_graph = StreamEngine(
            EngineConfig(wan=wan_cfg, vae=vae_cfg, use_cuda_graph=True), dit=dit_graph, vae=vae_b
        )
        scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4, denoising_steps=(1000.0, 500.0)
        )
        ctx = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)
        s_eager = eng_eager.create_session(scfg, context_embeds=ctx, seed=9)
        s_graph = eng_graph.create_session(scfg, context_embeds=ctx, seed=9)

        for _ in range(3):
            out_e = eng_eager.step_session(s_eager)
            out_g = eng_graph.step_session(s_graph)
            self.assertLess((out_e.frames - out_g.frames).abs().max().item(), 1e-5)

        runner = eng_graph._get_runner(scfg.latent_spatial_hw(vae_cfg))
        self.assertIsInstance(runner, CUDAGraphRunner)
        # First step initializes CrossAttn eagerly, subsequent denoise/commit steps replay static buffers.
        self.assertGreaterEqual(runner.replay_count, 6)

        # Also verify FP8 engine mode end-to-end and batch_size=2 prompt broadcasting.
        eng_fp8 = StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, quant="fp8"))
        s_fp8 = eng_fp8.create_session(scfg, context_embeds=ctx, batch_size=2, seed=9)
        out_fp8 = eng_fp8.step_session(s_fp8)
        self.assertEqual(out_fp8.frames.shape[0], 2)
        self.assertTrue(torch.isfinite(out_fp8.frames).all())

        # Verify weakref eviction of dead sessions in CUDAGraphRunner.
        import gc
        sid = s_graph.session_id
        self.assertTrue(any(k[1] == sid for k in runner._variants))
        del s_graph
        gc.collect()
        self.assertFalse(any(k[1] == sid for k in runner._variants))

    def test_flow_shift_warping_and_nested_fsdp_loader(self) -> None:
        scfg = StreamConfig(denoising_steps=(1000.0, 750.0, 500.0, 250.0), flow_shift=5.0)
        warped = resolve_denoising_steps(scfg)
        self.assertAlmostEqual(warped[0], 1000.0, places=4)
        self.assertAlmostEqual(warped[1], 937.5, places=4)
        self.assertAlmostEqual(warped[2], 833.3333, places=3)
        self.assertAlmostEqual(warped[3], 625.0, places=4)

        raw = {
            "generator._fsdp_wrapped_module.model.blocks.0.self_attn.q.weight": torch.ones(4, 4),
            "module.model.blocks.0.self_attn.k.weight": torch.full((4, 4), 2.0),
            "backbone.blocks.0.self_attn.v.weight": torch.full((4, 4), 3.0),
        }
        packed = pack_wan_state_dict(raw)
        self.assertIn("blocks.0.self_attn.qkv.qkv.weight", packed)
        self.assertEqual(tuple(packed["blocks.0.self_attn.qkv.qkv.weight"].shape), (12, 4))

    def test_load_streaming_vae_wan21_and_wan22_and_decoder_only(self) -> None:
        torch.manual_seed(19)
        for variant, flat in (("wan21", True), ("wan22", False)):
            cfg = VAEConfig.tiny_for_test(variant)
            ref = StreamingCausalVAEDecoder(cfg).eval()
            z = torch.randn(1, cfg.z_dim, 3, 4, 4)
            with tempfile.TemporaryDirectory() as tmp:
                ckpt_path = Path(tmp) / f"{variant}_vae.pth"
                torch.save({"state_dict": _official_wan_vae_state(ref, flat_wan21=flat)}, ckpt_path)
                loaded = load_streaming_vae(cfg, ckpt_path, device="cpu", dtype=torch.float32, strict=True)
                # Also verify decoder-only state_dict round-trip (top-level conv1.* preserved).
                dec_path = Path(tmp) / f"{variant}_decoder_only.pth"
                torch.save(ref.state_dict(), dec_path)
                loaded_dec = load_streaming_vae(cfg, dec_path, device="cpu", dtype=torch.float32, strict=True)
            with torch.inference_mode():
                y_ref = ref.decode_full(z)
                y_load = loaded.decode_full(z)
                y_dec = loaded_dec.decode_full(z)
            self.assertLess((y_ref - y_load).abs().max().item(), 1e-5)
            self.assertLess((y_ref - y_dec).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
