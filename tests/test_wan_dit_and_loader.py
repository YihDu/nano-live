"""Tier-1 CPU parity tests for CausalWanDiT, per-frame AdaLN, KV attention, and weight loader."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file as save_safetensors
import torch

from nanolive.config import RoPEPolicy, WanConfig
from nanolive.context import StepMeta
from nanolive.engine.kv_cache import CrossAttnCache, StaticRollingKVCache, StreamStatePool
from nanolive.layers.linear import FP8Linear
from nanolive.models.loader import load_causal_wan_dit
from nanolive.models.wan_dit import CausalWanDiT


def _unpacked_wan_state_dict(model: CausalWanDiT, prefix: str = "") -> dict[str, torch.Tensor]:
    """Convert a packed CausalWanDiT state_dict back into standard unpacked Wan q/k/v keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if ".self_attn.qkv.qkv." in k:
            head, suffix = k.split(".self_attn.qkv.qkv.")
            q, k_t, v_t = v.chunk(3, dim=0)
            out[f"{prefix}{head}.self_attn.q.{suffix}"] = q.clone()
            out[f"{prefix}{head}.self_attn.k.{suffix}"] = k_t.clone()
            out[f"{prefix}{head}.self_attn.v.{suffix}"] = v_t.clone()
        else:
            out[f"{prefix}{k}"] = v.clone()
    return out


class TestCausalWanDiTAndLoader(unittest.TestCase):
    def test_loader_packed_qkv_parity_pt_and_safetensors(self) -> None:
        torch.manual_seed(123)
        cfg = WanConfig.tiny_for_test("wan21")
        ref = CausalWanDiT(cfg).eval()

        x = torch.randn(1, cfg.in_dim, 2, 4, 4)
        t = torch.tensor([500.0])
        ctx = torch.randn(1, cfg.text_len, cfg.text_dim)
        meta = StepMeta.allocate(1, active_frames=2, grid_hw=(2, 2), device="cpu")
        meta.update_(write_offset=0, attn_seqlens=8, start_frame=0, valid_hist_tokens=0, is_commit=False)

        with torch.inference_mode():
            y_ref = ref(x, t, ctx, meta)

        with tempfile.TemporaryDirectory() as tmp:
            # Test .pt with wrapper key + prefix stripping
            pt_path = Path(tmp) / "ckpt.pt"
            torch.save({"generator_ema": _unpacked_wan_state_dict(ref, prefix="model.")}, pt_path)
            loaded_pt = load_causal_wan_dit(cfg, pt_path, device="cpu", dtype=torch.float32, strict=True)

            # Test .safetensors
            st_path = Path(tmp) / "model.safetensors"
            save_safetensors(_unpacked_wan_state_dict(ref, prefix="diffusion_model."), str(st_path))
            loaded_st = load_causal_wan_dit(cfg, st_path, device="cpu", dtype=torch.float32, strict=True)

        with torch.inference_mode():
            y_pt = loaded_pt(x, t, ctx, meta)
            y_st = loaded_st(x, t, ctx, meta)

        assert y_ref is not None and y_pt is not None and y_st is not None
        self.assertLess((y_ref - y_pt).abs().max().item(), 1e-5)
        self.assertLess((y_ref - y_st).abs().max().item(), 1e-5)

    def test_per_frame_timestep_and_skip_head(self) -> None:
        torch.manual_seed(7)
        cfg = WanConfig.tiny_for_test("wan21")
        model = CausalWanDiT(cfg).eval()
        x = torch.randn(1, cfg.in_dim, 3, 4, 4)
        ctx = torch.randn(1, cfg.text_len, cfg.text_dim)
        meta = StepMeta.allocate(1, active_frames=3, grid_hw=(2, 2), device="cpu")
        meta.update_(write_offset=0, attn_seqlens=12, start_frame=0, valid_hist_tokens=0, is_commit=False)

        with torch.inference_mode():
            y_scalar = model(x, torch.tensor([750.0]), ctx, meta)
            y_vec = model(x, torch.tensor([[750.0, 750.0, 750.0]]), ctx, meta)
            y_fifo = model(x, torch.tensor([[250.0, 500.0, 750.0]]), ctx, meta)

        assert y_scalar is not None and y_vec is not None and y_fifo is not None
        self.assertLess((y_scalar - y_vec).abs().max().item(), 1e-6)
        self.assertGreater((y_scalar - y_fifo).abs().max().item(), 1e-3)

        # skip_head=True returns None and populates identical KV cache.
        kv_a = StaticRollingKVCache(cfg.num_layers, 1, 2, 4, 3, 4, cfg.num_heads, cfg.head_dim, torch.float32, "cpu")
        kv_b = StaticRollingKVCache(cfg.num_layers, 1, 2, 4, 3, 4, cfg.num_heads, cfg.head_dim, torch.float32, "cpu")
        pool_a = StreamStatePool(kv_a, CrossAttnCache(cfg.num_layers, 1, cfg.text_len, cfg.num_heads, cfg.head_dim, torch.float32, "cpu"))
        pool_b = StreamStatePool(kv_b, CrossAttnCache(cfg.num_layers, 1, cfg.text_len, cfg.num_heads, cfg.head_dim, torch.float32, "cpu"))

        with torch.inference_mode():
            meta.update_(write_offset=0, attn_seqlens=12, start_frame=0, valid_hist_tokens=0, is_commit=True, skip_head=False)
            out_a = model(x, torch.tensor([0.0]), ctx, meta, state_pool=pool_a)
            meta.update_(write_offset=0, attn_seqlens=12, start_frame=0, valid_hist_tokens=0, is_commit=True, skip_head=True)
            out_b = model(x, torch.tensor([0.0]), ctx, meta, state_pool=pool_b)

        self.assertIsNotNone(out_a)
        self.assertIsNone(out_b)
        self.assertTrue(torch.allclose(kv_a.slab, kv_b.slab, atol=1e-6))

    def test_block_causal_kv_parity_vs_monolithic_masked(self) -> None:
        torch.manual_seed(99)
        cfg = WanConfig.tiny_for_test("wan21")
        model = CausalWanDiT(cfg).eval()
        x_full = torch.randn(1, cfg.in_dim, 4, 4, 4)
        ctx = torch.randn(1, cfg.text_len, cfg.text_dim)
        t_zero = torch.tensor([0.0])

        # Reference: monolithic 2-chunk block-causal forward (M=2, chunk_frames=2).
        meta_full = StepMeta.allocate(1, active_frames=4, grid_hw=(2, 2), device="cpu", num_active_chunks=2)
        meta_full.update_(write_offset=0, attn_seqlens=16, start_frame=0, valid_hist_tokens=0, is_commit=False)
        with torch.inference_mode():
            y_full = model(x_full, t_zero, ctx, meta_full, state_pool=None)

        # Streaming: Chunk 0 (frames 0..1) committed to KV -> Chunk 1 (frames 2..3) attending to KV.
        kv = StaticRollingKVCache(
            cfg.num_layers, 1, sink_frames=2, window_frames=4, max_active_frames=2,
            tokens_per_frame=4, num_heads=cfg.num_heads, head_dim=cfg.head_dim,
            dtype=torch.float32, device="cpu", rope_policy=RoPEPolicy.POST_ROPE_REWIND,
        )
        cross = CrossAttnCache(cfg.num_layers, 1, cfg.text_len, cfg.num_heads, cfg.head_dim, torch.float32, "cpu")
        pool = StreamStatePool(kv, cross)
        meta_c = StepMeta.allocate(1, active_frames=2, grid_hw=(2, 2), device="cpu")

        with torch.inference_mode():
            kv.prepare_commit_meta(meta_c, chunk_frames=2, skip_head=False)
            y_c0 = model(x_full[:, :, 0:2], t_zero, ctx, meta_c, state_pool=pool)
            kv.advance_after_commit(chunk_frames=2, freqs_t=model.freqs_t)

            kv.prepare_denoise_meta(meta_c, chunk_frames=2)
            y_c1 = model(x_full[:, :, 2:4], t_zero, ctx, meta_c, state_pool=pool)

        assert y_full is not None and y_c0 is not None and y_c1 is not None
        self.assertLess((y_full[:, :, 0:2] - y_c0).abs().max().item(), 1e-5)
        self.assertLess((y_full[:, :, 2:4] - y_c1).abs().max().item(), 1e-5)

    def test_fp32_sensitive_params_and_fp8_fallback(self) -> None:
        cfg = WanConfig.tiny_for_test("wan22")
        model = CausalWanDiT(cfg).to(dtype=torch.bfloat16)
        model.ensure_fp32_sensitive_params()
        self.assertEqual(model.time_embedding[0].weight.dtype, torch.float32)
        self.assertEqual(model.time_projection[1].weight.dtype, torch.float32)
        self.assertEqual(model.blocks[0].modulation.dtype, torch.float32)
        self.assertEqual(model.head.modulation.dtype, torch.float32)

        lin = torch.nn.Linear(32, 16)
        fp8 = FP8Linear.from_linear(lin)
        x = torch.randn(2, 5, 32)
        rel_err = (lin(x) - fp8(x)).norm() / lin(x).norm().clamp(min=1e-6)
        self.assertLess(rel_err.item(), 0.1)

    def test_pre_rope_relativistic_dit_rollout_past_wrap(self) -> None:
        torch.manual_seed(5)
        cfg = WanConfig.tiny_for_test("wan21")
        model = CausalWanDiT(cfg).eval()
        kv = StaticRollingKVCache(
            cfg.num_layers, 1, sink_frames=2, window_frames=4, max_active_frames=2,
            tokens_per_frame=4, num_heads=cfg.num_heads, head_dim=cfg.head_dim,
            dtype=torch.float32, device="cpu", rope_policy=RoPEPolicy.PRE_ROPE_RELATIVISTIC,
        )
        cross = CrossAttnCache(cfg.num_layers, 1, cfg.text_len, cfg.num_heads, cfg.head_dim, torch.float32, "cpu")
        pool = StreamStatePool(kv, cross)
        ctx = torch.randn(1, cfg.text_len, cfg.text_dim)
        meta = StepMeta.allocate(1, active_frames=2, grid_hw=(2, 2), device="cpu")

        with torch.inference_mode():
            for _ in range(6):  # wraps ring multiple times
                x = torch.randn(1, cfg.in_dim, 2, 4, 4)
                kv.prepare_denoise_meta(meta, chunk_frames=2)
                y = model(x, torch.tensor([500.0]), ctx, meta, state_pool=pool, rope_policy=RoPEPolicy.PRE_ROPE_RELATIVISTIC)
                assert y is not None
                self.assertTrue(torch.isfinite(y).all())
                kv.prepare_commit_meta(meta, chunk_frames=2, skip_head=True)
                _ = model(x, torch.tensor([0.0]), ctx, meta, state_pool=pool, rope_policy=RoPEPolicy.PRE_ROPE_RELATIVISTIC)
                kv.advance_after_commit(chunk_frames=2)
        self.assertTrue(kv.is_full)


if __name__ == "__main__":
    unittest.main()
