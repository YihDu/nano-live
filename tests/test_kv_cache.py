"""Tier-1 CPU invariant tests for StaticRollingKVCache, RoPE rewind, and StreamStatePool."""

from __future__ import annotations

import unittest

import torch

from nanolive.config import RoPEPolicy
from nanolive.context import StepMeta
from nanolive.engine.kv_cache import CrossAttnCache, StaticRollingKVCache, StreamStatePool
from nanolive.layers.attention import apply_wan_rope_3d, precompute_wan_rope_freqs
from nanolive.layers.kernels import rope_rewind_temporal_, scatter_kv_chunk


class TestStaticRollingKVCache(unittest.TestCase):
    def test_ring_wrap_60_chunks_zero_realloc_and_sink_immutable(self) -> None:
        torch.manual_seed(0)
        tok_per_frame = 4
        chunk_frames = 2
        chunk_tokens = chunk_frames * tok_per_frame
        kv = StaticRollingKVCache(
            num_layers=2,
            batch_size=1,
            sink_frames=2,
            window_frames=6,
            max_active_frames=chunk_frames,
            tokens_per_frame=tok_per_frame,
            num_heads=2,
            head_dim=12,
            dtype=torch.float32,
            device="cpu",
            rope_policy=RoPEPolicy.MONOTONIC_ABSOLUTE,
        )
        slab_ptr = kv.slab.data_ptr()
        meta = StepMeta.allocate(batch_size=1, active_frames=chunk_frames, grid_hw=(2, 2), device="cpu")
        sink_snapshot: torch.Tensor | None = None

        for step in range(65):
            # Phase A: multiple read-only denoise writes must NOT move cursors or corrupt history.
            prev_valid = kv.valid_hist_tokens
            prev_head = kv.ring_head
            prev_hist = kv.slab[:, :, :, :prev_valid].clone()
            for _ in range(3):
                kv.prepare_denoise_meta(meta, chunk_frames)
                noise_k = torch.randn(1, chunk_tokens, 2, 12)
                noise_v = torch.randn(1, chunk_tokens, 2, 12)
                for l in range(2):
                    scatter_kv_chunk(kv.layers[l].kv_buf, noise_k, noise_v, meta.write_offset)
            self.assertEqual(kv.valid_hist_tokens, prev_valid)
            self.assertEqual(kv.ring_head, prev_head)
            if prev_valid > 0:
                self.assertTrue(torch.equal(kv.slab[:, :, :, :prev_valid], prev_hist))

            # Phase B: clean commit writes into ring and advances cursors.
            kv.prepare_commit_meta(meta, chunk_frames, skip_head=True)
            clean_k = torch.full((1, chunk_tokens, 2, 12), float(step + 1))
            clean_v = torch.full((1, chunk_tokens, 2, 12), float(-(step + 1)))
            for l in range(2):
                scatter_kv_chunk(kv.layers[l].kv_buf, clean_k, clean_v, meta.write_offset)
            kv.advance_after_commit(chunk_frames)

            if step == 0:
                sink_snapshot = kv.slab[:, :, :, : kv.sink_tokens].clone()
            else:
                assert sink_snapshot is not None
                self.assertTrue(
                    torch.equal(kv.slab[:, :, :, : kv.sink_tokens], sink_snapshot),
                    f"Sink mutated at chunk {step}",
                )

        # Memory slab never reallocated across 65 chunks.
        self.assertEqual(kv.slab.data_ptr(), slab_ptr)
        self.assertTrue(kv.is_full)
        self.assertEqual(kv.logical_frame, 65 * chunk_frames)

    def test_rope_rewind_exact_equivalence_and_infinite_horizon(self) -> None:
        torch.manual_seed(7)
        head_dim = 24
        freqs_thw = precompute_wan_rope_freqs(max_seq_len=128, head_dim=head_dim)
        freqs_t = freqs_thw[0]
        b, f, h_p, w_p, n_heads = 1, 3, 2, 2, 2
        seq_len = f * h_p * w_p
        k_raw = torch.randn(b, seq_len, n_heads, head_dim, dtype=torch.float32)

        t_orig = torch.tensor([[50, 51, 52]], dtype=torch.long)
        delta = 40
        t_rewound = t_orig - delta

        k_at_orig = apply_wan_rope_3d(k_raw, (f, h_p, w_p), freqs_thw, t_orig)
        k_expected = apply_wan_rope_3d(k_raw, (f, h_p, w_p), freqs_thw, t_rewound)

        # Put k_at_orig into a buffer behind 4 protected sink tokens and rewind only ring slots.
        buf = torch.zeros(b, 4 + seq_len, n_heads, head_dim, dtype=torch.float32)
        sink_ref = torch.randn(b, 4, n_heads, head_dim, dtype=torch.float32)
        buf[:, :4] = sink_ref
        buf[:, 4:] = k_at_orig

        rope_rewind_temporal_(buf, start_slot=4, num_slots=seq_len, delta_frames=delta, freqs_t=freqs_t)

        # Sink slots bit-exact untouched; ring slots match direct rotation at t - delta.
        self.assertTrue(torch.equal(buf[:, :4], sink_ref))
        max_diff = (buf[:, 4:] - k_expected).abs().max().item()
        self.assertLess(max_diff, 1e-5)

        # Verify StaticRollingKVCache triggers periodic rewinds and never exceeds refresh bound.
        kv = StaticRollingKVCache(
            num_layers=1,
            batch_size=1,
            sink_frames=2,
            window_frames=4,
            max_active_frames=2,
            tokens_per_frame=4,
            num_heads=2,
            head_dim=head_dim,
            dtype=torch.float32,
            device="cpu",
            rope_policy=RoPEPolicy.POST_ROPE_REWIND,
            rope_refresh_frame=20,
        )
        for _ in range(50):
            kv.advance_after_commit(chunk_frames=2, freqs_t=freqs_t)
            self.assertLess(kv.logical_frame, 20)
        self.assertGreaterEqual(kv.rewind_count, 5)

    def test_pre_rope_relativistic_slot_map_and_pool_fork(self) -> None:
        kv = StaticRollingKVCache(
            num_layers=1,
            batch_size=1,
            sink_frames=2,
            window_frames=4,
            max_active_frames=2,
            tokens_per_frame=4,
            num_heads=2,
            head_dim=12,
            dtype=torch.float32,
            device="cpu",
            rope_policy=RoPEPolicy.PRE_ROPE_RELATIVISTIC,
        )
        meta = StepMeta.allocate(batch_size=1, active_frames=2, grid_hw=(2, 2), device="cpu")

        # Fill sink (2) + ring (4) + 2 wrap commits.
        for _ in range(5):
            kv.prepare_commit_meta(meta, chunk_frames=2)
            kv.advance_after_commit(chunk_frames=2)

        # On next denoise, sink stays [0, 1], ring holds permutation of [2, 3, 4, 5], tail is [6, 7].
        kv.prepare_denoise_meta(meta, chunk_frames=2)
        rel = kv.slot_rel_frames[0].tolist()
        self.assertEqual(rel[:2], [0, 1])
        self.assertEqual(sorted(rel[2:6]), [2, 3, 4, 5])
        self.assertEqual(rel[6:8], [6, 7])

        # StreamStatePool fork isolation.
        cross = CrossAttnCache(1, 1, 4, 2, 12, torch.float32, "cpu")
        pool = StreamStatePool(self_attn=kv, cross_attn=cross, extra_banks={"action": torch.ones(2)})
        forked = pool.clone()
        forked.self_attn.slab.fill_(99.0)
        forked.extra_banks["action"].fill_(5.0)
        self.assertFalse(torch.equal(pool.self_attn.slab, forked.self_attn.slab))
        self.assertTrue(torch.equal(pool.extra_banks["action"], torch.ones(2)))


if __name__ == "__main__":
    unittest.main()
