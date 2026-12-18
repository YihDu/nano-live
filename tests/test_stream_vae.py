"""Tier-1 CPU parity tests for stateless StreamingCausalVAEDecoder (Wan2.1 & Wan2.2)."""

from __future__ import annotations

import unittest

import torch

from nanolive.config import VAEConfig
from nanolive.models.stream_vae import StreamingCausalVAEDecoder, VAEStreamState


class TestStreamingCausalVAE(unittest.TestCase):
    def _assert_chunk_vs_full_parity(self, variant: str, splits: list[int]) -> None:
        torch.manual_seed(42)
        cfg = VAEConfig.tiny_for_test(variant=variant)
        vae = StreamingCausalVAEDecoder(cfg).eval()

        # Verify stateless module invariant: no hidden _feat_map or mutable cache on self.
        self.assertFalse(hasattr(vae, "_feat_map"))
        self.assertFalse(hasattr(vae, "feat_cache"))

        total_t = sum(splits)
        z = torch.randn(1, cfg.z_dim, total_t, 4, 4, dtype=torch.float32)

        with torch.inference_mode():
            full_rgb = vae.decode_full(z)
            state = VAEStreamState.create(vae.num_cache_slots)
            streamed_chunks = []
            cursor = 0
            for idx, c_len in enumerate(splits):
                out_c = vae.decode_chunk(z[:, :, cursor : cursor + c_len], state)
                expected_pix_t = (1 + 4 * (c_len - 1)) if idx == 0 else (4 * c_len)
                self.assertEqual(out_c.shape[2], expected_pix_t)
                self.assertEqual(out_c.shape[1], 3)
                streamed_chunks.append(out_c)
                cursor += c_len
            streamed_rgb = torch.cat(streamed_chunks, dim=2)

        self.assertEqual(full_rgb.shape, streamed_rgb.shape)
        self.assertEqual(full_rgb.shape[2], 1 + 4 * (total_t - 1))
        max_diff = (full_rgb - streamed_rgb).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"{variant} split {splits} max_abs_diff={max_diff}")

    def test_wan21_chunk_parity(self) -> None:
        self._assert_chunk_vs_full_parity("wan21", [3, 3, 1])
        self._assert_chunk_vs_full_parity("wan21", [1, 2, 2, 2])

    def test_wan22_chunk_parity(self) -> None:
        self._assert_chunk_vs_full_parity("wan22", [3, 3, 1])
        self._assert_chunk_vs_full_parity("wan22", [1, 2, 2, 2])

    def test_vae_state_clone_independence(self) -> None:
        torch.manual_seed(11)
        cfg = VAEConfig.tiny_for_test("wan21")
        vae = StreamingCausalVAEDecoder(cfg).eval()
        z0 = torch.randn(1, cfg.z_dim, 2, 4, 4)
        z1_a = torch.randn(1, cfg.z_dim, 2, 4, 4)
        z1_b = torch.randn(1, cfg.z_dim, 2, 4, 4)

        with torch.inference_mode():
            st_a = VAEStreamState.create(vae.num_cache_slots)
            _ = vae.decode_chunk(z0, st_a)
            st_b = st_a.clone()

            out_a = vae.decode_chunk(z1_a, st_a)
            out_b = vae.decode_chunk(z1_b, st_b)
            # Re-decoding z1_a on another clone from before branch confirms no shared mutation.
            st_c = VAEStreamState.create(vae.num_cache_slots)
            _ = vae.decode_chunk(z0, st_c)
            out_c = vae.decode_chunk(z1_a, st_c)

        self.assertTrue(torch.allclose(out_a, out_c, atol=1e-5))
        self.assertFalse(torch.allclose(out_a, out_b, atol=1e-3))


if __name__ == "__main__":
    unittest.main()
