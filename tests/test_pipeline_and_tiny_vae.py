"""Tier-1 CPU tests for DualStream/Disaggregated SHM VAE pipelines and TinyStreamingVAEDecoder."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import unittest

import torch

from nanolive.config import EngineConfig, StreamConfig, VAEConfig, WanConfig
from nanolive.engine import (
    DisaggregatedVAEPipeline,
    DualStreamVAEPipeline,
    SharedMemoryRelay,
    StreamEngine,
    SyncVAEPipeline,
)
from nanolive.models.loader import load_tiny_vae
from nanolive.models.stream_vae import StreamingCausalVAEDecoder, VAEStreamState
from nanolive.models.tiny_vae import TinyStreamingVAEDecoder


class TestPipelinesAndTinyVAE(unittest.TestCase):
    def test_tiny_vae_chunk_vs_full_parity_and_loader(self) -> None:
        torch.manual_seed(17)
        for variant in ("wan21", "wan22"):
            cfg = VAEConfig.tiny_for_test(variant)
            vae = TinyStreamingVAEDecoder(cfg, decoder_channels=(16, 8, 8)).eval()
            self.assertFalse(hasattr(vae, "_feat_map"))
            self.assertFalse(hasattr(vae, "_mem_state"))
            self.assertEqual(vae.num_cache_slots, 9)
            z = torch.randn(1, cfg.z_dim, 6, 4, 4)

            with torch.inference_mode():
                full = vae.decode_full(z)
                state = VAEStreamState.create(vae.num_cache_slots)
                chunks = [
                    vae.decode_chunk(z[:, :, 0:1], state),
                    vae.decode_chunk(z[:, :, 1:4], state),
                    vae.decode_chunk(z[:, :, 4:6], state),
                ]
                self.assertEqual(chunks[0].shape[2], 1)
                self.assertEqual(chunks[1].shape[2], 12)
                self.assertEqual(chunks[2].shape[2], 8)
                streamed = torch.cat(chunks, dim=2)
                self.assertGreaterEqual(full.min().item(), -1.0)
                self.assertLessEqual(full.max().item(), 1.0)

            self.assertEqual(full.shape, streamed.shape)
            self.assertLess((full - streamed).abs().max().item(), 1e-5)

            # Verify load_tiny_vae strict round-trip.
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / f"tae_{variant}.pth"
                torch.save(vae.state_dict(), p)
                loaded = load_tiny_vae(
                    cfg, p, device="cpu", dtype=torch.float32, strict=True, decoder_channels=(16, 8, 8)
                )
            with torch.inference_mode():
                self.assertLess((full - loaded.decode_full(z)).abs().max().item(), 1e-5)

    def test_shm_relay_unlink_false_and_zero_leak_on_abort(self) -> None:
        relay = SharedMemoryRelay(prefix="testnl")
        try:
            for dtype in (torch.float32, torch.bfloat16, torch.uint8):
                src = (
                    torch.randint(0, 255, (1, 3, 4, 8, 8), dtype=torch.uint8)
                    if dtype == torch.uint8
                    else torch.randn(1, 4, 2, 4, 4, dtype=dtype)
                )
                h = relay.put(src)
                self.assertEqual(relay.live_count, 1)
                # Read without unlinking first, then read + unlink (guards Carbon P0 #1).
                peek = relay.get(h, unlink=False)
                self.assertTrue(torch.equal(src, peek))
                self.assertEqual(relay.live_count, 1)
                dst = relay.get(h, unlink=True)
                self.assertTrue(torch.equal(src, dst))
                self.assertEqual(relay.live_count, 0)

            _ = relay.put(torch.randn(2, 3, 4))
            _ = relay.put(torch.randn(2, 3, 4))
            self.assertEqual(relay.live_count, 2)
        finally:
            relay.cleanup_all()
        self.assertEqual(relay.live_count, 0)

    def test_dual_stream_and_disaggregated_parity_and_close_unblocks_collect(self) -> None:
        torch.manual_seed(55)
        cfg = VAEConfig.tiny_for_test("wan21")
        vae = StreamingCausalVAEDecoder(cfg).eval()
        chunks_in = [torch.randn(1, cfg.z_dim, 2, 4, 4) for _ in range(4)]

        sync_pipe = SyncVAEPipeline(vae, "cpu")
        dual_pipe = DualStreamVAEPipeline(vae, "cpu")
        disagg_pipe = DisaggregatedVAEPipeline(vae, "cpu", use_shm=True)

        st_sync = VAEStreamState.create(vae.num_cache_slots)
        st_dual = VAEStreamState.create(vae.num_cache_slots)
        st_disagg = VAEStreamState.create(vae.num_cache_slots)

        try:
            for z in chunks_in:
                y_sync = sync_pipe.collect(sync_pipe.submit(z, st_sync))
                y_dual = dual_pipe.collect(dual_pipe.submit(z, st_dual))
                y_disagg = disagg_pipe.collect(disagg_pipe.submit(z, st_disagg))
                self.assertLess((y_sync - y_dual).abs().max().item(), 1e-5)
                self.assertLess((y_sync - y_disagg).abs().max().item(), 1e-5)

            # Submit uncollected item, close, and verify collect() raises instead of deadlocking.
            pending = disagg_pipe.submit(chunks_in[0], st_disagg)
            err_box: list[BaseException] = []

            def waiter() -> None:
                try:
                    disagg_pipe.collect(pending)
                except BaseException as exc:
                    err_box.append(exc)

            t = threading.Thread(target=waiter)
            disagg_pipe.close()
            t.start()
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive(), "collect() deadlocked after close()")
            self.assertTrue(any(isinstance(e, RuntimeError) for e in err_box))
        finally:
            disagg_pipe.close()
        self.assertEqual(disagg_pipe.relay.live_count, 0)

    def test_pipelined_stream_parity_vs_sync(self) -> None:
        torch.manual_seed(77)
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wb = WanConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=wb.dim, ffn_dim=wb.ffn_dim, num_heads=wb.num_heads, num_layers=wb.num_layers,
            in_dim=vae_cfg.z_dim, out_dim=vae_cfg.z_dim, freq_dim=wb.freq_dim,
            text_dim=wb.text_dim, text_len=wb.text_len, rope_max_seq_len=64,
        )
        dit_a = StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, vae_backend="tiny")).dit
        dit_b = StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, vae_backend="tiny")).dit
        dit_b.load_state_dict(dit_a.state_dict())
        vae_a = TinyStreamingVAEDecoder(vae_cfg, decoder_channels=(16, 8, 8)).eval()
        vae_b = TinyStreamingVAEDecoder(vae_cfg, decoder_channels=(16, 8, 8)).eval()
        vae_b.load_state_dict(vae_a.state_dict())

        scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4, denoising_steps=(1000.0,)
        )
        ctx = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)

        with (
            StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, vae_pipeline="sync"), dit=dit_a, vae=vae_a) as eng_sync,
            StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, vae_pipeline="disaggregated"), dit=dit_b, vae=vae_b) as eng_disagg,
        ):
            s_sync = eng_sync.create_session(scfg, context_embeds=ctx, seed=11)
            s_disagg = eng_disagg.create_session(scfg, context_embeds=ctx, seed=11)
            outs_sync = list(eng_sync.stream(s_sync, num_chunks=4))
            outs_disagg = list(eng_disagg.stream(s_disagg, num_chunks=4))
            # Resumed stream() (chunk_index > 0) stays continuously overlapped and matches sync parity.
            outs_sync_resumed = list(eng_sync.stream(s_sync, num_chunks=3))
            outs_disagg_resumed = list(eng_disagg.stream(s_disagg, num_chunks=3))

        for a, b in zip(outs_sync + outs_sync_resumed, outs_disagg + outs_disagg_resumed):
            self.assertEqual(a.chunk_index, b.chunk_index)
            self.assertLess((a.frames - b.frames).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
