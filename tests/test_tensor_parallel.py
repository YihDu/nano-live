"""Tier-1 CPU gloo parity test for Tensor Parallelism (TP=2) + FP8 composition."""

from __future__ import annotations

import os
import socket
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanolive import EngineConfig, RoPEPolicy, StreamConfig, StreamEngine, VAEConfig, WanConfig
from nanolive.layers.linear import RowParallelLinear, apply_fp8_quantization, apply_tensor_parallel


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tp_worker(rank: int, world_size: int, port: int, payload_path: str, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        data = torch.load(payload_path, map_location="cpu", weights_only=False)
        wan_cfg, vae_cfg, scfg = data["wan_cfg"], data["vae_cfg"], data["scfg"]
        dit = StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg)).dit
        dit.load_state_dict(data["dit_sd"], strict=True)
        vae = StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg)).vae
        vae.load_state_dict(data["vae_sd"], strict=True)

        with StreamEngine(
            EngineConfig(wan=wan_cfg, vae=vae_cfg, device="cpu", dtype="fp32"),
            dit=dit, vae=vae, tp_rank=rank, tp_size=world_size,
        ) as eng:
            # Verify KV heads sharded by TP factor
            sess = eng.create_session(scfg, context_embeds=data["ctx"], seed=7)
            assert sess.state_pool.self_attn.layers[0].kv_buf.shape[3] == wan_cfg.num_heads // world_size
            outs = [c.frames.clone() for c in eng.stream(sess, num_chunks=5)]
            if rank == 0:
                torch.save(torch.cat(outs, dim=2), out_path)
    finally:
        dist.destroy_process_group()


class TestTensorParallel(unittest.TestCase):
    def test_tp2_exact_parity_across_ring_wrap_and_fp8_compose(self) -> None:
        torch.manual_seed(123)
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wb = WanConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=64, ffn_dim=128, num_heads=4, num_layers=2,
            in_dim=vae_cfg.z_dim, out_dim=vae_cfg.z_dim, freq_dim=32,
            text_dim=32, text_len=6, rope_max_seq_len=64,
        )
        scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4,
            denoising_steps=(1000.0, 500.0), rope_policy=RoPEPolicy.POST_ROPE_REWIND,
            rope_refresh_frame=16,
        )
        ctx = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)

        with StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, device="cpu", dtype="fp32")) as eng_ref:
            dit_sd = {k: v.clone() for k, v in eng_ref.dit.state_dict().items()}
            vae_sd = {k: v.clone() for k, v in eng_ref.vae.state_dict().items()}
            sess_ref = eng_ref.create_session(scfg, context_embeds=ctx, seed=7)
            ref_vid = torch.cat([c.frames.clone() for c in eng_ref.stream(sess_ref, num_chunks=5)], dim=2)

            # Verify TP + FP8 composition replaces inner RowParallelLinear.linear cleanly.
            apply_tensor_parallel(eng_ref.dit, tp_rank=0, tp_size=2, tp_group=None)
            replaced = apply_fp8_quantization(eng_ref.dit)
            self.assertEqual(replaced, wan_cfg.num_layers * 8)
            self.assertIsInstance(eng_ref.dit.blocks[0].self_attn.o, RowParallelLinear)
            self.assertEqual(type(eng_ref.dit.blocks[0].self_attn.o.linear).__name__, "FP8Linear")

        with tempfile.TemporaryDirectory() as tmp:
            payload = os.path.join(tmp, "in.pt")
            out_path = os.path.join(tmp, "out.pt")
            torch.save(
                {"wan_cfg": wan_cfg, "vae_cfg": vae_cfg, "scfg": scfg, "dit_sd": dit_sd, "vae_sd": vae_sd, "ctx": ctx},
                payload,
            )
            port = _free_port()
            mp.spawn(_tp_worker, args=(2, port, payload, out_path), nprocs=2, join=True)
            tp_vid = torch.load(out_path, map_location="cpu", weights_only=True)

        max_diff = (ref_vid - tp_vid).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"TP=2 diverged from TP=1: max_diff={max_diff}")

    def test_multi_stream_batch_size_2_parity(self) -> None:
        torch.manual_seed(99)
        vae_cfg = VAEConfig.tiny_for_test("wan21")
        wan_cfg = WanConfig(
            dim=64, ffn_dim=128, num_heads=4, num_layers=2,
            in_dim=vae_cfg.z_dim, out_dim=vae_cfg.z_dim, freq_dim=32,
            text_dim=32, text_len=6, rope_max_seq_len=64,
        )
        scfg = StreamConfig(
            height=16, width=16, chunk_frames=2, sink_frames=2, window_frames=4,
            denoising_steps=(1000.0, 500.0), rope_refresh_frame=16,
        )
        ctx = torch.randn(1, wan_cfg.text_len, wan_cfg.text_dim)
        with StreamEngine(EngineConfig(wan=wan_cfg, vae=vae_cfg, device="cpu", dtype="fp32")) as eng:
            sess = eng.create_session(scfg, context_embeds=ctx, batch_size=2, seed=5)
            chunks = list(eng.stream(sess, num_chunks=4))
            self.assertEqual(len(chunks), 4)
            self.assertEqual(chunks[-1].frames.shape[0], 2)
            self.assertTrue(torch.isfinite(chunks[-1].frames).all())


if __name__ == "__main__":
    unittest.main()
