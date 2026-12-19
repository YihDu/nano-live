"""Top-level StreamEngine orchestrator wiring DiT, VAE, Scheduler, and Sessions."""

from __future__ import annotations

import time
from typing import Callable, Iterator
import uuid

import torch
import torch.nn as nn

from nanolive.config import EngineConfig, RoPEPolicy, StreamConfig
from nanolive.engine.kv_cache import CrossAttnCache, StaticRollingKVCache, StreamStatePool
from nanolive.engine.pipeline import (
    BaseVAEPipeline,
    DecodeHandle,
    DisaggregatedVAEPipeline,
    DualStreamVAEPipeline,
    StreamingVAEProtocol,
    SyncVAEPipeline,
)
from nanolive.engine.runner import CUDAGraphRunner, ExecutionRunner
from nanolive.engine.scheduler import BaseScheduler, BlockCausalScheduler, RollingFIFOScheduler
from nanolive.engine.session import BufferedChunk, StreamSession
from nanolive.layers.linear import apply_fp8_quantization, apply_tensor_parallel
from nanolive.models.loader import load_causal_wan_dit, load_streaming_vae, load_tiny_vae
from nanolive.models.stream_vae import StreamingCausalVAEDecoder, VAEStreamState
from nanolive.models.tiny_vae import TinyStreamingVAEDecoder
from nanolive.models.wan_dit import CausalWanDiT


def _resolve_dtype(name: str) -> torch.dtype:
    table = {"fp32": torch.float32, "float32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    if name not in table:
        raise ValueError(f"Unsupported dtype={name!r}, expected one of {sorted(table)}")
    return table[name]


class StreamEngine:
    """Top-level facade wiring CausalWanDiT, StreamingCausalVAE, Scheduler, and Sessions."""

    def __init__(
        self, config: EngineConfig, dit: CausalWanDiT | None = None, vae: nn.Module | None = None,
        prompt_encoder: Callable[[str], torch.Tensor] | None = None,
        tp_rank: int = 0, tp_size: int = 1, tp_group: object = None,
    ) -> None:
        self.config, self.device = config, torch.device(config.device)
        self.vae_device, self.dtype = torch.device(config.resolved_vae_device()), _resolve_dtype(config.dtype)
        self.prompt_encoder, self.tp_rank, self.tp_size = prompt_encoder, tp_rank, tp_size

        if dit is not None:
            self.dit = dit.to(device=self.device, dtype=self.dtype).eval()
            self.dit.ensure_fp32_sensitive_params()
        elif config.model_path is not None:
            self.dit = load_causal_wan_dit(config.wan, config.model_path, device=self.device, dtype=self.dtype)
        else:
            self.dit = CausalWanDiT(config.wan).to(device=self.device, dtype=self.dtype).eval()
            self.dit.ensure_fp32_sensitive_params()

        if tp_size > 1:
            apply_tensor_parallel(self.dit, tp_rank=tp_rank, tp_size=tp_size, tp_group=tp_group)
        if config.quant == "fp8":
            apply_fp8_quantization(self.dit)
        elif config.quant != "none":
            raise ValueError(f"Unsupported quant={config.quant!r}, expected 'none' or 'fp8'")

        if vae is not None:
            self.vae: StreamingVAEProtocol = vae.to(device=self.vae_device, dtype=self.dtype).eval()  # type: ignore[assignment]
        elif config.vae_backend == "tiny":
            if config.vae_path is not None:
                self.vae = load_tiny_vae(
                    config.vae, config.vae_path, device=self.vae_device, dtype=self.dtype
                )
            else:
                self.vae = TinyStreamingVAEDecoder(config.vae).to(
                    device=self.vae_device, dtype=self.dtype
                ).eval()
        elif config.vae_backend == "causal3d":
            if config.vae_path is not None:
                self.vae = load_streaming_vae(
                    config.vae, config.vae_path, device=self.vae_device, dtype=self.dtype
                )
            else:
                self.vae = StreamingCausalVAEDecoder(config.vae).to(
                    device=self.vae_device, dtype=self.dtype
                ).eval()
        else:
            raise ValueError(f"Unsupported vae_backend={config.vae_backend!r}")

        self.vae_pipeline: BaseVAEPipeline = self._build_vae_pipeline(config.vae_pipeline)
        self._runners: dict[tuple[int, int], ExecutionRunner] = {}

    def _build_vae_pipeline(self, mode: str) -> BaseVAEPipeline:
        if mode == "sync":
            return SyncVAEPipeline(self.vae, vae_device=self.vae_device)
        if mode == "dual_stream":
            if self.vae_device != self.device:
                raise ValueError(
                    f"vae_pipeline='dual_stream' requires vae_device == device "
                    f"(got {self.vae_device} vs {self.device}); use 'disaggregated' for 2-GPU."
                )
            return DualStreamVAEPipeline(
                self.vae, vae_device=self.vae_device, pin_d2h=self.config.pin_d2h
            )
        if mode == "disaggregated":
            return DisaggregatedVAEPipeline(self.vae, vae_device=self.vae_device)
        raise ValueError(f"Unsupported vae_pipeline={mode!r}, expected sync|dual_stream|disaggregated")

    def close(self) -> None:
        self.vae_pipeline.close()

    def __enter__(self) -> StreamEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_runner(self, latent_hw: tuple[int, int]) -> ExecutionRunner:
        runner = self._runners.get(latent_hw)
        if runner is None:
            cls = CUDAGraphRunner if self.config.use_cuda_graph else ExecutionRunner
            runner = cls(self.dit, latent_hw=latent_hw, device=self.device)
            self._runners[latent_hw] = runner
        return runner

    def _encode_prompt(
        self, prompt: str | None, context_embeds: torch.Tensor | None, batch_size: int
    ) -> torch.Tensor:
        if context_embeds is not None:
            ctx = context_embeds.to(device=self.device, dtype=self.dtype)
        elif prompt is not None and self.prompt_encoder is not None:
            ctx = self.prompt_encoder(prompt).to(device=self.device, dtype=self.dtype)
        else:
            raise ValueError(
                "Provide either pre-encoded context_embeds or configure StreamEngine(prompt_encoder=...)"
            )
        if ctx.shape[0] == 1 and batch_size > 1:
            ctx = ctx.expand(batch_size, -1, -1).contiguous()
        if ctx.shape[0] != batch_size:
            raise ValueError(f"context batch {ctx.shape[0]} != session batch_size {batch_size}")
        return ctx

    def _make_scheduler(self, stream_config: StreamConfig) -> BaseScheduler:
        if self.config.scheduler == "block_causal":
            return BlockCausalScheduler(stream_config)
        if self.config.scheduler == "rolling_fifo":
            return RollingFIFOScheduler(stream_config)
        raise ValueError(f"Unsupported scheduler={self.config.scheduler!r}, expected block_causal|rolling_fifo")

    def create_session(
        self, stream_config: StreamConfig, prompt: str | None = None,
        context_embeds: torch.Tensor | None = None, batch_size: int = 1, seed: int | None = None,
    ) -> StreamSession:
        ctx = self._encode_prompt(prompt, context_embeds, batch_size=batch_size)
        tok_per_frame = stream_config.tokens_per_latent_frame(self.config.wan, self.config.vae)
        if self.config.scheduler == "rolling_fifo":
            if stream_config.first_chunk_frames is not None:
                raise ValueError("rolling_fifo requires uniform chunk_frames (set first_chunk_frames=None)")
            max_active = len(stream_config.denoising_steps) * stream_config.chunk_frames
        else:
            max_active = max(
                stream_config.chunk_frames, stream_config.first_chunk_frames or stream_config.chunk_frames
            )
        w = self.config.wan
        eff_refresh = min(stream_config.rope_refresh_frame, w.rope_max_seq_len)
        if stream_config.rope_policy == RoPEPolicy.POST_ROPE_REWIND:
            if stream_config.sink_frames + stream_config.window_frames + max_active > eff_refresh:
                raise ValueError(
                    f"KV capacity + active ({stream_config.sink_frames + stream_config.window_frames + max_active}) "
                    f"exceeds effective rope_refresh_frame ({eff_refresh})"
                )
        local_heads = self.dit.blocks[0].self_attn.num_heads
        kv = StaticRollingKVCache(
            w.num_layers, batch_size, stream_config.sink_frames, stream_config.window_frames,
            max_active, tok_per_frame, local_heads, w.head_dim, self.dtype, self.device,
            rope_policy=stream_config.rope_policy, rope_refresh_frame=eff_refresh,
        )
        cross = CrossAttnCache(
            w.num_layers, batch_size, int(ctx.shape[1]), local_heads, w.head_dim, self.dtype, self.device
        )
        vae_state = VAEStreamState.create(self.vae.num_cache_slots)
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)
        return StreamSession(
            session_id=uuid.uuid4().hex[:12], config=stream_config,
            state_pool=StreamStatePool(self_attn=kv, cross_attn=cross),
            vae_state=vae_state, context_embeds=ctx, generator=gen,
        )

    def _apply_pending_control(
        self,
        session: StreamSession,
        scheduler: BaseScheduler,
        runner: ExecutionRunner,
    ) -> None:
        event = session.control_queue.drain_latest()
        if event is None:
            return
        session.active_event_id = event.event_id
        session._pending_action_ts = event.timestamp_s
        if event.camera_pose is not None:
            session.active_camera_pose = event.camera_pose.to(device=self.device)
        if event.action is not None:
            session.active_action = event.action.to(device=self.device)
        if event.has_prompt_change:
            batch_size = session.state_pool.self_attn.batch_size
            new_ctx = self._encode_prompt(event.prompt, event.context_embeds, batch_size=batch_size)
            scheduler.recache_for_prompt(session, runner, new_ctx)

    def _submit_chunk(
        self, session: StreamSession, noise: torch.Tensor | None = None
    ) -> tuple[DecodeHandle, int, int, float, float | None]:
        t0 = time.perf_counter()
        latent_hw = session.config.latent_spatial_hw(self.config.vae)
        runner = self._get_runner(latent_hw)
        scheduler = self._make_scheduler(session.config)
        self._apply_pending_control(session, scheduler, runner)
        chunk_idx = session.chunk_index
        evt_id, action_ts = scheduler.resolve_emitted_control(
            session, session.active_event_id, session._pending_action_ts
        )
        session._pending_action_ts = None

        clean_latent = scheduler.step_chunk(session, runner, noise=noise)
        handle = self.vae_pipeline.submit(clean_latent, session.vae_state)
        scheduler.commit_clean_chunk(session, runner, clean_latent)
        return handle, chunk_idx, evt_id, t0, action_ts

    def _finalize_chunk(
        self,
        session: StreamSession,
        pending: tuple[DecodeHandle, int, int, float, float | None],
    ) -> BufferedChunk:
        handle, chunk_idx, evt_id, t0, action_ts = pending
        rgb_chunk = self.vae_pipeline.collect(handle)
        now = time.perf_counter()
        chunk = BufferedChunk(
            frames=rgb_chunk,
            chunk_index=chunk_idx,
            control_event_id=evt_id,
            produced_at_s=now,
            action_timestamp_s=action_ts,
        )
        session.pacing_buffer.push(chunk)
        emitted = session.pacing_buffer.pop() or chunk
        session.telemetry.record_chunk(emitted, latency_ms=(now - t0) * 1000.0, emit_time_s=now)
        return emitted

    def step_session(
        self, session: StreamSession, noise: torch.Tensor | None = None
    ) -> BufferedChunk:
        """Execute one synchronous streaming chunk tick."""
        return self._finalize_chunk(session, self._submit_chunk(session, noise=noise))

    def stream(self, session: StreamSession, num_chunks: int) -> Iterator[BufferedChunk]:
        """Yield ``num_chunks`` RGB chunks: Chunk 0 emits immediately for min TTFT, then 1-chunk overlap."""
        if num_chunks <= 0:
            return
        use_overlap = not isinstance(self.vae_pipeline, SyncVAEPipeline)
        if not use_overlap or num_chunks == 1:
            for _ in range(num_chunks):
                yield self.step_session(session)
            return

        # Emit true Chunk 0 synchronously for min TTFT; resumed sessions stay fully overlapped.
        start_idx = 1
        if session.chunk_index == 0:
            yield self.step_session(session)
            start_idx = 2
        pending = self._submit_chunk(session)
        for _ in range(start_idx, num_chunks):
            if len(session.control_queue) > 0:
                yield self._finalize_chunk(session, pending)
                pending = self._submit_chunk(session)
                continue
            next_pending = self._submit_chunk(session)
            yield self._finalize_chunk(session, pending)
            pending = next_pending
        yield self._finalize_chunk(session, pending)
