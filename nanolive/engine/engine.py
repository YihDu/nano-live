"""Top-level StreamEngine orchestrator wiring DiT, VAE, Scheduler, and Sessions."""

from __future__ import annotations

import time
from typing import Callable, Iterator
import uuid

import torch

from nanolive.config import EngineConfig, StreamConfig
from nanolive.engine.kv_cache import CrossAttnCache, StaticRollingKVCache, StreamStatePool
from nanolive.engine.pipeline import SyncVAEPipeline
from nanolive.engine.runner import CUDAGraphRunner, ExecutionRunner
from nanolive.engine.scheduler import BlockCausalScheduler
from nanolive.engine.session import BufferedChunk, StreamSession
from nanolive.layers.linear import apply_fp8_quantization
from nanolive.models.loader import load_causal_wan_dit, load_streaming_vae
from nanolive.models.stream_vae import StreamingCausalVAEDecoder, VAEStreamState
from nanolive.models.wan_dit import CausalWanDiT


def _resolve_dtype(name: str) -> torch.dtype:
    table = {"fp32": torch.float32, "float32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    if name not in table:
        raise ValueError(f"Unsupported dtype={name!r}, expected one of {sorted(table)}")
    return table[name]


class StreamEngine:
    """Top-level facade wiring CausalWanDiT, StreamingCausalVAE, Scheduler, and Sessions."""

    def __init__(
        self,
        config: EngineConfig,
        dit: CausalWanDiT | None = None,
        vae: StreamingCausalVAEDecoder | None = None,
        prompt_encoder: Callable[[str], torch.Tensor] | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.vae_device = torch.device(config.resolved_vae_device())
        self.dtype = _resolve_dtype(config.dtype)
        self.prompt_encoder = prompt_encoder

        if dit is not None:
            self.dit = dit.to(device=self.device, dtype=self.dtype).eval()
            self.dit.ensure_fp32_sensitive_params()
        elif config.model_path is not None:
            self.dit = load_causal_wan_dit(
                config.wan, config.model_path, device=self.device, dtype=self.dtype
            )
        else:
            self.dit = CausalWanDiT(config.wan).to(device=self.device, dtype=self.dtype).eval()
            self.dit.ensure_fp32_sensitive_params()

        if config.quant == "fp8":
            apply_fp8_quantization(self.dit)
        elif config.quant != "none":
            raise ValueError(f"Unsupported quant={config.quant!r}, expected 'none' or 'fp8'")

        if vae is not None:
            self.vae = vae.to(device=self.vae_device, dtype=self.dtype).eval()
        elif config.vae_path is not None:
            self.vae = load_streaming_vae(
                config.vae, config.vae_path, device=self.vae_device, dtype=self.dtype
            )
        else:
            self.vae = StreamingCausalVAEDecoder(config.vae).to(
                device=self.vae_device, dtype=self.dtype
            ).eval()

        self.vae_pipeline = SyncVAEPipeline(self.vae, vae_device=self.vae_device)
        self._runners: dict[tuple[int, int], ExecutionRunner] = {}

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

    def create_session(
        self,
        stream_config: StreamConfig,
        prompt: str | None = None,
        context_embeds: torch.Tensor | None = None,
        batch_size: int = 1,
        seed: int | None = None,
    ) -> StreamSession:
        ctx = self._encode_prompt(prompt, context_embeds, batch_size=batch_size)
        tok_per_frame = stream_config.tokens_per_latent_frame(self.config.wan, self.config.vae)
        max_active = max(
            stream_config.chunk_frames,
            stream_config.first_chunk_frames or stream_config.chunk_frames,
        )
        kv = StaticRollingKVCache(
            num_layers=self.config.wan.num_layers,
            batch_size=batch_size,
            sink_frames=stream_config.sink_frames,
            window_frames=stream_config.window_frames,
            max_active_frames=max_active,
            tokens_per_frame=tok_per_frame,
            num_heads=self.config.wan.num_heads,
            head_dim=self.config.wan.head_dim,
            dtype=self.dtype,
            device=self.device,
            rope_policy=stream_config.rope_policy,
            rope_refresh_frame=stream_config.rope_refresh_frame,
        )
        cross = CrossAttnCache(
            num_layers=self.config.wan.num_layers,
            batch_size=batch_size,
            text_len=int(ctx.shape[1]),
            num_heads=self.config.wan.num_heads,
            head_dim=self.config.wan.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        vae_state = VAEStreamState.create(self.vae.num_cache_slots)
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)

        return StreamSession(
            session_id=uuid.uuid4().hex[:12],
            config=stream_config,
            state_pool=StreamStatePool(self_attn=kv, cross_attn=cross),
            vae_state=vae_state,
            context_embeds=ctx,
            generator=gen,
        )

    def _apply_pending_control(
        self,
        session: StreamSession,
        scheduler: BlockCausalScheduler,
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

    def step_session(
        self,
        session: StreamSession,
        noise: torch.Tensor | None = None,
    ) -> BufferedChunk:
        """Execute one full streaming chunk tick: Control -> DiT -> VAE -> KV Commit."""
        t0 = time.perf_counter()
        latent_hw = session.config.latent_spatial_hw(self.config.vae)
        runner = self._get_runner(latent_hw)
        scheduler = BlockCausalScheduler(session.config)

        self._apply_pending_control(session, scheduler, runner)
        chunk_idx = session.chunk_index

        clean_latent = scheduler.step_chunk(session, runner, noise=noise)
        handle = self.vae_pipeline.submit(clean_latent, session.vae_state)
        scheduler.commit_clean_chunk(session, runner, clean_latent)

        rgb_chunk = self.vae_pipeline.collect(handle)
        now = time.perf_counter()
        chunk = BufferedChunk(
            frames=rgb_chunk,
            chunk_index=chunk_idx,
            control_event_id=session.active_event_id,
            produced_at_s=now,
            action_timestamp_s=session._pending_action_ts,
        )
        session._pending_action_ts = None
        session.pacing_buffer.push(chunk)
        emitted = session.pacing_buffer.pop()
        assert emitted is not None
        session.telemetry.record_chunk(emitted, latency_ms=(now - t0) * 1000.0, emit_time_s=now)
        return emitted

    def stream(self, session: StreamSession, num_chunks: int) -> Iterator[BufferedChunk]:
        for _ in range(num_chunks):
            yield self.step_session(session)
