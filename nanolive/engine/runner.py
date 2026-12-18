"""ExecutionRunner (M0 EagerRunner, M1 CUDAGraph-ready) and StreamEngine facade."""

from __future__ import annotations

import time
from typing import Callable, Iterator
import uuid

import torch

from nanolive.config import EngineConfig, StreamConfig
from nanolive.context import ControlEvent, StepMeta
from nanolive.engine.kv_cache import CrossAttnCache, StaticRollingKVCache, StreamStatePool
from nanolive.engine.pipeline import SyncVAEPipeline
from nanolive.engine.scheduler import BlockCausalScheduler
from nanolive.engine.session import BufferedChunk, StreamSession
from nanolive.models.stream_vae import StreamingCausalVAEDecoder, VAEStreamState
from nanolive.models.wan_dit import CausalWanDiT


def _resolve_dtype(name: str) -> torch.dtype:
    table = {"fp32": torch.float32, "float32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    if name not in table:
        raise ValueError(f"Unsupported dtype={name!r}, expected one of {sorted(table)}")
    return table[name]


class ExecutionRunner:
    """Stateless-model hot-path runner driving ``CausalWanDiT`` via static ``StepMeta``."""

    def __init__(
        self,
        dit: CausalWanDiT,
        latent_hw: tuple[int, int],
        device: torch.device | str,
    ) -> None:
        self.dit = dit
        self.wan_config = dit.config
        self.latent_hw = latent_hw
        self.device = torch.device(device)
        _, p_h, p_w = self.wan_config.patch_size
        self.grid_hw = (latent_hw[0] // p_h, latent_hw[1] // p_w)
        self._meta_cache: dict[tuple[int, int], StepMeta] = {}

    @property
    def freqs_t(self) -> torch.Tensor:
        return self.dit.freqs_t

    def get_step_meta(self, batch_size: int, active_frames: int) -> StepMeta:
        key = (batch_size, active_frames)
        meta = self._meta_cache.get(key)
        if meta is None:
            meta = StepMeta.allocate(
                batch_size=batch_size,
                active_frames=active_frames,
                grid_hw=self.grid_hw,
                device=self.device,
            )
            self._meta_cache[key] = meta
        return meta

    @torch.inference_mode()
    def denoise_step(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        session: StreamSession,
        meta: StepMeta,
    ) -> torch.Tensor:
        out = self.dit(
            x=x,
            t=t,
            context=session.context_embeds,
            meta=meta,
            state_pool=session.state_pool,
            rope_policy=session.config.rope_policy,
            camera_pose=session.active_camera_pose,
            action=session.active_action,
        )
        assert out is not None
        return out

    @torch.inference_mode()
    def commit_step(
        self,
        x_clean: torch.Tensor,
        t_ctx: torch.Tensor,
        session: StreamSession,
        meta: StepMeta,
    ) -> None:
        self.dit(
            x=x_clean,
            t=t_ctx,
            context=session.context_embeds,
            meta=meta,
            state_pool=session.state_pool,
            rope_policy=session.config.rope_policy,
            camera_pose=session.active_camera_pose,
            action=session.active_action,
        )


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

        self.dit = dit if dit is not None else CausalWanDiT(config.wan)
        self.dit.to(device=self.device, dtype=self.dtype).eval()
        self.dit.ensure_fp32_sensitive_params()

        self.vae = vae if vae is not None else StreamingCausalVAEDecoder(config.vae)
        self.vae.to(device=self.vae_device, dtype=self.dtype).eval()

        self.vae_pipeline = SyncVAEPipeline(self.vae, vae_device=self.vae_device)
        self._runners: dict[tuple[int, int], ExecutionRunner] = {}

    def _get_runner(self, latent_hw: tuple[int, int]) -> ExecutionRunner:
        runner = self._runners.get(latent_hw)
        if runner is None:
            runner = ExecutionRunner(self.dit, latent_hw=latent_hw, device=self.device)
            self._runners[latent_hw] = runner
        return runner

    def _encode_prompt(self, prompt: str | None, context_embeds: torch.Tensor | None) -> torch.Tensor:
        if context_embeds is not None:
            return context_embeds.to(device=self.device, dtype=self.dtype)
        if prompt is not None and self.prompt_encoder is not None:
            return self.prompt_encoder(prompt).to(device=self.device, dtype=self.dtype)
        raise ValueError(
            "Provide either pre-encoded context_embeds or configure StreamEngine(prompt_encoder=...)"
        )

    def create_session(
        self,
        stream_config: StreamConfig,
        prompt: str | None = None,
        context_embeds: torch.Tensor | None = None,
        batch_size: int = 1,
        seed: int | None = None,
    ) -> StreamSession:
        ctx = self._encode_prompt(prompt, context_embeds)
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
            new_ctx = self._encode_prompt(event.prompt, event.context_embeds)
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

        # 1. Denoise latent chunk (Phase A)
        clean_latent = scheduler.step_chunk(session, runner, noise=noise)

        # 2. Submit to VAE BEFORE commit (matches M1 async overlap order)
        handle = self.vae_pipeline.submit(clean_latent, session.vae_state)

        # 3. Clean KV commit pass (Phase B)
        scheduler.commit_clean_chunk(session, runner, clean_latent)

        # 4. Collect decoded RGB chunk and push through PacingBuffer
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

    def stream(
        self,
        session: StreamSession,
        num_chunks: int,
    ) -> Iterator[BufferedChunk]:
        """Yield ``num_chunks`` streamed RGB chunks for ``session``."""
        for _ in range(num_chunks):
            yield self.step_session(session)
