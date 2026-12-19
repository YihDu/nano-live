"""Streaming schedulers: BlockCausalScheduler (M0, min A2F) & RollingFIFOScheduler (M2, max FPS)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import TYPE_CHECKING

import torch

from nanolive.config import StreamConfig

if TYPE_CHECKING:
    from nanolive.engine.runner import ExecutionRunner
    from nanolive.engine.session import StreamSession


def flow_matching_step(
    x_t: torch.Tensor,
    pred_v: torch.Tensor,
    t_cur: float,
    t_next: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Precision-safe FP32 Flow Matching step (x_t -> x_0 -> re-noise to t_next)."""
    sigma_cur = float(t_cur) / 1000.0
    sigma_next = float(t_next) / 1000.0
    x_0 = x_t.float() - sigma_cur * pred_v.float()
    if sigma_next <= 0.0:
        return x_0.to(x_t.dtype)
    eps = torch.randn(x_0.shape, dtype=torch.float32, device=x_0.device, generator=generator)
    return ((1.0 - sigma_next) * x_0 + sigma_next * eps).to(x_t.dtype)


def resolve_denoising_steps(config: StreamConfig) -> tuple[float, ...]:
    """Apply Wan/Self-Forcing flow-shift warping ``sigma' = s*sigma / (1 + (s-1)*sigma)``."""
    steps = config.denoising_steps
    if not config.warp_denoising_steps or config.flow_shift == 1.0:
        return tuple(float(t) for t in steps)
    s = float(config.flow_shift)
    return tuple(
        1000.0 * ((s * (float(t) / 1000.0)) / (1.0 + (s - 1.0) * (float(t) / 1000.0)))
        if float(t) > 0.0 else 0.0
        for t in steps
    )


class BaseScheduler(ABC):
    """Shared strategy contract for BlockCausalScheduler and RollingFIFOScheduler."""

    def __init__(self, config: StreamConfig) -> None:
        self.config = config

    @abstractmethod
    def step_chunk(
        self, session: StreamSession, runner: ExecutionRunner, noise: torch.Tensor | None = None
    ) -> torch.Tensor: ...

    def resolve_emitted_control(
        self, session: StreamSession, evt_id: int, action_ts: float | None
    ) -> tuple[int, float | None]:
        """Return ``(event_id, action_timestamp_s)`` for the chunk emitted on this tick."""
        return evt_id, action_ts

    def commit_clean_chunk(
        self, session: StreamSession, runner: ExecutionRunner, clean_latent: torch.Tensor
    ) -> bool:
        chunk_frames = int(clean_latent.shape[2])
        kv = session.state_pool.self_attn
        meta = runner.get_step_meta(batch_size=kv.batch_size, active_frames=chunk_frames)
        kv.prepare_commit_meta(meta, chunk_frames, skip_head=True)
        t_ctx = runner.get_frame_t_vec((float(self.config.context_noise),), chunk_frames, kv.batch_size)
        runner.commit_step(clean_latent, t_ctx, session, meta)
        rewound = kv.advance_after_commit(chunk_frames, freqs_t=runner.freqs_t)
        session.record_clean_latent(clean_latent)
        session.chunk_index += 1
        return rewound

    def recache_for_prompt(
        self, session: StreamSession, runner: ExecutionRunner, new_context_embeds: torch.Tensor
    ) -> int:
        """LongLive ``kv_recache()``: preserve global sink, rebuild rolling KV with new prompt."""
        session.context_embeds = new_context_embeds
        session.state_pool.cross_attn.invalidate()
        kv = session.state_pool.self_attn
        recent = session.recent_clean_latents

        kv.reset(preserve_sink=True)
        refreshed_frames = 0
        for clean_chunk in recent:
            f_c = int(clean_chunk.shape[2])
            meta = runner.get_step_meta(batch_size=kv.batch_size, active_frames=f_c)
            kv.prepare_commit_meta(meta, f_c, skip_head=True)
            t_ctx = runner.get_frame_t_vec((float(self.config.context_noise),), f_c, kv.batch_size)
            runner.commit_step(clean_chunk.to(device=kv.slab.device, dtype=kv.slab.dtype), t_ctx, session, meta)
            kv.advance_after_commit(f_c, freqs_t=runner.freqs_t)
            refreshed_frames += f_c
        return refreshed_frames


class BlockCausalScheduler(BaseScheduler):
    """Two-phase Block-Causal AR scheduler (M=1; minimum TTFT & Action-to-Frame Latency)."""

    def chunk_frames_for_index(self, chunk_index: int) -> int:
        if chunk_index == 0 and self.config.first_chunk_frames is not None:
            return self.config.first_chunk_frames
        return self.config.chunk_frames

    def step_chunk(
        self, session: StreamSession, runner: ExecutionRunner, noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        chunk_frames = self.chunk_frames_for_index(session.chunk_index)
        kv = session.state_pool.self_attn
        b, device, dtype = kv.batch_size, kv.slab.device, kv.slab.dtype
        h_lat, w_lat = runner.latent_hw
        c_lat = runner.wan_config.in_dim

        x = (
            torch.randn((b, c_lat, chunk_frames, h_lat, w_lat), dtype=dtype, device=device, generator=session.generator)
            if noise is None
            else noise.to(device=device, dtype=dtype)
        )
        meta = runner.get_step_meta(batch_size=b, active_frames=chunk_frames)
        steps = resolve_denoising_steps(self.config)

        kv.prepare_denoise_meta(meta, chunk_frames)
        for idx, t_cur in enumerate(steps):
            t_vec = runner.get_frame_t_vec((t_cur,), chunk_frames, b)
            pred_v = runner.denoise_step(x, t_vec, session, meta)
            t_next = steps[idx + 1] if (idx + 1) < len(steps) else 0.0
            x = flow_matching_step(x, pred_v, t_cur=t_cur, t_next=t_next, generator=session.generator)
        return x


class RollingFIFOScheduler(BaseScheduler):
    """Rolling-Window Joint Denoising scheduler (RollingForcing / Diffusion Forcing)."""

    BANK_KEY = "rolling_fifo_window"
    META_KEY = "rolling_fifo_meta"

    def _sample_noise(self, session: StreamSession, runner: ExecutionRunner) -> torch.Tensor:
        kv = session.state_pool.self_attn
        h_lat, w_lat = runner.latent_hw
        return torch.randn(
            (kv.batch_size, runner.wan_config.in_dim, self.config.chunk_frames, h_lat, w_lat),
            dtype=kv.slab.dtype, device=kv.slab.device, generator=session.generator,
        )

    def recache_for_prompt(
        self, session: StreamSession, runner: ExecutionRunner, new_context_embeds: torch.Tensor
    ) -> int:
        # Drop stale old-prompt in-flight FIFO chunks before rebuilding rolling KV.
        session.state_pool.extra_banks.pop(self.BANK_KEY, None)
        session.state_pool.extra_banks.pop(self.META_KEY, None)
        return super().recache_for_prompt(session, runner, new_context_embeds)

    def resolve_emitted_control(
        self, session: StreamSession, evt_id: int, action_ts: float | None
    ) -> tuple[int, float | None]:
        """Track true M-chunk Action-to-Frame Latency across the FIFO shift register."""
        m_chunks = len(resolve_denoising_steps(self.config))
        meta_q: deque[tuple[int, float | None]] | None = session.state_pool.extra_banks.get(self.META_KEY)
        if meta_q is None:
            meta_q = deque([(evt_id, action_ts)] + [(evt_id, None)] * (m_chunks - 1))
            session.state_pool.extra_banks[self.META_KEY] = meta_q
            return meta_q.popleft()
        meta_q.append((evt_id, action_ts))
        return meta_q.popleft()

    def _init_fifo_window(
        self, session: StreamSession, runner: ExecutionRunner, first_noise: torch.Tensor | None = None
    ) -> list[torch.Tensor]:
        steps = resolve_denoising_steps(self.config)
        m_chunks, c_f = len(steps), self.config.chunk_frames
        kv = session.state_pool.self_attn
        slots = [self._sample_noise(session, runner) for _ in range(m_chunks)]
        if first_noise is not None:
            slots[0] = first_noise.to(device=kv.slab.device, dtype=kv.slab.dtype)
        for stage in range(m_chunks - 1):
            n_active = stage + 1
            x_act = torch.cat(slots[:n_active], dim=2)
            chunk_t = tuple(steps[stage - s] for s in range(n_active))
            t_vec = runner.get_frame_t_vec(chunk_t, c_f, kv.batch_size)
            meta = runner.get_step_meta(batch_size=kv.batch_size, active_frames=n_active * c_f, num_active_chunks=n_active)
            kv.prepare_denoise_meta(meta, chunk_frames=n_active * c_f)
            # Priming uses transient shapes (n_active < M): run eager to avoid capturing dead CUDA Graphs.
            pred_v = runner.denoise_step(x_act, t_vec, session, meta, use_graph=False)
            for s in range(n_active):
                slots[s] = flow_matching_step(
                    slots[s], pred_v[:, :, s * c_f : (s + 1) * c_f],
                    steps[stage - s], steps[stage - s + 1], generator=session.generator,
                )
        return slots

    def step_chunk(
        self, session: StreamSession, runner: ExecutionRunner, noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        steps = resolve_denoising_steps(self.config)
        m_chunks, c_f = len(steps), self.config.chunk_frames
        kv = session.state_pool.self_attn
        h_lat, w_lat = runner.latent_hw
        expected_shape = (kv.batch_size, runner.wan_config.in_dim, c_f, h_lat, w_lat)
        if noise is not None and tuple(noise.shape) != expected_shape:
            raise ValueError(f"Expected noise shape {expected_shape}, got {tuple(noise.shape)}")

        win_tensor: torch.Tensor | None = session.state_pool.extra_banks.get(self.BANK_KEY)
        if win_tensor is None:
            slots = self._init_fifo_window(session, runner, first_noise=noise)
            tail_noise = self._sample_noise(session, runner)
        else:
            slots = list(win_tensor.split(c_f, dim=2))
            tail_noise = self._sample_noise(session, runner) if noise is None else noise.to(
                device=kv.slab.device, dtype=kv.slab.dtype
            )

        x_win = torch.cat(slots, dim=2)
        chunk_t = tuple(steps[m_chunks - 1 - s] for s in range(m_chunks))
        t_vec = runner.get_frame_t_vec(chunk_t, c_f, kv.batch_size)
        meta = runner.get_step_meta(batch_size=kv.batch_size, active_frames=m_chunks * c_f, num_active_chunks=m_chunks)
        kv.prepare_denoise_meta(meta, chunk_frames=m_chunks * c_f)
        pred_v = runner.denoise_step(x_win, t_vec, session, meta)

        clean_slot0 = flow_matching_step(
            slots[0], pred_v[:, :, 0:c_f], t_cur=steps[-1], t_next=0.0, generator=session.generator
        )
        next_slots = [
            flow_matching_step(
                slots[s], pred_v[:, :, s * c_f : (s + 1) * c_f],
                steps[m_chunks - 1 - s], steps[m_chunks - s], generator=session.generator,
            )
            for s in range(1, m_chunks)
        ]
        next_slots.append(tail_noise)
        session.state_pool.extra_banks[self.BANK_KEY] = torch.cat(next_slots, dim=2)
        return clean_slot0
