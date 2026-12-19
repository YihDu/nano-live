"""Streaming denoising schedulers: BlockCausalScheduler (M0) and BaseScheduler protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

from nanolive.config import StreamConfig
from nanolive.context import StepMeta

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
    """Precision-safe FP32 Flow Matching step (x_t -> x_0 -> re-noise to t_next).

    Matches standard Wan / Self-Forcing / LongLive rectified-flow transition
    on ``t in [0, 1000]``: ``x_0 = x_t - sigma_cur * v``, then
    ``x_next = (1 - sigma_next) * x_0 + sigma_next * eps`` when ``t_next > 0``.
    """
    sigma_cur = float(t_cur) / 1000.0
    sigma_next = float(t_next) / 1000.0
    x_0 = x_t.float() - sigma_cur * pred_v.float()
    if sigma_next <= 0.0:
        return x_0.to(x_t.dtype)
    eps = torch.randn(x_0.shape, dtype=torch.float32, device=x_0.device, generator=generator)
    x_next = (1.0 - sigma_next) * x_0 + sigma_next * eps
    return x_next.to(x_t.dtype)


def resolve_denoising_steps(config: StreamConfig) -> tuple[float, ...]:
    """Apply Wan/Self-Forcing flow-shift warping ``sigma' = s*sigma / (1 + (s-1)*sigma)``."""
    steps = config.denoising_steps
    if not config.warp_denoising_steps or config.flow_shift == 1.0:
        return tuple(float(t) for t in steps)
    s = float(config.flow_shift)
    warped: list[float] = []
    for t in steps:
        sigma = float(t) / 1000.0
        sigma_w = (s * sigma) / (1.0 + (s - 1.0) * sigma) if sigma > 0.0 else 0.0
        warped.append(1000.0 * sigma_w)
    return tuple(warped)


class BaseScheduler(ABC):
    """Strategy interface shared by BlockCausalScheduler (M0) and RollingFIFOScheduler (M2)."""

    @abstractmethod
    def step_chunk(
        self,
        session: StreamSession,
        runner: ExecutionRunner,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate one denoised latent chunk ``[B, C_lat, F_chunk, H_lat, W_lat]``."""


class BlockCausalScheduler(BaseScheduler):
    """Two-phase Block-Causal AR scheduler (CausVid / Self-Forcing / LongLive).

    Phase A: ``K`` read-only denoising steps (past KV untouched; active chunk
    writes to WorkingTail).
    Phase B: ``1`` clean ``t = context_noise`` commit pass (``skip_head=True``)
    writing clean K/V into the rolling ring and advancing pointers.
    """

    def __init__(self, config: StreamConfig) -> None:
        self.config = config

    def chunk_frames_for_index(self, chunk_index: int) -> int:
        if chunk_index == 0 and self.config.first_chunk_frames is not None:
            return self.config.first_chunk_frames
        return self.config.chunk_frames

    def step_chunk(
        self,
        session: StreamSession,
        runner: ExecutionRunner,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        chunk_frames = self.chunk_frames_for_index(session.chunk_index)
        kv = session.state_pool.self_attn
        b = kv.batch_size
        h_lat, w_lat = runner.latent_hw
        c_lat = runner.wan_config.in_dim
        device = kv.slab.device
        dtype = kv.slab.dtype

        if noise is None:
            x = torch.randn(
                (b, c_lat, chunk_frames, h_lat, w_lat),
                dtype=dtype,
                device=device,
                generator=session.generator,
            )
        else:
            x = noise.to(device=device, dtype=dtype)

        meta = runner.get_step_meta(batch_size=b, active_frames=chunk_frames)
        steps = resolve_denoising_steps(self.config)

        # Phase A: K read-only denoising steps
        kv.prepare_denoise_meta(meta, chunk_frames)
        for idx, t_cur in enumerate(steps):
            t_vec = torch.full((b, chunk_frames), float(t_cur), dtype=torch.float32, device=device)
            pred_v = runner.denoise_step(x, t_vec, session, meta)
            t_next = steps[idx + 1] if (idx + 1) < len(steps) else 0.0
            x = flow_matching_step(x, pred_v, t_cur=t_cur, t_next=t_next, generator=session.generator)

        return x

    def commit_clean_chunk(
        self,
        session: StreamSession,
        runner: ExecutionRunner,
        clean_latent: torch.Tensor,
    ) -> bool:
        """Run Phase B clean KV commit pass (after VAE submit for overlap)."""
        chunk_frames = int(clean_latent.shape[2])
        kv = session.state_pool.self_attn
        b = kv.batch_size
        device = kv.slab.device

        meta = runner.get_step_meta(batch_size=b, active_frames=chunk_frames)
        kv.prepare_commit_meta(meta, chunk_frames, skip_head=True)
        t_ctx = torch.full(
            (b, chunk_frames), float(self.config.context_noise), dtype=torch.float32, device=device
        )
        runner.commit_step(clean_latent, t_ctx, session, meta)
        rewound = kv.advance_after_commit(chunk_frames, freqs_t=runner.freqs_t)
        session.record_clean_latent(clean_latent)
        session.chunk_index += 1
        return rewound

    def recache_for_prompt(
        self,
        session: StreamSession,
        runner: ExecutionRunner,
        new_context_embeds: torch.Tensor,
    ) -> int:
        """LongLive ``kv_recache()``: preserve global sink, rebuild rolling KV with new prompt.

        Returns the number of cached latent frames refreshed.
        """
        session.context_embeds = new_context_embeds
        session.state_pool.cross_attn.invalidate()
        kv = session.state_pool.self_attn
        recent = session.recent_clean_latents

        # Write-protect sink slots [0 : sink_tokens]; reset only the rolling region.
        kv.reset(preserve_sink=True)
        refreshed_frames = 0
        device = kv.slab.device
        for clean_chunk in recent:
            f_c = int(clean_chunk.shape[2])
            meta = runner.get_step_meta(batch_size=kv.batch_size, active_frames=f_c)
            kv.prepare_commit_meta(meta, f_c, skip_head=True)
            t_ctx = torch.full(
                (kv.batch_size, f_c),
                float(self.config.context_noise),
                dtype=torch.float32,
                device=device,
            )
            runner.commit_step(clean_chunk.to(device=device, dtype=kv.slab.dtype), t_ctx, session, meta)
            kv.advance_after_commit(f_c, freqs_t=runner.freqs_t)
            refreshed_frames += f_c
        return refreshed_frames
