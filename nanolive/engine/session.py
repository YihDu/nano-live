"""Externalized StreamSession, timestamped ControlQueue, PacingBuffer, and SLO telemetry."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any

import torch

from nanolive.config import PreemptionPolicy, StreamConfig
from nanolive.context import ControlEvent
from nanolive.engine.kv_cache import StreamStatePool


@dataclass
class BufferedChunk:
    """A decoded RGB video chunk queued inside PacingBuffer."""

    frames: torch.Tensor             # [B, 3, T_pix, H, W]
    chunk_index: int
    control_event_id: int
    produced_at_s: float
    action_timestamp_s: float | None = None


@dataclass
class StreamTelemetry:
    """Six-metric streaming SLO accumulator."""

    session_start_s: float = field(default_factory=time.perf_counter)
    ttft_ms: float | None = None
    action_to_frame_ms: list[float] = field(default_factory=list)
    chunk_latencies_ms: list[float] = field(default_factory=list)
    emit_timestamps_s: list[float] = field(default_factory=list)
    total_pixel_frames: int = 0
    dropped_stale_chunks: int = 0

    def record_chunk(self, chunk: BufferedChunk, latency_ms: float, emit_time_s: float) -> None:
        self.chunk_latencies_ms.append(latency_ms)
        self.emit_timestamps_s.append(emit_time_s)
        self.total_pixel_frames += int(chunk.frames.shape[2])
        if self.ttft_ms is None:
            self.ttft_ms = (emit_time_s - self.session_start_s) * 1000.0
        if chunk.action_timestamp_s is not None:
            self.action_to_frame_ms.append((emit_time_s - chunk.action_timestamp_s) * 1000.0)

    def summary(self) -> dict[str, Any]:
        intervals_ms = [
            (self.emit_timestamps_s[i] - self.emit_timestamps_s[i - 1]) * 1000.0
            for i in range(1, len(self.emit_timestamps_s))
        ]
        p50_if = _percentile(intervals_ms, 50.0)
        p99_if = _percentile(intervals_ms, 99.0)
        elapsed_s = (
            self.emit_timestamps_s[-1] - self.session_start_s if self.emit_timestamps_s else 0.0
        )
        return {
            "ttft_ms": self.ttft_ms,
            "steady_fps": (self.total_pixel_frames / elapsed_s) if elapsed_s > 0 else 0.0,
            "p50_chunk_ms": _percentile(self.chunk_latencies_ms, 50.0),
            "p99_chunk_ms": _percentile(self.chunk_latencies_ms, 99.0),
            "p99_jitter_ms": (p99_if - p50_if) if intervals_ms else 0.0,
            "action_to_frame_p50_ms": _percentile(self.action_to_frame_ms, 50.0),
            "action_to_frame_p99_ms": _percentile(self.action_to_frame_ms, 99.0),
            "total_pixel_frames": self.total_pixel_frames,
            "dropped_stale_chunks": self.dropped_stale_chunks,
        }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


class PacingBuffer:
    """Pre-generation frame buffer with interactive preemption policies.

    Buffers decoded chunks to smooth inter-frame jitter while supporting
    ``DROP_STALE`` (flush unplayed frames immediately on new control event to
    minimize Action-to-Frame Latency) or ``SMOOTH_CUT`` (keep at most 1 chunk
    for visual smoothness and drop the rest).
    """

    def __init__(
        self,
        target_fps: float = 24.0,
        policy: PreemptionPolicy = PreemptionPolicy.DROP_STALE,
        max_chunks: int = 4,
    ) -> None:
        self.target_fps = target_fps
        self.policy = policy
        self.max_chunks = max_chunks
        self._queue: deque[BufferedChunk] = deque()

    def push(self, chunk: BufferedChunk) -> None:
        while len(self._queue) >= self.max_chunks:
            self._queue.popleft()
        self._queue.append(chunk)

    def pop(self) -> BufferedChunk | None:
        return self._queue.popleft() if self._queue else None

    def preempt(self) -> int:
        """Apply preemption policy on incoming interactive control; returns dropped count."""
        if not self._queue:
            return 0
        if self.policy == PreemptionPolicy.DROP_STALE:
            dropped = len(self._queue)
            self._queue.clear()
            return dropped
        # SMOOTH_CUT: keep the immediate next chunk in flight, drop deeper stale chunks.
        dropped = max(0, len(self._queue) - 1)
        while len(self._queue) > 1:
            self._queue.pop()
        return dropped

    def __len__(self) -> int:
        return len(self._queue)


class ControlQueue:
    """Latest-wins timestamped control event queue for interactive sessions."""

    def __init__(self) -> None:
        self._pending: deque[ControlEvent] = deque()
        self._next_id: int = 1

    def push(self, event: ControlEvent) -> ControlEvent:
        stamped = ControlEvent(
            prompt=event.prompt,
            context_embeds=event.context_embeds,
            camera_pose=event.camera_pose,
            action=event.action,
            event_id=self._next_id,
            timestamp_s=event.timestamp_s,
        )
        self._next_id += 1
        self._pending.append(stamped)
        return stamped

    def drain_latest(self) -> ControlEvent | None:
        """Consume all queued events and return the newest one (or None)."""
        latest: ControlEvent | None = None
        while self._pending:
            latest = self._pending.popleft()
        return latest

    def __len__(self) -> int:
        return len(self._pending)


class StreamSession:
    """Owns all mutable per-stream state outside stateless ``nn.Module``s."""

    def __init__(
        self,
        session_id: str,
        config: StreamConfig,
        state_pool: StreamStatePool,
        vae_state: Any,
        context_embeds: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> None:
        self.session_id = session_id
        self.config = config
        self.state_pool = state_pool
        self.vae_state = vae_state
        self.context_embeds = context_embeds
        self.generator = generator

        self.control_queue = ControlQueue()
        self.pacing_buffer = PacingBuffer(
            target_fps=config.pacing_fps,
            policy=config.preemption,
        )
        self.telemetry = StreamTelemetry()

        self.chunk_index: int = 0
        self.active_event_id: int = 0
        self.active_camera_pose: torch.Tensor | None = None
        self.active_action: torch.Tensor | None = None
        self._pending_action_ts: float | None = None
        # Keep recent non-sink clean latent chunks for LongLive kv_recache().
        self._recent_clean_latents: deque[torch.Tensor] = deque()
        self._sink_clean_latents: list[torch.Tensor] = []

    def push_control(self, event: ControlEvent) -> ControlEvent:
        """Enqueue a new prompt/camera/action event and preempt stale buffered frames."""
        stamped = self.control_queue.push(event)
        dropped = self.pacing_buffer.preempt()
        self.telemetry.dropped_stale_chunks += dropped
        return stamped

    def record_clean_latent(self, latent_chunk: torch.Tensor) -> None:
        """Retain clean latent chunks needed for mid-stream ``kv_recache()``."""
        sink_target = self.config.sink_frames
        sink_have = sum(int(x.shape[2]) for x in self._sink_clean_latents)
        detached = latent_chunk.detach().clone()
        if sink_have < sink_target:
            self._sink_clean_latents.append(detached)
            return
        self._recent_clean_latents.append(detached)
        while sum(int(x.shape[2]) for x in self._recent_clean_latents) > self.config.window_frames:
            self._recent_clean_latents.popleft()

    @property
    def recent_clean_latents(self) -> list[torch.Tensor]:
        return list(self._recent_clean_latents)

    def fork(self, new_session_id: str) -> StreamSession:
        """Fork full session state (KV slab, CrossAttn, VAE feat_cache, recent latents)."""
        forked = StreamSession(
            session_id=new_session_id,
            config=self.config,
            state_pool=self.state_pool.clone(),
            vae_state=self.vae_state.clone() if self.vae_state is not None else None,
            context_embeds=self.context_embeds.clone(),
            generator=None,
        )
        forked.chunk_index = self.chunk_index
        forked.active_event_id = self.active_event_id
        forked.active_camera_pose = (
            self.active_camera_pose.clone() if self.active_camera_pose is not None else None
        )
        forked.active_action = self.active_action.clone() if self.active_action is not None else None
        forked._sink_clean_latents = [x.clone() for x in self._sink_clean_latents]
        forked._recent_clean_latents = deque(x.clone() for x in self._recent_clean_latents)
        return forked
