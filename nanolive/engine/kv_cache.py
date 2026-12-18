"""Static zero-copy Rolling KV Arena, Cross-Attn Cache, and multi-bank StreamStatePool."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from nanolive.config import RoPEPolicy
from nanolive.context import StepMeta
from nanolive.layers.kernels import rope_rewind_temporal_


@dataclass
class RollingKVLayerCache:
    """Single-layer view into the static rolling KV slab."""

    kv_buf: torch.Tensor            # [2, B, total_slots, H, D]
    slot_rel_frames: torch.Tensor   # [B, total_frames] int64 (for PRE_ROPE_RELATIVISTIC)


@dataclass
class CrossAttnLayerCache:
    """Single-layer static K/V cache for text cross-attention."""

    k: torch.Tensor     # [B, L_txt, H, D]
    v: torch.Tensor     # [B, L_txt, H, D]
    is_init: bool = False


class CrossAttnCache:
    """Per-session cross-attention cache across all DiT layers."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        text_len: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.layers = [
            CrossAttnLayerCache(
                k=torch.zeros((batch_size, text_len, num_heads, head_dim), dtype=dtype, device=device),
                v=torch.zeros((batch_size, text_len, num_heads, head_dim), dtype=dtype, device=device),
                is_init=False,
            )
            for _ in range(num_layers)
        ]

    def invalidate(self) -> None:
        for layer in self.layers:
            layer.is_init = False

    def clone(self) -> CrossAttnCache:
        c = CrossAttnCache.__new__(CrossAttnCache)
        c.layers = [
            CrossAttnLayerCache(k=l.k.clone(), v=l.v.clone(), is_init=l.is_init)
            for l in self.layers
        ]
        return c


class StaticRollingKVCache:
    """Pre-allocated ``[Sink | Ring | WorkingTail]`` KV arena with zero runtime allocs.

    Physical layout along token axis:
        - ``[0 : sink_tokens]``                   -> permanent anchor sink frames
        - ``[sink_tokens : cap_hist]``            -> circular ring buffer of recent frames
        - ``[cap_hist : cap_hist + tail_tokens]`` -> scratch WorkingTail for read-only denoise
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        sink_frames: int,
        window_frames: int,
        max_active_frames: int,
        tokens_per_frame: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
        rope_policy: RoPEPolicy = RoPEPolicy.POST_ROPE_REWIND,
        rope_refresh_frame: int = 900,
    ) -> None:
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.sink_frames = sink_frames
        self.window_frames = window_frames
        self.max_active_frames = max_active_frames
        self.tokens_per_frame = tokens_per_frame
        self.rope_policy = rope_policy
        self.rope_refresh_frame = rope_refresh_frame

        self.sink_tokens = sink_frames * tokens_per_frame
        self.ring_tokens = window_frames * tokens_per_frame
        self.tail_tokens = max_active_frames * tokens_per_frame
        self.cap_hist = self.sink_tokens + self.ring_tokens
        self.total_slots = self.cap_hist + self.tail_tokens
        self.total_frames = sink_frames + window_frames + max_active_frames

        # Single contiguous slab across layers: [L, 2, B, total_slots, H, D]
        self.slab = torch.zeros(
            (num_layers, 2, batch_size, self.total_slots, num_heads, head_dim),
            dtype=dtype,
            device=device,
        )
        self.slot_rel_frames = torch.zeros(
            (batch_size, self.total_frames), dtype=torch.long, device=device
        )
        self.layers = [
            RollingKVLayerCache(kv_buf=self.slab[i], slot_rel_frames=self.slot_rel_frames)
            for i in range(num_layers)
        ]

        self.valid_hist_tokens: int = 0
        self.ring_head: int = 0
        self.logical_frame: int = 0
        self.rewind_count: int = 0

    @property
    def is_full(self) -> bool:
        return self.valid_hist_tokens >= self.cap_hist

    @property
    def valid_hist_frames(self) -> int:
        return self.valid_hist_tokens // self.tokens_per_frame

    def reset(self, preserve_sink: bool = False) -> None:
        """Reset streaming cursors; optionally preserve permanent sink frames (for kv_recache)."""
        if preserve_sink and self.valid_hist_tokens >= self.sink_tokens:
            self.valid_hist_tokens = self.sink_tokens
            self.ring_head = 0
            self.logical_frame = self.sink_frames
        else:
            self.slab.zero_()
            self.slot_rel_frames.zero_()
            self.valid_hist_tokens = 0
            self.ring_head = 0
            self.logical_frame = 0
            self.rewind_count = 0

    def _update_rel_frame_map(self, write_offset: int, chunk_frames: int, is_commit: bool) -> None:
        """Maintain window-relative frame IDs for PRE_ROPE_RELATIVISTIC without copying KV."""
        if self.rope_policy != RoPEPolicy.PRE_ROPE_RELATIVISTIC:
            return
        dev = self.slot_rel_frames.device
        s_f = self.sink_frames
        w_f = self.window_frames
        write_f = write_offset // self.tokens_per_frame

        rel = torch.zeros(self.total_frames, dtype=torch.long, device=dev)
        if not self.is_full:
            hist_f = self.valid_hist_frames
            if hist_f > 0:
                rel[:hist_f] = torch.arange(hist_f, device=dev)
            rel[write_f : write_f + chunk_frames] = torch.arange(hist_f, hist_f + chunk_frames, device=dev)
        else:
            rel[:s_f] = torch.arange(s_f, device=dev)
            head_f = self.ring_head // self.tokens_per_frame
            if is_commit:
                # Oldest chunk at head_f is being overwritten with the newest clean chunk.
                for age in range(w_f):
                    phys = s_f + ((head_f + chunk_frames + age) % w_f)
                    rel[phys] = s_f + age
            else:
                for age in range(w_f):
                    phys = s_f + ((head_f + age) % w_f)
                    rel[phys] = s_f + age
                rel[write_f : write_f + chunk_frames] = torch.arange(
                    s_f + w_f, s_f + w_f + chunk_frames, device=dev
                )
        self.slot_rel_frames.copy_(rel.unsqueeze(0).expand_as(self.slot_rel_frames))

    def prepare_denoise_meta(self, meta: StepMeta, chunk_frames: int) -> StepMeta:
        """Populate static ``StepMeta`` for read-only denoising (past KV untouched)."""
        chunk_tokens = chunk_frames * self.tokens_per_frame
        if chunk_tokens > self.tail_tokens:
            raise ValueError(f"chunk_tokens ({chunk_tokens}) exceeds tail capacity ({self.tail_tokens})")
        if not self.is_full:
            if self.valid_hist_tokens + chunk_tokens > self.cap_hist:
                raise ValueError(
                    f"Misaligned ramp-up commit: valid_hist ({self.valid_hist_tokens}) + "
                    f"chunk ({chunk_tokens}) > cap_hist ({self.cap_hist})"
                )
            write_offset = self.valid_hist_tokens
            attn_seqlens = self.valid_hist_tokens + chunk_tokens
        else:
            write_offset = self.cap_hist
            attn_seqlens = self.cap_hist + chunk_tokens

        self._update_rel_frame_map(write_offset, chunk_frames, is_commit=False)
        start_f = (
            self.valid_hist_frames
            if self.rope_policy == RoPEPolicy.PRE_ROPE_RELATIVISTIC
            else self.logical_frame
        )
        return meta.update_(
            write_offset=write_offset,
            attn_seqlens=attn_seqlens,
            start_frame=start_f,
            valid_hist_tokens=self.valid_hist_tokens,
            is_commit=False,
            skip_head=False,
            write_kv=True,
        )

    def prepare_commit_meta(self, meta: StepMeta, chunk_frames: int, skip_head: bool = True) -> StepMeta:
        """Populate static ``StepMeta`` for clean ``t=context_noise`` KV commit pass."""
        chunk_tokens = chunk_frames * self.tokens_per_frame
        if not self.is_full:
            if self.valid_hist_tokens + chunk_tokens > self.cap_hist:
                raise ValueError(
                    f"Misaligned ramp-up commit: valid_hist ({self.valid_hist_tokens}) + "
                    f"chunk ({chunk_tokens}) > cap_hist ({self.cap_hist})"
                )
            write_offset = self.valid_hist_tokens
            attn_seqlens = self.valid_hist_tokens + chunk_tokens
        else:
            write_offset = self.sink_tokens + self.ring_head
            attn_seqlens = self.cap_hist

        self._update_rel_frame_map(write_offset, chunk_frames, is_commit=True)
        if self.rope_policy == RoPEPolicy.PRE_ROPE_RELATIVISTIC:
            start_f = (self.sink_frames + self.window_frames - chunk_frames) if self.is_full else self.valid_hist_frames
        else:
            start_f = self.logical_frame
        return meta.update_(
            write_offset=write_offset,
            attn_seqlens=attn_seqlens,
            start_frame=start_f,
            valid_hist_tokens=self.valid_hist_tokens,
            is_commit=True,
            skip_head=skip_head,
            write_kv=True,
        )

    def advance_after_commit(self, chunk_frames: int, freqs_t: torch.Tensor | None = None) -> bool:
        """Advance ring pointers after commit; triggers O(1) RoPE rewind if needed.

        Returns True if a temporal RoPE rewind was performed on this step.
        """
        chunk_tokens = chunk_frames * self.tokens_per_frame
        if not self.is_full:
            self.valid_hist_tokens = min(self.valid_hist_tokens + chunk_tokens, self.cap_hist)
        else:
            self.ring_head = (self.ring_head + chunk_tokens) % self.ring_tokens
        self.logical_frame += chunk_frames

        if (
            self.rope_policy == RoPEPolicy.POST_ROPE_REWIND
            and self.is_full
            and freqs_t is not None
            and (self.logical_frame + chunk_frames) >= self.rope_refresh_frame
        ):
            target_frame = self.sink_frames + self.window_frames
            delta = self.logical_frame - target_frame
            if delta > 0:
                for layer_idx in range(self.num_layers):
                    rope_rewind_temporal_(
                        self.slab[layer_idx, 0],
                        start_slot=self.sink_tokens,
                        num_slots=self.ring_tokens,
                        delta_frames=delta,
                        freqs_t=freqs_t,
                    )
                self.logical_frame = target_frame
                self.rewind_count += 1
                return True
        return False

    def clone(self) -> StaticRollingKVCache:
        """Deep copy for deterministic session forking."""
        dup = StaticRollingKVCache.__new__(StaticRollingKVCache)
        dup.__dict__.update(self.__dict__)
        dup.slab = self.slab.clone()
        dup.slot_rel_frames = self.slot_rel_frames.clone()
        dup.layers = [
            RollingKVLayerCache(kv_buf=dup.slab[i], slot_rel_frames=dup.slot_rel_frames)
            for i in range(dup.num_layers)
        ]
        return dup


@dataclass
class StreamStatePool:
    """Multi-bank per-session KV state container (self, cross, plus plugin banks)."""

    self_attn: StaticRollingKVCache
    cross_attn: CrossAttnCache
    extra_banks: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> StreamStatePool:
        copied_extra = {
            k: (v.clone() if hasattr(v, "clone") else v) for k, v in self.extra_banks.items()
        }
        return StreamStatePool(
            self_attn=self.self_attn.clone(),
            cross_attn=self.cross_attn.clone(),
            extra_banks=copied_extra,
        )
