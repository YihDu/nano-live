"""Static execution metadata (StepMeta) and interactive ControlEvent contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import torch


@dataclass
class StepMeta:
    """Pre-allocated static control tensors passed into DiT / attention layers.

    All dynamic per-step integers live in fixed-address GPU/CPU tensors so
    CUDA Graphs never bake Python slice lengths or host-side control flow.
    """

    write_offset: torch.Tensor          # [B] int32 — token offset where KV chunk writes
    attn_seqlens: torch.Tensor          # [B] int32 — valid KV length for attention
    valid_hist_gpu: torch.Tensor        # [B] int32 — valid historical KV tokens (for M>1 mask)
    frame_indices: torch.Tensor         # [B, F] int64 — logical frame indices for RoPE
    grid_thw: tuple[int, int, int]      # (F_active, H_p, W_p)
    valid_hist_tokens: int = 0          # CPU mirror for state inspection only
    is_commit: bool = False             # True during clean t=context_noise commit pass
    skip_head: bool = False             # True to skip final Head projection on commit
    write_kv: bool = True               # False for read-only non-caching inspection
    num_active_chunks: int = 1          # M=1 (Block-Causal) or M>1 (Rolling-FIFO)
    chunk_tokens: int = 0               # Tokens per single chunk (for M>1 block mask)

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        active_frames: int,
        grid_hw: tuple[int, int],
        device: torch.device | str,
        num_active_chunks: int = 1,
    ) -> StepMeta:
        h_p, w_p = grid_hw
        chunk_frames = active_frames // num_active_chunks
        return cls(
            write_offset=torch.zeros(batch_size, dtype=torch.int32, device=device),
            attn_seqlens=torch.zeros(batch_size, dtype=torch.int32, device=device),
            valid_hist_gpu=torch.zeros(batch_size, dtype=torch.int32, device=device),
            frame_indices=torch.zeros((batch_size, active_frames), dtype=torch.long, device=device),
            grid_thw=(active_frames, h_p, w_p),
            chunk_tokens=chunk_frames * h_p * w_p,
            num_active_chunks=num_active_chunks,
        )

    def update_(
        self,
        *,
        write_offset: int,
        attn_seqlens: int,
        start_frame: int,
        valid_hist_tokens: int,
        is_commit: bool,
        skip_head: bool = False,
        write_kv: bool = True,
        frame_indices: torch.Tensor | None = None,
    ) -> StepMeta:
        """Update static control buffers in-place (non-blocking, zero realloc)."""
        self.write_offset.fill_(write_offset)
        self.attn_seqlens.fill_(attn_seqlens)
        self.valid_hist_gpu.fill_(valid_hist_tokens)
        if frame_indices is not None:
            self.frame_indices.copy_(frame_indices, non_blocking=True)
        else:
            f = self.grid_thw[0]
            idx = torch.arange(start_frame, start_frame + f, dtype=torch.long, device=self.frame_indices.device)
            self.frame_indices.copy_(idx.unsqueeze(0).expand_as(self.frame_indices), non_blocking=True)
        self.valid_hist_tokens = valid_hist_tokens
        self.is_commit = is_commit
        self.skip_head = skip_head
        self.write_kv = write_kv
        return self


@dataclass(frozen=True)
class ControlEvent:
    """Timestamped mid-stream interactive control input.

    Absent modalities MUST remain ``None`` (never synthesize fake identity
    cameras or zero action tensors when a signal is not provided).
    """

    prompt: str | None = None
    context_embeds: torch.Tensor | None = None
    camera_pose: torch.Tensor | None = None
    action: torch.Tensor | None = None
    event_id: int = 0
    timestamp_s: float = field(default_factory=time.perf_counter)

    @property
    def has_prompt_change(self) -> bool:
        return self.prompt is not None or self.context_embeds is not None
