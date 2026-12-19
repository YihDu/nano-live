"""Norms, 3D Wan RoPE, CUDA-Graph-safe rolling self-attention, and cached cross-attention."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from nanolive.config import RoPEPolicy
from nanolive.context import StepMeta
from nanolive.layers.kernels import scatter_kv_chunk
from nanolive.layers.linear import PackedQKVLinear

if TYPE_CHECKING:
    from nanolive.engine.kv_cache import CrossAttnLayerCache, RollingKVLayerCache

try:
    from flash_attn import flash_attn_with_kvcache as _flash_attn_with_kvcache
except ImportError:  # pragma: no cover
    _flash_attn_with_kvcache = None


class WanRMSNorm(nn.Module):
    """RMSNorm computing variance in FP32 and preserving input dtype (supports TP shards)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.full_dim = dim
        self.tp_size = 1
        self.tp_group: Any = None
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        if self.tp_size > 1:
            sq = x_f32.pow(2).sum(dim=-1, keepdim=True)
            dist.all_reduce(sq, group=self.tp_group)
            mean_sq = sq / self.full_dim
        else:
            mean_sq = x_f32.pow(2).mean(dim=-1, keepdim=True)
        return (x_f32 * torch.rsqrt(mean_sq + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class WanLayerNorm(nn.LayerNorm):
    """LayerNorm computing statistics in FP32 and casting back to input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = False) -> None:
        super().__init__(dim, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).to(x.dtype)


def _rope_1d_freqs(max_seq_len: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
    assert dim % 2 == 0
    inv_freq = 1.0 / torch.pow(
        theta, torch.arange(0, dim, 2, dtype=torch.float64, device="cpu") / dim
    )
    angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float64, device="cpu"), inv_freq)
    return torch.polar(torch.ones_like(angles), angles)


def precompute_wan_rope_freqs(
    max_seq_len: int, head_dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return factorized ``(freqs_t, freqs_h, freqs_w)`` complex128 tables."""
    c = head_dim // 2
    c_hw = c // 3
    c_t = c - 2 * c_hw
    return (
        _rope_1d_freqs(max_seq_len, c_t * 2, theta),
        _rope_1d_freqs(max_seq_len, c_hw * 2, theta),
        _rope_1d_freqs(max_seq_len, c_hw * 2, theta),
    )


def apply_wan_rope_3d(
    x: torch.Tensor,
    grid_thw: tuple[int, int, int],
    freqs_thw: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    frame_indices: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync 3D Wan RoPE supporting arbitrary per-batch ``frame_indices``."""
    b, seq_len, n_heads, head_dim = x.shape
    f, h_p, w_p = grid_thw
    if seq_len != f * h_p * w_p:
        raise ValueError(f"RoPE seq_len={seq_len} != F*H*W={f * h_p * w_p}")

    freqs_t, freqs_h, freqs_w = freqs_thw
    ft = freqs_t[frame_indices].view(b, f, 1, 1, -1).expand(b, f, h_p, w_p, -1)
    fh = freqs_h[:h_p].view(1, 1, h_p, 1, -1).expand(b, f, h_p, w_p, -1)
    fw = freqs_w[:w_p].view(1, 1, 1, w_p, -1).expand(b, f, h_p, w_p, -1)
    freqs = torch.cat([ft, fh, fw], dim=-1).reshape(b, seq_len, 1, head_dim // 2)

    x_complex = torch.view_as_complex(x.to(torch.float64).reshape(b, seq_len, n_heads, head_dim // 2, 2))
    out = torch.view_as_real(x_complex * freqs).flatten(-2)
    return out.to(x.dtype)


def _sdpa_static_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    meta: StepMeta,
    use_kv_mask: bool,
) -> torch.Tensor:
    """CUDA-Graph-safe SDPA over full static ``k, v: [B, L_buf, H, D]`` using GPU masks."""
    q_t = q.transpose(1, 2)  # [B, H, L_q, D]
    k_t = k.transpose(1, 2)  # [B, H, L_buf, D]
    v_t = v.transpose(1, 2)

    l_q = q.shape[1]
    l_buf = k.shape[1]
    k_pos = torch.arange(l_buf, dtype=torch.int32, device=q.device)  # [L_buf]

    attn_mask: torch.Tensor | None = None
    if use_kv_mask:
        # Static-shape GPU boolean mask: [B, 1, 1, L_buf] (never slices by Python int).
        valid_mask = k_pos.unsqueeze(0) < meta.attn_seqlens.unsqueeze(1)  # [B, L_buf]
        attn_mask = valid_mask[:, None, None, :]

    if meta.num_active_chunks > 1:
        c_tok = meta.chunk_tokens
        q_chunk = torch.arange(l_q, dtype=torch.int32, device=q.device) // c_tok  # [L_q]
        active_start = meta.write_offset.unsqueeze(1) if use_kv_mask else 0
        k_rel = k_pos.unsqueeze(0) - active_start  # [B, L_buf]
        in_active = (k_rel >= 0) & (k_rel < l_q)
        k_chunk = torch.where(in_active, k_rel // c_tok, -1)  # [B, L_buf]
        causal_mask = (k_chunk.unsqueeze(1) <= q_chunk.view(1, l_q, 1)).unsqueeze(1)  # [B, 1, L_q, L_buf]
        attn_mask = causal_mask if attn_mask is None else (attn_mask & causal_mask)

    out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask)
    return out.transpose(1, 2).contiguous()


class CausalSelfAttention(nn.Module):
    """Stateless Wan causal self-attention with PackedQKV and static-shape KV masking."""

    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.tp_size = 1
        self.tp_group: Any = None
        self.qkv = PackedQKVLinear(dim, bias=True)
        self.o: nn.Module = nn.Linear(dim, dim, bias=True)
        self.norm_q: nn.Module = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k: nn.Module = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self, x: torch.Tensor, freqs_thw: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        meta: StepMeta, kv_layer: RollingKVLayerCache | None = None,
        rope_policy: RoPEPolicy = RoPEPolicy.POST_ROPE_REWIND,
    ) -> torch.Tensor:
        b, l_q, _ = x.shape
        q, k, v = self.qkv(x)
        if self.tp_size > 1 and isinstance(self.norm_q, WanRMSNorm) and isinstance(self.norm_k, WanRMSNorm):
            qf, kf = q.float(), k.float()
            sq = torch.stack([qf.pow(2).sum(dim=-1), kf.pow(2).sum(dim=-1)], dim=-1)
            dist.all_reduce(sq, group=self.tp_group)
            q = (qf * torch.rsqrt(sq[..., 0:1] / self.norm_q.full_dim + self.norm_q.eps)).to(q.dtype) * self.norm_q.weight.to(q.dtype)
            k = (kf * torch.rsqrt(sq[..., 1:2] / self.norm_k.full_dim + self.norm_k.eps)).to(k.dtype) * self.norm_k.weight.to(k.dtype)
        else:
            q, k = self.norm_q(q), self.norm_k(k)
        q = q.view(b, l_q, self.num_heads, self.head_dim)
        k = k.view(b, l_q, self.num_heads, self.head_dim)
        v = v.view(b, l_q, self.num_heads, self.head_dim)

        if kv_layer is None:
            q_rot = apply_wan_rope_3d(q, meta.grid_thw, freqs_thw, meta.frame_indices)
            k_rot = apply_wan_rope_3d(k, meta.grid_thw, freqs_thw, meta.frame_indices)
            out = _sdpa_static_attention(q_rot, k_rot, v, meta, use_kv_mask=False)
            return self.o(out.reshape(b, l_q, self.dim))

        if rope_policy == RoPEPolicy.PRE_ROPE_RELATIVISTIC:
            if meta.write_kv:
                scatter_kv_chunk(kv_layer.kv_buf, k, v, meta.write_offset)
            # Rotate full static buffer using GPU slot_rel_frames (zero Python length slicing).
            f_total = kv_layer.slot_rel_frames.shape[1]
            k_all = apply_wan_rope_3d(
                kv_layer.kv_buf[0],
                (f_total, meta.grid_thw[1], meta.grid_thw[2]),
                freqs_thw,
                kv_layer.slot_rel_frames,
            )
            q_rot = apply_wan_rope_3d(q, meta.grid_thw, freqs_thw, meta.frame_indices)
            out = _sdpa_static_attention(q_rot, k_all, kv_layer.kv_buf[1], meta, use_kv_mask=True)
            return self.o(out.reshape(b, l_q, self.dim))

        q_rot = apply_wan_rope_3d(q, meta.grid_thw, freqs_thw, meta.frame_indices)
        k_rot = apply_wan_rope_3d(k, meta.grid_thw, freqs_thw, meta.frame_indices)
        if meta.write_kv:
            scatter_kv_chunk(kv_layer.kv_buf, k_rot, v, meta.write_offset)

        use_fa = (
            _flash_attn_with_kvcache is not None
            and q_rot.is_cuda
            and q_rot.dtype in (torch.float16, torch.bfloat16)
            and meta.num_active_chunks == 1
        )
        if use_fa:
            out = _flash_attn_with_kvcache(
                q_rot,
                kv_layer.kv_buf[0],
                kv_layer.kv_buf[1],
                cache_seqlens=meta.attn_seqlens,
                causal=False,
            )
        else:
            out = _sdpa_static_attention(
                q_rot, kv_layer.kv_buf[0], kv_layer.kv_buf[1], meta, use_kv_mask=True
            )
        return self.o(out.reshape(b, l_q, self.dim))


class CachedCrossAttention(nn.Module):
    """Stateless Wan cross-attention reusing static per-session text K/V caches."""

    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.o = nn.Linear(dim, dim, bias=True)
        self.norm_q: nn.Module = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k: nn.Module = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        cross_layer: CrossAttnLayerCache | None = None,
    ) -> torch.Tensor:
        b, l_q, _ = x.shape
        q = self.norm_q(self.q(x)).view(b, l_q, self.num_heads, self.head_dim)

        if cross_layer is not None:
            if not cross_layer.is_init:
                k = self.norm_k(self.k(context)).view(b, -1, self.num_heads, self.head_dim)
                v = self.v(context).view(b, -1, self.num_heads, self.head_dim)
                cross_layer.k.copy_(k)
                cross_layer.v.copy_(v)
                cross_layer.is_init = True
            k, v = cross_layer.k, cross_layer.v
        else:
            k = self.norm_k(self.k(context)).view(b, -1, self.num_heads, self.head_dim)
            v = self.v(context).view(b, -1, self.num_heads, self.head_dim)

        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.o(out.transpose(1, 2).contiguous().reshape(b, l_q, self.dim))
