"""Norms, 3D Wan RoPE, causal rolling self-attention, and cached cross-attention."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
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
    """RMSNorm computing variance in FP32 and preserving input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight.to(x.dtype)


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
    """Return factorized ``(freqs_t, freqs_h, freqs_w)`` complex128 tables.

    Channel split matches official Wan: ``c = head_dim // 2``,
    ``c_h = c_w = c // 3``, ``c_t = c - 2 * (c // 3)``.
    """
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
    """Zero-sync 3D Wan RoPE supporting arbitrary per-batch ``frame_indices``.

    Args:
        x: ``[B, L, H, D]`` where ``L == F * H_p * W_p``.
        grid_thw: ``(F, H_p, W_p)``.
        freqs_thw: ``(freqs_t, freqs_h, freqs_w)`` complex128 tables on ``x.device``.
        frame_indices: ``[B, F]`` int64 logical frame indices (no host sync).
    """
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


def _sdpa_chunk_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    meta: StepMeta,
) -> torch.Tensor:
    """Exact SDPA attention over ``[B, L_q, H, D]`` and ``[B, L_kv, H, D]``."""
    q_t = q.transpose(1, 2)  # [B, H, L_q, D]
    k_t = k.transpose(1, 2)  # [B, H, L_kv, D]
    v_t = v.transpose(1, 2)

    attn_mask: torch.Tensor | None = None
    if meta.num_active_chunks > 1:
        # Block-causal mask across M in-flight chunks (Rolling-FIFO).
        l_q = q.shape[1]
        l_kv = k.shape[1]
        c_tok = meta.chunk_tokens
        hist = l_kv - l_q
        q_chunk = torch.arange(l_q, device=q.device) // c_tok  # [L_q]
        k_pos = torch.arange(l_kv, device=q.device)
        k_chunk = torch.where(k_pos < hist, -1, (k_pos - hist) // c_tok)  # [L_kv]
        attn_mask = (k_chunk.unsqueeze(0) <= q_chunk.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

    out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask)
    return out.transpose(1, 2).contiguous()


class CausalSelfAttention(nn.Module):
    """Stateless Wan causal self-attention with PackedQKV and external KV cache."""

    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = PackedQKVLinear(dim, bias=True)
        self.o = nn.Linear(dim, dim, bias=True)
        self.norm_q: nn.Module = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k: nn.Module = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        freqs_thw: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        meta: StepMeta,
        kv_layer: RollingKVLayerCache | None = None,
        rope_policy: RoPEPolicy = RoPEPolicy.POST_ROPE_REWIND,
    ) -> torch.Tensor:
        b, l_q, _ = x.shape
        q, k, v = self.qkv(x)
        q = self.norm_q(q).view(b, l_q, self.num_heads, self.head_dim)
        k = self.norm_k(k).view(b, l_q, self.num_heads, self.head_dim)
        v = v.view(b, l_q, self.num_heads, self.head_dim)

        if kv_layer is None:
            q_rot = apply_wan_rope_3d(q, meta.grid_thw, freqs_thw, meta.frame_indices)
            k_rot = apply_wan_rope_3d(k, meta.grid_thw, freqs_thw, meta.frame_indices)
            out = _sdpa_chunk_attention(q_rot, k_rot, v, meta)
            return self.o(out.reshape(b, l_q, self.dim))

        if rope_policy == RoPEPolicy.PRE_ROPE_RELATIVISTIC:
            if meta.write_kv:
                scatter_kv_chunk(kv_layer.kv_buf, k, v, meta.write_offset)
            valid_len = meta.attn_len_int
            k_all_raw = kv_layer.kv_buf[0, :, :valid_len]
            v_all = kv_layer.kv_buf[1, :, :valid_len]
            f_valid = valid_len // (meta.grid_thw[1] * meta.grid_thw[2])
            rel_idx = kv_layer.slot_rel_frames[:, :f_valid]
            k_all = apply_wan_rope_3d(k_all_raw, (f_valid, meta.grid_thw[1], meta.grid_thw[2]), freqs_thw, rel_idx)
            q_rot = apply_wan_rope_3d(q, meta.grid_thw, freqs_thw, meta.frame_indices)
            out = _sdpa_chunk_attention(q_rot, k_all, v_all, meta)
            return self.o(out.reshape(b, l_q, self.dim))

        # POST_ROPE_REWIND or MONOTONIC_ABSOLUTE: rotate Q/K before zero-copy scatter.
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
            valid_len = meta.attn_len_int
            out = _sdpa_chunk_attention(
                q_rot,
                kv_layer.kv_buf[0, :, :valid_len],
                kv_layer.kv_buf[1, :, :valid_len],
                meta,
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
