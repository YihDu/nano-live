"""Stateless, from-scratch CausalWanDiT (Wan2.1-1.3B & Wan2.2-5B unified)."""

from __future__ import annotations

import math
from typing import Protocol

import torch
import torch.nn as nn

from nanolive.config import RoPEPolicy, WanConfig
from nanolive.context import StepMeta
from nanolive.engine.kv_cache import CrossAttnLayerCache, RollingKVLayerCache, StreamStatePool
from nanolive.layers.attention import (
    CachedCrossAttention,
    CausalSelfAttention,
    WanLayerNorm,
    precompute_wan_rope_freqs,
)


def sinusoidal_embedding_1d(dim: int, positions: torch.Tensor) -> torch.Tensor:
    """Official Wan FP64 sinusoidal timestep embedding.

    Args:
        dim: Embedding dimension (must be even).
        positions: ``[N]`` 1-D timestep tensor.
    Returns:
        ``[N, dim]`` float32 tensor.
    """
    assert dim % 2 == 0
    half = dim // 2
    pos = positions.to(torch.float64)
    freqs = torch.pow(10000.0, -torch.arange(half, dtype=torch.float64, device=pos.device) / half)
    angles = torch.outer(pos, freqs)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1).float()


class ConditionAdapter(Protocol):
    """Optional zero-overhead hook protocol for interactive world-model plugins."""

    def on_post_patchify(
        self,
        x: torch.Tensor,
        camera_pose: torch.Tensor | None,
        action: torch.Tensor | None,
        num_frames: int = 1,
    ) -> torch.Tensor: ...

    def on_block_post(
        self,
        layer_idx: int,
        x: torch.Tensor,
        state_pool: StreamStatePool | None,
        camera_pose: torch.Tensor | None,
        action: torch.Tensor | None,
    ) -> torch.Tensor: ...


class CausalWanBlock(nn.Module):
    """Single Wan DiT transformer block with 6-way per-frame AdaLN modulation."""

    def __init__(self, cfg: WanConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.norm1 = WanLayerNorm(cfg.dim, eps=cfg.eps)
        self.self_attn = CausalSelfAttention(cfg.dim, cfg.num_heads, cfg.qk_norm, cfg.eps)
        self.norm3: nn.Module = (
            WanLayerNorm(cfg.dim, eps=cfg.eps, elementwise_affine=True)
            if cfg.cross_attn_norm
            else nn.Identity()
        )
        self.cross_attn = CachedCrossAttention(cfg.dim, cfg.num_heads, cfg.qk_norm, cfg.eps)
        self.norm2 = WanLayerNorm(cfg.dim, eps=cfg.eps)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.dim, cfg.ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(cfg.ffn_dim, cfg.dim),
        )
        # Kept in FP32 by ensure_fp32_sensitive_params()
        self.modulation = nn.Parameter(torch.randn(1, 6, cfg.dim) / (cfg.dim**0.5))

    def forward(
        self,
        x: torch.Tensor,
        e0_frames: torch.Tensor,
        freqs_thw: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        context: torch.Tensor,
        meta: StepMeta,
        kv_layer: RollingKVLayerCache | None = None,
        cross_layer: CrossAttnLayerCache | None = None,
        rope_policy: RoPEPolicy = RoPEPolicy.POST_ROPE_REWIND,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: ``[B, F*S, D]`` token sequence (``S = H_p * W_p``).
            e0_frames: ``[B, F, 6, D]`` FP32 per-frame time projection.
        """
        b, seq_len, d = x.shape
        f = meta.grid_thw[0]
        s = seq_len // f

        # Per-frame 6-way AdaLN in FP32, broadcast across spatial tokens S.
        mod = (self.modulation.float().view(1, 1, 6, d) + e0_frames.float()).unbind(dim=2)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [
            m.unsqueeze(2) for m in mod  # each [B, F, 1, D]
        ]

        h1 = (self.norm1(x).view(b, f, s, d).float() * (1.0 + scale_msa) + shift_msa).to(x.dtype)
        y = self.self_attn(
            h1.reshape(b, seq_len, d),
            freqs_thw=freqs_thw,
            meta=meta,
            kv_layer=kv_layer,
            rope_policy=rope_policy,
        )
        x = (x.view(b, f, s, d).float() + y.view(b, f, s, d).float() * gate_msa).to(x.dtype)
        x = x.reshape(b, seq_len, d)

        x = x + self.cross_attn(self.norm3(x), context, cross_layer=cross_layer)

        h2 = (self.norm2(x).view(b, f, s, d).float() * (1.0 + scale_mlp) + shift_mlp).to(x.dtype)
        y_ffn = self.ffn(h2.reshape(b, seq_len, d))
        x = (x.view(b, f, s, d).float() + y_ffn.view(b, f, s, d).float() * gate_mlp).to(x.dtype)
        return x.reshape(b, seq_len, d)


class WanHead(nn.Module):
    """Final 2-way AdaLN modulation + linear unpatch projection."""

    def __init__(self, cfg: WanConfig) -> None:
        super().__init__()
        self.out_features = math.prod(cfg.patch_size) * cfg.out_dim
        self.norm = WanLayerNorm(cfg.dim, eps=cfg.eps)
        self.head = nn.Linear(cfg.dim, self.out_features)
        self.modulation = nn.Parameter(torch.randn(1, 2, cfg.dim) / (cfg.dim**0.5))

    def forward(self, x: torch.Tensor, e_frames: torch.Tensor, num_frames: int) -> torch.Tensor:
        b, seq_len, d = x.shape
        s = seq_len // num_frames
        shift, scale = (
            self.modulation.float().view(1, 1, 2, d) + e_frames.float().unsqueeze(2)
        ).unbind(dim=2)
        h = (
            self.norm(x).view(b, num_frames, s, d).float() * (1.0 + scale.unsqueeze(2))
            + shift.unsqueeze(2)
        ).to(x.dtype)
        return self.head(h.reshape(b, seq_len, d))


class CausalWanDiT(nn.Module):
    """Stateless Causal Wan DiT supporting 1.3B & 5B, per-frame ``t: [B, F]``, and KV cache."""

    def __init__(
        self,
        config: WanConfig,
        condition_adapter: ConditionAdapter | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.condition_adapter = condition_adapter

        self.patch_embedding = nn.Conv3d(
            config.in_dim, config.dim, kernel_size=config.patch_size, stride=config.patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(config.text_dim, config.dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.dim, config.dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(config.freq_dim, config.dim),
            nn.SiLU(),
            nn.Linear(config.dim, config.dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(config.dim, config.dim * 6))
        self.blocks = nn.ModuleList([CausalWanBlock(config) for _ in range(config.num_layers)])
        self.head = WanHead(config)

        # Keep complex128 RoPE tables out of nn.Module.to(dtype) casts.
        ft, fh, fw = precompute_wan_rope_freqs(
            config.rope_max_seq_len, config.head_dim, config.rope_theta
        )
        self._freqs_t: torch.Tensor = ft
        self._freqs_h: torch.Tensor = fh
        self._freqs_w: torch.Tensor = fw

    @property
    def freqs_t(self) -> torch.Tensor:
        return self._freqs_t

    def _freqs_on(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._freqs_t.device != device:
            self._freqs_t = self._freqs_t.to(device)
            self._freqs_h = self._freqs_h.to(device)
            self._freqs_w = self._freqs_w.to(device)
        return self._freqs_t, self._freqs_h, self._freqs_w

    def ensure_fp32_sensitive_params(self) -> None:
        """Enforce FP32 precision on timestep embedder, time projection, and AdaLN tables."""
        self.time_embedding.float()
        self.time_projection.float()
        for blk in self.blocks:
            blk.modulation.data = blk.modulation.data.float()
        self.head.modulation.data = self.head.modulation.data.float()

    def _unpatchify(self, x: torch.Tensor, grid_thw: tuple[int, int, int]) -> torch.Tensor:
        b = x.shape[0]
        f, h_p, w_p = grid_thw
        pt, ph, pw = self.config.patch_size
        c_out = self.config.out_dim
        x = x.view(b, f, h_p, w_p, pt, ph, pw, c_out)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        return x.reshape(b, c_out, f * pt, h_p * ph, w_p * pw)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        meta: StepMeta,
        state_pool: StreamStatePool | None = None,
        rope_policy: RoPEPolicy = RoPEPolicy.POST_ROPE_REWIND,
        camera_pose: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run one DiT forward pass.

        Args:
            x: ``[B, C_in, F, H_lat, W_lat]`` latent chunk.
            t: ``[B]`` or ``[B, F]`` timesteps in ``[0, 1000]``.
            context: ``[B, L_txt, text_dim]`` text embeddings (or ``[B, L_txt, dim]`` if projected).
            meta: Pre-allocated static ``StepMeta``.
        Returns:
            ``[B, C_out, F, H_lat, W_lat]`` velocity prediction, or ``None`` if ``meta.skip_head``.
        """
        b = x.shape[0]
        x_p = self.patch_embedding(x)  # [B, D, F_p, H_p, W_p]
        f_p, h_p, w_p = int(x_p.shape[2]), int(x_p.shape[3]), int(x_p.shape[4])
        if (f_p, h_p, w_p) != meta.grid_thw:
            raise ValueError(f"Patch grid {(f_p, h_p, w_p)} != meta.grid_thw {meta.grid_thw}")

        tokens = x_p.flatten(2).transpose(1, 2).contiguous()  # [B, L, D]
        if self.condition_adapter is not None and (camera_pose is not None or action is not None):
            tokens = self.condition_adapter.on_post_patchify(
                tokens, camera_pose, action, num_frames=f_p
            )

        # Per-frame timestep embedding in FP32
        t_2d = t.unsqueeze(1).expand(b, f_p) if t.ndim == 1 else t
        if t_2d.shape != (b, f_p):
            raise ValueError(f"Expected t shape {(b, f_p)}, got {tuple(t_2d.shape)}")
        t_emb = sinusoidal_embedding_1d(self.config.freq_dim, t_2d.reshape(-1))
        e_frames = self.time_embedding(t_emb).view(b, f_p, self.config.dim)
        e0_frames = self.time_projection(e_frames).view(b, f_p, 6, self.config.dim)

        # Skip text_embedding projection when CrossAttnCache is already populated.
        need_ctx = (
            state_pool is None
            or not state_pool.cross_attn.layers[0].is_init
        )
        ctx = self.text_embedding(context) if need_ctx else context

        freqs_thw = self._freqs_on(tokens.device)
        for layer_idx, blk in enumerate(self.blocks):
            kv_layer = state_pool.self_attn.layers[layer_idx] if state_pool is not None else None
            cross_layer = state_pool.cross_attn.layers[layer_idx] if state_pool is not None else None
            tokens = blk(
                tokens,
                e0_frames=e0_frames,
                freqs_thw=freqs_thw,
                context=ctx,
                meta=meta,
                kv_layer=kv_layer,
                cross_layer=cross_layer,
                rope_policy=rope_policy,
            )
            if self.condition_adapter is not None and (camera_pose is not None or action is not None):
                tokens = self.condition_adapter.on_block_post(
                    layer_idx, tokens, state_pool, camera_pose, action
                )

        if meta.skip_head:
            return None

        out_tokens = self.head(tokens, e_frames, num_frames=f_p)
        return self._unpatchify(out_tokens, meta.grid_thw)
