"""Stateless TAEHV / TAEW22 compatible TinyStreamingVAEDecoder with external VAEStreamState."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanolive.config import VAEConfig
from nanolive.models.stream_vae import VAEStreamState


def _conv2d(n_in: int, n_out: int, bias: bool = True) -> nn.Conv2d:
    return nn.Conv2d(n_in, n_out, 3, padding=1, bias=bias)


class _Clamp(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / 3.0) * 3.0


class _MemBlock(nn.Module):
    """Exact madebyollin/taehv 1-frame causal residual block (stateless)."""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            _conv2d(n_in * 2, n_out),
            nn.ReLU(inplace=True),
            _conv2d(n_out, n_out),
            nn.ReLU(inplace=True),
            _conv2d(n_out, n_out),
        )
        self.skip: nn.Module = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(torch.cat([x, past], dim=1)) + self.skip(x))


class _TGrow(nn.Module):
    """Exact madebyollin/taehv temporal 1x1 upsample conv."""

    def __init__(self, n_f: int, stride: int) -> None:
        super().__init__()
        self.stride = int(stride)
        self.conv = nn.Conv2d(n_f, n_f * self.stride, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        return self.conv(x.reshape(b * t, c, h, w)).reshape(b, t * self.stride, c, h, w)


class TinyStreamingVAEDecoder(nn.Module):
    """Stateless causal TAEHV / TAEW22 decoder compatible with public ``taew2_1`` / ``taew2_2``.

    Stores all 9 ``_MemBlock`` trailing-frame caches inside external ``VAEStreamState``
    (zero mutable attributes on ``self``), matches Wan's ``1 + 4*(F-1)`` temporal output
    contract via ``frames_to_trim=3`` on chunk 0, and maps ``[0, 1] -> [-1, 1]``.
    """

    def __init__(
        self,
        config: VAEConfig,
        decoder_channels: tuple[int, int, int] = (256, 128, 64),
        temporal_strides: tuple[int, int, int] = (1, 2, 2),
    ) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.pixel_patch_size
        self.frames_to_trim = config.temporal_downsample - 1  # 3 -> 4*T - 3 == 1 + 4*(T-1)
        c0, c1, c2 = decoder_channels
        s0, s1, s2 = temporal_strides

        # Support spatial_downsample == 4 (tiny_for_test wan21) via 2 upsample stages vs 3 for 8/16.
        spatial_factor = config.spatial_downsample // config.pixel_patch_size
        up0: nn.Module = nn.Upsample(scale_factor=2) if spatial_factor >= 8 else nn.Identity()

        self.decoder = nn.Sequential(
            _Clamp(),
            _conv2d(config.z_dim, c0),
            nn.ReLU(inplace=True),
            _MemBlock(c0, c0), _MemBlock(c0, c0), _MemBlock(c0, c0),
            up0,
            _TGrow(c0, s0),
            _conv2d(c0, c1, bias=False),
            _MemBlock(c1, c1), _MemBlock(c1, c1), _MemBlock(c1, c1),
            nn.Upsample(scale_factor=2),
            _TGrow(c1, s1),
            _conv2d(c1, c2, bias=False),
            _MemBlock(c2, c2), _MemBlock(c2, c2), _MemBlock(c2, c2),
            nn.Upsample(scale_factor=2),
            _TGrow(c2, s2),
            _conv2d(c2, c2, bias=False),
            nn.ReLU(inplace=True),
            _conv2d(c2, config.out_channels),
        )
        self.num_cache_slots = sum(1 for m in self.decoder if isinstance(m, _MemBlock))

    def decode_chunk(self, z_chunk: torch.Tensor, state: VAEStreamState) -> torch.Tensor:
        """Stream-decode ``z_chunk: [B, z_dim, F, H, W]`` -> ``[B, 3, T_pix, H_px, W_px]`` in ``[-1, 1]``."""
        if z_chunk.ndim != 5:
            raise ValueError(f"Expected 5D latent [B, C, F, H, W], got {tuple(z_chunk.shape)}")
        first_chunk = state.decoded_latent_frames == 0
        x = z_chunk.permute(0, 2, 1, 3, 4).contiguous()  # [B, T, C, H, W]
        slot = 0

        for layer in self.decoder:
            if isinstance(layer, _MemBlock):
                b, t, c, h, w = x.shape
                prev = state.feat_cache[slot]
                if isinstance(prev, torch.Tensor):
                    prev0 = prev.to(device=x.device, dtype=x.dtype)
                else:
                    prev0 = torch.zeros((b, 1, c, h, w), device=x.device, dtype=x.dtype)
                pasts = torch.cat([prev0, x[:, :-1]], dim=1) if t > 1 else prev0
                state.feat_cache[slot] = x[:, -1:].detach().clone()
                slot += 1
                x = layer(
                    x.reshape(b * t, c, h, w),
                    pasts.reshape(b * t, c, h, w),
                ).reshape(b, t, c, h, w)
            elif isinstance(layer, _TGrow):
                x = layer(x)
            else:
                b, t, c, h, w = x.shape
                y = layer(x.reshape(b * t, c, h, w))
                x = y.reshape(b, t, y.shape[1], y.shape[2], y.shape[3])

        if first_chunk and self.frames_to_trim > 0:
            x = x[:, self.frames_to_trim :]
        b, t_out, c_out, h_o, w_o = x.shape
        if self.patch_size > 1:
            x = F.pixel_shuffle(x.reshape(b * t_out, c_out, h_o, w_o), self.patch_size).reshape(
                b, t_out, 3, h_o * self.patch_size, w_o * self.patch_size
            )
        state.decoded_latent_frames += int(z_chunk.shape[2])
        # TAEHV outputs in [0, 1]; convert to [-1, 1] to match Wan Causal 3D VAE contract.
        return (x.clamp(0.0, 1.0) * 2.0 - 1.0).permute(0, 2, 1, 3, 4).contiguous()

    def decode_full(self, z_full: torch.Tensor) -> torch.Tensor:
        return self.decode_chunk(z_full, VAEStreamState.create(self.num_cache_slots))
