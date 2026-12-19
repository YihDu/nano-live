"""Stateless StreamingCausalVAEDecoder (Wan2.1 16-ch & Wan2.2 48-ch) with external VAEStreamState."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanolive.config import VAEConfig

CACHE_T = 2


@dataclass
class VAEStreamState:
    """Externalized temporal conv cache for stateless StreamingCausalVAEDecoder."""

    feat_cache: list[torch.Tensor | str | None]
    decoded_latent_frames: int = 0

    @classmethod
    def create(cls, num_cache_slots: int) -> VAEStreamState:
        return cls(feat_cache=[None] * num_cache_slots, decoded_latent_frames=0)

    def reset(self) -> None:
        self.feat_cache = [None] * len(self.feat_cache)
        self.decoded_latent_frames = 0

    def clone(self) -> VAEStreamState:
        copied: list[torch.Tensor | str | None] = [
            x.clone() if isinstance(x, torch.Tensor) else x for x in self.feat_cache
        ]
        return VAEStreamState(feat_cache=copied, decoded_latent_frames=self.decoded_latent_frames)


class CausalConv3d(nn.Conv3d):
    """Left-padded causal 3D convolution consuming an explicit external temporal cache."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        pt, ph, pw = self.padding
        self._causal_pad = (pw, pw, ph, ph, 2 * pt, 0)
        self.padding = (0, 0, 0)

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        pad = list(self._causal_pad)
        if cache_x is not None and pad[4] > 0:
            x = torch.cat([cache_x.to(device=x.device, dtype=x.dtype), x], dim=2)
            pad[4] -= int(cache_x.shape[2])
        return super().forward(F.pad(x, pad))


class RMSNorm3d(nn.Module):
    """Channel-first RMSNorm matching official Wan VAE."""

    def __init__(self, dim: int, spatial_only: bool = False) -> None:
        super().__init__()
        shape = (dim, 1, 1) if spatial_only else (dim, 1, 1, 1)
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), dim=1).to(x.dtype) * self.scale * self.gamma.to(x.dtype)


class _NearestUpsample2d(nn.Upsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).to(x.dtype)


def _update_conv_cache(
    x: torch.Tensor, feat_cache: list[torch.Tensor | str | None], idx: int
) -> torch.Tensor:
    cache_x = x[:, :, -CACHE_T:, :, :].clone()
    prev = feat_cache[idx]
    if cache_x.shape[2] < CACHE_T and isinstance(prev, torch.Tensor):
        cache_x = torch.cat([prev[:, :, -1:, :, :].to(cache_x.device), cache_x], dim=2)
    return cache_x


class Resample3d(nn.Module):
    """Spatial 2x and optional causal temporal 2x upsampler (Wan2.1 halves channels; Wan2.2 keeps dim)."""

    def __init__(self, dim: int, mode: str, out_dim: int | None = None) -> None:
        super().__init__()
        if mode not in ("upsample2d", "upsample3d"):
            raise ValueError(f"Unsupported decoder resample mode={mode!r}")
        self.dim = dim
        self.out_dim = out_dim if out_dim is not None else dim
        self.mode = mode
        self.resample = nn.Sequential(
            _NearestUpsample2d(scale_factor=(2.0, 2.0), mode="nearest-exact"),
            nn.Conv2d(dim, self.out_dim, 3, padding=1),
        )
        self.time_conv: CausalConv3d | None = (
            CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0)) if mode == "upsample3d" else None
        )

    def forward(
        self, x: torch.Tensor, feat_cache: list[torch.Tensor | str | None], cursor: list[int]
    ) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if self.time_conv is not None:
            idx = cursor[0]
            prev = feat_cache[idx]
            if prev is None:
                feat_cache[idx] = "Rep"
                cursor[0] += 1
            else:
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < CACHE_T:
                    if isinstance(prev, torch.Tensor):
                        cache_x = torch.cat([prev[:, :, -1:, :, :].to(cache_x.device), cache_x], dim=2)
                    elif prev == "Rep":
                        cache_x = torch.cat([torch.zeros_like(cache_x), cache_x], dim=2)
                x = self.time_conv(x) if prev == "Rep" else self.time_conv(x, prev)  # type: ignore[arg-type]
                feat_cache[idx] = cache_x
                cursor[0] += 1
                x = x.reshape(b, 2, c, t, h, w).permute(0, 2, 3, 1, 4, 5).reshape(b, c, t * 2, h, w)

        t_out = x.shape[2]
        x_2d = self.resample(x.permute(0, 2, 1, 3, 4).reshape(b * t_out, c, h, w))
        return (
            x_2d.reshape(b, t_out, x_2d.shape[1], x_2d.shape[2], x_2d.shape[3])
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )


class DupUp3D(nn.Module):
    """Parameter-free spatiotemporal upsample shortcut used in Wan2.2 VAE."""

    def __init__(self, in_ch: int, out_ch: int, factor_t: int, factor_s: int = 2) -> None:
        super().__init__()
        self.out_ch = out_ch
        self.factor_t = factor_t
        self.factor_s = factor_s
        factor = factor_t * factor_s * factor_s
        if (out_ch * factor) % in_ch != 0:
            raise ValueError(f"DupUp3D incompatible channels: {in_ch} -> {out_ch} (factor {factor})")
        self.repeats = (out_ch * factor) // in_ch

    def forward(self, x: torch.Tensor, first_frame: bool) -> torch.Tensor:
        b, _, t, h, w = x.shape
        y = x.repeat_interleave(self.repeats, dim=1)
        y = y.view(b, self.out_ch, self.factor_t, self.factor_s, self.factor_s, t, h, w)
        y = y.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        y = y.view(b, self.out_ch, t * self.factor_t, h * self.factor_s, w * self.factor_s)
        if first_frame and self.factor_t > 1:
            y = y[:, :, self.factor_t - 1 :, :, :]
        return y


class ResidualBlock3d(nn.Module):
    """Causal 3D residual block with two cached CausalConv3d layers."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            RMSNorm3d(in_dim),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMSNorm3d(out_dim),
            nn.SiLU(),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut: nn.Module = (
            CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        )

    def forward(
        self, x: torch.Tensor, feat_cache: list[torch.Tensor | str | None], cursor: list[int]
    ) -> torch.Tensor:
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d):
                idx = cursor[0]
                next_cache = _update_conv_cache(x, feat_cache, idx)
                prev = feat_cache[idx]
                x = layer(x, prev if isinstance(prev, torch.Tensor) else None)
                feat_cache[idx] = next_cache
                cursor[0] += 1
            else:
                x = layer(x)
        return x + h


class SpatialAttentionBlock(nn.Module):
    """Per-frame single-head spatial self-attention in VAE bottleneck."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm3d(dim, spatial_only=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        qkv = self.to_qkv(self.norm(x_2d)).reshape(b * t, 1, c * 3, h * w).permute(0, 1, 3, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = self.proj(out.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w))
        return x + out.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class UpStage3d(nn.Module):
    """Decoder upsample stage supporting Wan2.1 (channel-halving Resample) and Wan2.2 (DupUp3D)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_blocks: int,
        temporal_up: bool,
        up_flag: bool,
        use_dup_shortcut: bool,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        cur = in_dim
        for _ in range(num_blocks):
            blocks.append(ResidualBlock3d(cur, out_dim))
            cur = out_dim
        if up_flag:
            resample_out = out_dim if use_dup_shortcut else (out_dim // 2)
            blocks.append(
                Resample3d(out_dim, "upsample3d" if temporal_up else "upsample2d", out_dim=resample_out)
            )
        self.upsamples = nn.ModuleList(blocks)
        self.avg_shortcut: DupUp3D | None = (
            DupUp3D(in_dim, out_dim, factor_t=2 if temporal_up else 1, factor_s=2)
            if (use_dup_shortcut and up_flag)
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None],
        cursor: list[int],
        first_frame: bool,
    ) -> torch.Tensor:
        x_in = x
        for mod in self.upsamples:
            x = mod(x, feat_cache, cursor)
        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(x_in, first_frame=first_frame)
        return x


def _unpatchify_pixels(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    b, c_p, t, h, w = x.shape
    c = c_p // (patch_size * patch_size)
    x = x.view(b, c, patch_size, patch_size, t, h, w).permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.view(b, c, t, h * patch_size, w * patch_size)


class StreamingCausalVAEDecoder(nn.Module):
    """Stateless Causal 3D VAE decoder guaranteeing exact chunk-vs-full parity."""

    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        self.config = config
        self.post_quant_conv = CausalConv3d(config.z_dim, config.z_dim, 1)

        if config.latents_mean is not None and config.latents_std is not None:
            self.register_buffer(
                "_latents_mean",
                torch.tensor(config.latents_mean, dtype=torch.float32, device="cpu").view(
                    1, config.z_dim, 1, 1, 1
                ),
                persistent=False,
            )
            self.register_buffer(
                "_latents_std",
                torch.tensor(config.latents_std, dtype=torch.float32, device="cpu").view(
                    1, config.z_dim, 1, 1, 1
                ),
                persistent=False,
            )
        else:
            self._latents_mean = None
            self._latents_std = None

        dims = [config.dim * u for u in (config.dim_mult[-1], *reversed(config.dim_mult))]
        self.conv1 = CausalConv3d(config.z_dim, dims[0], 3, padding=1)
        self.middle = nn.ModuleList(
            [
                ResidualBlock3d(dims[0], dims[0]),
                SpatialAttentionBlock(dims[0]),
                ResidualBlock3d(dims[0], dims[0]),
            ]
        )
        self.upsamples = nn.ModuleList(
            [
                UpStage3d(
                    in_dim=(in_d // 2) if (i > 0 and not config.use_dup_shortcut) else in_d,
                    out_dim=out_d,
                    num_blocks=config.num_res_blocks + 1,
                    temporal_up=config.temporal_upsample[i] if i < len(config.temporal_upsample) else False,
                    up_flag=(i != len(config.dim_mult) - 1),
                    use_dup_shortcut=config.use_dup_shortcut,
                )
                for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:]))
            ]
        )
        self.head_norm = RMSNorm3d(dims[-1])
        self.head_act = nn.SiLU()
        self.head_conv = CausalConv3d(dims[-1], config.out_channels, 3, padding=1)

        self.num_cache_slots = sum(
            1 for m in self.modules() if isinstance(m, CausalConv3d) and m.kernel_size[0] > 1
        )

    def _decode_single_latent(self, z_f: torch.Tensor, state: VAEStreamState) -> torch.Tensor:
        first_frame = state.decoded_latent_frames == 0
        cursor = [0]
        fc = state.feat_cache

        if self._latents_mean is not None and self._latents_std is not None:
            z_f = (z_f.float() * self._latents_std + self._latents_mean).to(z_f.dtype)

        x = self.post_quant_conv(z_f)

        idx = cursor[0]
        next_cache = _update_conv_cache(x, fc, idx)
        prev = fc[idx]
        x = self.conv1(x, prev if isinstance(prev, torch.Tensor) else None)
        fc[idx] = next_cache
        cursor[0] += 1

        for mod in self.middle:
            x = mod(x, fc, cursor) if isinstance(mod, ResidualBlock3d) else mod(x)

        for stage in self.upsamples:
            x = stage(x, fc, cursor, first_frame=first_frame)

        x = self.head_act(self.head_norm(x))
        idx = cursor[0]
        next_cache = _update_conv_cache(x, fc, idx)
        prev = fc[idx]
        x = self.head_conv(x, prev if isinstance(prev, torch.Tensor) else None)
        fc[idx] = next_cache
        cursor[0] += 1

        if cursor[0] != self.num_cache_slots:
            raise RuntimeError(f"VAE cache slot mismatch: visited {cursor[0]} != {self.num_cache_slots}")
        state.decoded_latent_frames += 1
        return _unpatchify_pixels(x, self.config.pixel_patch_size)

    def decode_chunk(self, z_chunk: torch.Tensor, state: VAEStreamState) -> torch.Tensor:
        if z_chunk.ndim != 5:
            raise ValueError(f"Expected 5D latent [B, C, F, H, W], got {tuple(z_chunk.shape)}")
        outputs = [self._decode_single_latent(z_chunk[:, :, i : i + 1], state) for i in range(z_chunk.shape[2])]
        return torch.cat(outputs, dim=2)

    def decode_full(self, z_full: torch.Tensor) -> torch.Tensor:
        return self.decode_chunk(z_full, VAEStreamState.create(self.num_cache_slots))
