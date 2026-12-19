"""Configuration dataclasses and presets for nano-live."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

_WAN21_LATENTS_MEAN = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
_WAN21_LATENTS_STD = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)
_WAN22_LATENTS_MEAN = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891,
    0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313, -0.1649, 0.0117, 0.0723,
    -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
_WAN22_LATENTS_STD = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)


class RoPEPolicy(str, Enum):
    """How 3D Wan RoPE is applied relative to the rolling KV cache."""

    POST_ROPE_REWIND = "post_rope_rewind"
    PRE_ROPE_RELATIVISTIC = "pre_rope_relativistic"
    MONOTONIC_ABSOLUTE = "monotonic_absolute"


class PreemptionPolicy(str, Enum):
    """How PacingBuffer reacts when a new interactive control event arrives."""

    DROP_STALE = "drop_stale"
    SMOOTH_CUT = "smooth_cut"


@dataclass(frozen=True)
class WanConfig:
    """Architecture config for CausalWanDiT (unified across 1.3B and 5B)."""

    dim: int = 1536
    ffn_dim: int = 8960
    num_heads: int = 12
    num_layers: int = 30
    in_dim: int = 16
    out_dim: int = 16
    patch_size: tuple[int, int, int] = (1, 2, 2)
    freq_dim: int = 256
    text_dim: int = 4096
    text_len: int = 512
    qk_norm: bool = True
    cross_attn_norm: bool = True
    eps: float = 1e-6
    rope_max_seq_len: int = 1024
    rope_theta: float = 10000.0
    vae_variant: str = "wan21"

    def __post_init__(self) -> None:
        if self.dim % self.num_heads != 0 or self.head_dim % 2 != 0:
            raise ValueError(f"Invalid dim/num_heads: dim={self.dim}, num_heads={self.num_heads}")
        if self.vae_variant not in ("wan21", "wan22"):
            raise ValueError(f"Unsupported vae_variant={self.vae_variant!r}")

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    @classmethod
    def wan21_1_3b(cls) -> WanConfig:
        return cls()

    @classmethod
    def wan22_5b(cls) -> WanConfig:
        return cls(
            dim=3072, ffn_dim=14336, num_heads=24, num_layers=30,
            in_dim=48, out_dim=48, vae_variant="wan22",
        )

    @classmethod
    def tiny_for_test(cls, vae_variant: str = "wan21") -> WanConfig:
        z_dim = 16 if vae_variant == "wan21" else 48
        return cls(
            dim=96, ffn_dim=192, num_heads=4, num_layers=2,
            in_dim=z_dim, out_dim=z_dim, freq_dim=32, text_dim=64,
            text_len=8, rope_max_seq_len=64, vae_variant=vae_variant,
        )


@dataclass(frozen=True)
class VAEConfig:
    """Architecture config for StreamingCausalVAEDecoder (Wan2.1 & Wan2.2)."""

    variant: str = "wan21"
    z_dim: int = 16
    dim: int = 96
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    temporal_upsample: tuple[bool, ...] = (True, True, False)
    pixel_patch_size: int = 1
    use_dup_shortcut: bool = False
    spatial_downsample: int = 8
    temporal_downsample: int = 4
    latents_mean: tuple[float, ...] | None = None
    latents_std: tuple[float, ...] | None = None

    @property
    def out_channels(self) -> int:
        return 3 * self.pixel_patch_size * self.pixel_patch_size

    @classmethod
    def wan21(cls) -> VAEConfig:
        return cls(
            variant="wan21", z_dim=16, dim=96, dim_mult=(1, 2, 4, 4),
            num_res_blocks=2, temporal_upsample=(True, True, False),
            pixel_patch_size=1, use_dup_shortcut=False,
            spatial_downsample=8, temporal_downsample=4,
            latents_mean=_WAN21_LATENTS_MEAN, latents_std=_WAN21_LATENTS_STD,
        )

    @classmethod
    def wan22(cls) -> VAEConfig:
        return cls(
            variant="wan22", z_dim=48, dim=256, dim_mult=(1, 2, 4, 4),
            num_res_blocks=2, temporal_upsample=(True, True, False),
            pixel_patch_size=2, use_dup_shortcut=True,
            spatial_downsample=16, temporal_downsample=4,
            latents_mean=_WAN22_LATENTS_MEAN, latents_std=_WAN22_LATENTS_STD,
        )

    @classmethod
    def tiny_for_test(cls, variant: str = "wan21") -> VAEConfig:
        if variant == "wan21":
            return cls(
                variant="wan21", z_dim=4, dim=8, dim_mult=(1, 2, 2),
                num_res_blocks=1, temporal_upsample=(True, True),
                pixel_patch_size=1, use_dup_shortcut=False,
                spatial_downsample=4, temporal_downsample=4,
            )
        if variant == "wan22":
            return cls(
                variant="wan22", z_dim=8, dim=8, dim_mult=(1, 2, 2),
                num_res_blocks=1, temporal_upsample=(True, True),
                pixel_patch_size=2, use_dup_shortcut=True,
                spatial_downsample=8, temporal_downsample=4,
            )
        raise ValueError(f"Unsupported variant={variant!r}")


@dataclass(frozen=True)
class StreamConfig:
    """Per-session streaming geometry, KV window, schedule, and pacing config."""

    height: int = 480
    width: int = 832
    chunk_frames: int = 3
    first_chunk_frames: int | None = None
    sink_frames: int = 3
    window_frames: int = 9
    denoising_steps: tuple[float, ...] = (1000.0, 750.0, 500.0, 250.0)
    warp_denoising_steps: bool = True
    context_noise: float = 0.0
    rope_policy: RoPEPolicy = RoPEPolicy.POST_ROPE_REWIND
    rope_refresh_frame: int = 900
    pacing_fps: float = 24.0
    preemption: PreemptionPolicy = PreemptionPolicy.DROP_STALE
    flow_shift: float = 5.0

    def __post_init__(self) -> None:
        if self.chunk_frames <= 0 or self.sink_frames < 0 or self.window_frames <= 0:
            raise ValueError("chunk_frames and window_frames must be > 0, sink_frames >= 0")
        if self.window_frames % self.chunk_frames != 0:
            raise ValueError(
                f"window_frames ({self.window_frames}) must divide by chunk_frames ({self.chunk_frames})"
            )
        if self.first_chunk_frames is not None:
            if self.first_chunk_frames <= 0:
                raise ValueError(f"first_chunk_frames must be positive, got {self.first_chunk_frames}")
            if self.sink_frames < self.first_chunk_frames or (
                (self.sink_frames - self.first_chunk_frames) % self.chunk_frames != 0
            ):
                raise ValueError(
                    "first_chunk_frames requires sink_frames >= first_chunk_frames and "
                    "(sink_frames - first_chunk_frames) % chunk_frames == 0"
                )
        elif self.sink_frames % self.chunk_frames != 0:
            raise ValueError(
                f"sink_frames ({self.sink_frames}) must divide by chunk_frames ({self.chunk_frames})"
            )
        if not self.denoising_steps:
            raise ValueError("denoising_steps must be non-empty")

    def latent_spatial_hw(self, vae: VAEConfig) -> tuple[int, int]:
        if self.height % vae.spatial_downsample != 0 or self.width % vae.spatial_downsample != 0:
            raise ValueError(f"Resolution ({self.height}, {self.width}) must divide by {vae.spatial_downsample}")
        return self.height // vae.spatial_downsample, self.width // vae.spatial_downsample

    def tokens_per_latent_frame(self, wan: WanConfig, vae: VAEConfig) -> int:
        h_lat, w_lat = self.latent_spatial_hw(vae)
        _, p_h, p_w = wan.patch_size
        if h_lat % p_h != 0 or w_lat % p_w != 0:
            raise ValueError(f"Latent ({h_lat}, {w_lat}) must divide by patch_size ({p_h}, {p_w})")
        return (h_lat // p_h) * (w_lat // p_w)


@dataclass(frozen=True)
class EngineConfig:
    """Top-level StreamEngine configuration."""

    wan: WanConfig = WanConfig.wan21_1_3b()
    vae: VAEConfig = VAEConfig.wan21()
    device: str = "cpu"
    vae_device: str | None = None
    dtype: str = "fp32"
    quant: str = "none"
    scheduler: str = "block_causal"
    vae_backend: str = "causal3d"       # "causal3d" | "tiny"
    vae_pipeline: str = "sync"          # "sync" | "dual_stream" | "disaggregated"
    pin_d2h: bool = False
    use_cuda_graph: bool = False
    model_path: str | None = None
    vae_path: str | None = None

    def resolved_vae_device(self) -> str:
        return self.vae_device or self.device
