"""Configuration dataclasses and presets for nano-live."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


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
        if self.dim % self.num_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even")
        if self.vae_variant not in ("wan21", "wan22"):
            raise ValueError(f"Unsupported vae_variant={self.vae_variant!r}")

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    @classmethod
    def wan21_1_3b(cls) -> WanConfig:
        """Wan2.1-T2V-1.3B (Self-Forcing / LongLive-1.3B flagship)."""
        return cls()

    @classmethod
    def wan22_5b(cls) -> WanConfig:
        """Wan2.2-TI2V-5B (LongLive-2.0-5B / high-compression 48-ch VAE)."""
        return cls(
            dim=3072,
            ffn_dim=14336,
            num_heads=24,
            num_layers=30,
            in_dim=48,
            out_dim=48,
            vae_variant="wan22",
        )

    @classmethod
    def tiny_for_test(cls, vae_variant: str = "wan21") -> WanConfig:
        """Minimal config for fast deterministic CPU unit & parity tests."""
        z_dim = 16 if vae_variant == "wan21" else 48
        return cls(
            dim=96,
            ffn_dim=192,
            num_heads=4,
            num_layers=2,
            in_dim=z_dim,
            out_dim=z_dim,
            freq_dim=32,
            text_dim=64,
            text_len=8,
            rope_max_seq_len=64,
            vae_variant=vae_variant,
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

    @property
    def out_channels(self) -> int:
        return 3 * self.pixel_patch_size * self.pixel_patch_size

    @classmethod
    def wan21(cls) -> VAEConfig:
        return cls(
            variant="wan21",
            z_dim=16,
            dim=96,
            dim_mult=(1, 2, 4, 4),
            num_res_blocks=2,
            temporal_upsample=(True, True, False),
            pixel_patch_size=1,
            use_dup_shortcut=False,
            spatial_downsample=8,
            temporal_downsample=4,
        )

    @classmethod
    def wan22(cls) -> VAEConfig:
        return cls(
            variant="wan22",
            z_dim=48,
            dim=256,
            dim_mult=(1, 2, 4, 4),
            num_res_blocks=2,
            temporal_upsample=(True, True, False),
            pixel_patch_size=2,
            use_dup_shortcut=True,
            spatial_downsample=16,
            temporal_downsample=4,
        )

    @classmethod
    def tiny_for_test(cls, variant: str = "wan21") -> VAEConfig:
        if variant == "wan21":
            return cls(
                variant="wan21",
                z_dim=4,
                dim=8,
                dim_mult=(1, 2, 2),
                num_res_blocks=1,
                temporal_upsample=(True, True),
                pixel_patch_size=1,
                use_dup_shortcut=False,
                spatial_downsample=4,
                temporal_downsample=4,
            )
        if variant == "wan22":
            return cls(
                variant="wan22",
                z_dim=8,
                dim=8,
                dim_mult=(1, 2, 2),
                num_res_blocks=1,
                temporal_upsample=(True, True),
                pixel_patch_size=2,
                use_dup_shortcut=True,
                spatial_downsample=8,
                temporal_downsample=4,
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
    context_noise: float = 0.0
    rope_policy: RoPEPolicy = RoPEPolicy.POST_ROPE_REWIND
    rope_refresh_frame: int = 900
    pacing_fps: float = 24.0
    preemption: PreemptionPolicy = PreemptionPolicy.DROP_STALE
    flow_shift: float = 5.0

    def __post_init__(self) -> None:
        if self.chunk_frames <= 0:
            raise ValueError(f"chunk_frames must be positive, got {self.chunk_frames}")
        if self.sink_frames < 0 or self.window_frames <= 0:
            raise ValueError("sink_frames must be >= 0 and window_frames must be > 0")
        if self.window_frames % self.chunk_frames != 0:
            raise ValueError(
                f"window_frames ({self.window_frames}) must be a multiple of chunk_frames ({self.chunk_frames})"
            )
        if self.first_chunk_frames is not None:
            if self.first_chunk_frames <= 0:
                raise ValueError(f"first_chunk_frames must be positive, got {self.first_chunk_frames}")
            if self.sink_frames < self.first_chunk_frames or (
                (self.sink_frames - self.first_chunk_frames) % self.chunk_frames != 0
            ):
                raise ValueError(
                    "When first_chunk_frames is set, sink_frames must be >= first_chunk_frames "
                    "and (sink_frames - first_chunk_frames) must divide by chunk_frames so "
                    f"ramp-up aligns cleanly with ring capacity (got first={self.first_chunk_frames}, "
                    f"sink={self.sink_frames}, chunk={self.chunk_frames})"
                )
        if not self.denoising_steps:
            raise ValueError("denoising_steps must be non-empty")

    def latent_spatial_hw(self, vae: VAEConfig) -> tuple[int, int]:
        if self.height % vae.spatial_downsample != 0 or self.width % vae.spatial_downsample != 0:
            raise ValueError(
                f"Resolution ({self.height}, {self.width}) must divide by {vae.spatial_downsample}"
            )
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
    use_cuda_graph: bool = False
    model_path: str | None = None
    vae_path: str | None = None

    def resolved_vae_device(self) -> str:
        return self.vae_device or self.device
