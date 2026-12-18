"""VAE execution pipeline abstraction (M0 Sync; M1 Dual-Stream & 2-GPU IPC ready)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from nanolive.models.stream_vae import StreamingCausalVAEDecoder, VAEStreamState


@dataclass
class DecodeHandle:
    """Opaque handle representing an in-flight or completed VAE decode."""

    rgb_frames: torch.Tensor


class SyncVAEPipeline:
    """M0 synchronous VAE stage preserving the exact ``submit() -> collect()`` contract
    used by M1's Mode A (1-GPU dual CUDA stream) and Mode B (2-GPU IPC/SHM) pipelines.
    """

    def __init__(
        self,
        vae: StreamingCausalVAEDecoder,
        vae_device: torch.device | str,
    ) -> None:
        self.vae = vae
        self.vae_device = torch.device(vae_device)

    @torch.inference_mode()
    def submit(self, latent_chunk: torch.Tensor, vae_state: VAEStreamState) -> DecodeHandle:
        z = latent_chunk.to(device=self.vae_device)
        rgb = self.vae.decode_chunk(z, vae_state)
        return DecodeHandle(rgb_frames=rgb)

    def collect(self, handle: DecodeHandle) -> torch.Tensor:
        return handle.rgb_frames
