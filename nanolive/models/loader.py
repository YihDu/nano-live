"""Zero-diffusers direct checkpoint loader with QKV packing and VAE key remapping."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file as load_safetensors
import torch

from nanolive.config import VAEConfig, WanConfig
from nanolive.models.stream_vae import StreamingCausalVAEDecoder
from nanolive.models.tiny_vae import TinyStreamingVAEDecoder
from nanolive.models.wan_dit import CausalWanDiT, ConditionAdapter

_KNOWN_PREFIXES = ("module.", "model.", "diffusion_model.", "generator.", "backbone.")


def _strip_prefix(key: str) -> str:
    k = key.replace("_fsdp_wrapped_module.", "")
    changed = True
    while changed:
        changed = False
        for prefix in _KNOWN_PREFIXES:
            if k.startswith(prefix):
                k = k[len(prefix) :]
                changed = True
                break
    return k


def load_raw_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load tensors from a ``.safetensors`` file, sharded dir, or ``.pt/.pth`` checkpoint."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")

    if p.is_dir():
        index_file = p / "model.safetensors.index.json"
        if not index_file.exists():
            index_file = p / "diffusion_pytorch_model.safetensors.index.json"
        if index_file.exists():
            index = json.loads(index_file.read_text(encoding="utf-8"))
            shards = sorted(set(index["weight_map"].values()))
            merged: dict[str, torch.Tensor] = {}
            for shard in shards:
                merged.update(load_safetensors(str(p / shard), device="cpu"))
            return merged
        st_files = sorted(p.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found under {p}")
        merged = {}
        for f in st_files:
            merged.update(load_safetensors(str(f), device="cpu"))
        return merged

    if p.suffix == ".safetensors":
        return load_safetensors(str(p), device="cpu")

    payload = torch.load(str(p), map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        for wrapper_key in (
            "generator_ema", "ema", "generator", "state_dict", "model_state_dict", "model", "backbone"
        ):
            if wrapper_key in payload and isinstance(payload[wrapper_key], dict):
                return payload[wrapper_key]
        return payload
    raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")


def pack_wan_state_dict(raw_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize standard Wan / Self-Forcing / LongLive keys and fuse ``q/k/v -> qkv``."""
    cleaned = {_strip_prefix(k): v for k, v in raw_state.items()}
    out: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()

    block_indices: set[int] = set()
    for key in cleaned:
        parts = key.split(".")
        if len(parts) == 5 and parts[0] == "blocks" and parts[2] == "self_attn" and parts[3] in ("q", "k", "v"):
            block_indices.add(int(parts[1]))

    for idx in sorted(block_indices):
        for suffix in ("weight", "bias"):
            qk = f"blocks.{idx}.self_attn.q.{suffix}"
            kk = f"blocks.{idx}.self_attn.k.{suffix}"
            vk = f"blocks.{idx}.self_attn.v.{suffix}"
            if qk in cleaned or kk in cleaned or vk in cleaned:
                if not (qk in cleaned and kk in cleaned and vk in cleaned):
                    raise ValueError(f"Incomplete q/k/v {suffix} triplet for block {idx}")
                out[f"blocks.{idx}.self_attn.qkv.qkv.{suffix}"] = torch.cat(
                    [cleaned[qk], cleaned[kk], cleaned[vk]], dim=0
                )
                consumed.update((qk, kk, vk))

    for key, tensor in cleaned.items():
        if key not in consumed:
            out[key] = tensor
    return out


def remap_vae_decoder_state_dict(
    raw_state: dict[str, torch.Tensor], config: VAEConfig
) -> dict[str, torch.Tensor]:
    """Map official Wan2.1/Wan2.2 VAE or decoder-only checkpoint keys to ``StreamingCausalVAEDecoder``."""
    out: dict[str, torch.Tensor] = {}
    blocks_per_stage = config.num_res_blocks + 1
    num_stages = len(config.dim_mult)
    has_decoder_prefix = any(
        rk.startswith(("decoder.", "model.decoder.")) for rk in raw_state
    )

    for raw_k, tensor in raw_state.items():
        k = raw_k[len("model.") :] if raw_k.startswith("model.") else raw_k
        if k.startswith("encoder."):
            continue
        if has_decoder_prefix and k.startswith("conv1."):
            continue  # Skip full-VAE 1x1x1 encoder quant_conv; preserve decoder-only conv1.
        if k.startswith("conv2."):
            out["post_quant_conv." + k[len("conv2.") :]] = tensor
            continue
        if k.startswith("post_quant_conv."):
            out[k] = tensor
            continue
        if k.startswith("decoder."):
            k = k[len("decoder.") :]

        k = k.replace(".residual.6.", ".residual.5.")
        if k.startswith("head.0."):
            k = "head_norm." + k[len("head.0.") :]
        elif k.startswith("head.2."):
            k = "head_conv." + k[len("head.2.") :]
        elif k.startswith("upsamples.") and ".upsamples." not in k and ".avg_shortcut." not in k:
            parts = k.split(".")
            flat_idx = int(parts[1])
            stage_stride = blocks_per_stage + 1
            stage = min(flat_idx // stage_stride, num_stages - 1)
            local = flat_idx - stage * stage_stride
            k = f"upsamples.{stage}.upsamples.{local}." + ".".join(parts[2:])
        out[k] = tensor
    return out


def load_causal_wan_dit(
    config: WanConfig,
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    strict: bool = True,
    condition_adapter: ConditionAdapter | None = None,
) -> CausalWanDiT:
    """Instantiate ``CausalWanDiT`` on ``meta`` device and load packed weights directly."""
    raw = load_raw_state_dict(checkpoint_path)
    packed = pack_wan_state_dict(raw)

    with torch.device("meta"):
        model = CausalWanDiT(config)

    missing, unexpected = model.load_state_dict(packed, strict=False, assign=True)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"State dict mismatch loading {checkpoint_path}: "
            f"missing={missing[:8]} ({len(missing)}), unexpected={unexpected[:8]} ({len(unexpected)})"
        )

    if condition_adapter is not None:
        model.condition_adapter = condition_adapter
    model.to(device=device, dtype=dtype).eval()
    model.ensure_fp32_sensitive_params()
    return model


def load_streaming_vae(
    config: VAEConfig,
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    strict: bool = True,
) -> StreamingCausalVAEDecoder:
    """Instantiate ``StreamingCausalVAEDecoder`` on ``meta`` device and load decoder weights."""
    raw = load_raw_state_dict(checkpoint_path)
    mapped = remap_vae_decoder_state_dict(raw, config)

    with torch.device("meta"):
        vae = StreamingCausalVAEDecoder(config)

    missing, unexpected = vae.load_state_dict(mapped, strict=False, assign=True)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"VAE state dict mismatch loading {checkpoint_path}: "
            f"missing={missing[:8]} ({len(missing)}), unexpected={unexpected[:8]} ({len(unexpected)})"
        )

    vae.to(device=device, dtype=dtype).eval()
    return vae


def load_tiny_vae(
    config: VAEConfig,
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    strict: bool = True,
    decoder_channels: tuple[int, int, int] = (256, 128, 64),
) -> TinyStreamingVAEDecoder:
    """Load public ``madebyollin/taehv`` (``taew2_1`` / ``taew2_2``) decoder weights."""
    raw = load_raw_state_dict(checkpoint_path)
    dec_sd = {k: v for k, v in raw.items() if k.startswith("decoder.")}
    if not dec_sd:
        raise RuntimeError(f"No decoder.* keys found in tiny VAE checkpoint {checkpoint_path}")

    with torch.device("meta"):
        vae = TinyStreamingVAEDecoder(config, decoder_channels=decoder_channels)

    missing, unexpected = vae.load_state_dict(dec_sd, strict=False, assign=True)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"Tiny VAE state dict mismatch loading {checkpoint_path}: "
            f"missing={missing[:8]} ({len(missing)}), unexpected={unexpected[:8]} ({len(unexpected)})"
        )
    vae.to(device=device, dtype=dtype).eval()
    return vae
