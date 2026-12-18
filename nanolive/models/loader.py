"""Zero-diffusers direct checkpoint loader with automatic QKV packing."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file as load_safetensors
import torch

from nanolive.config import WanConfig
from nanolive.models.wan_dit import CausalWanDiT

_KNOWN_PREFIXES = ("model.", "diffusion_model.", "generator.", "backbone.")


def _strip_prefix(key: str) -> str:
    for prefix in _KNOWN_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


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
        for wrapper_key in ("generator_ema", "generator", "state_dict", "model", "backbone"):
            if wrapper_key in payload and isinstance(payload[wrapper_key], dict):
                return payload[wrapper_key]
        return payload
    raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")


def pack_wan_state_dict(raw_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize standard Wan / Self-Forcing / LongLive keys and fuse ``q/k/v -> qkv``."""
    cleaned = {_strip_prefix(k): v for k, v in raw_state.items()}
    out: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()

    # Detect block indices with separate self_attn.{q,k,v} projections.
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


def load_causal_wan_dit(
    config: WanConfig,
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    strict: bool = True,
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

    model.to(device=device, dtype=dtype).eval()
    model.ensure_fp32_sensitive_params()
    return model
