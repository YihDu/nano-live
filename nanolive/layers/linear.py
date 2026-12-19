"""Fused QKV and compute-scaling FP8 linear layers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _supports_scaled_mm(device: torch.device, in_features: int, out_features: int) -> bool:
    if device.type != "cuda" or not hasattr(torch, "_scaled_mm"):
        return False
    if (in_features % 16) != 0 or (out_features % 16) != 0:
        return False
    return torch.cuda.get_device_capability(device) >= (8, 9)


class PackedQKVLinear(nn.Module):
    """Single fused GEMM producing (q, k, v) with direct unpacked-weight loading."""

    def __init__(self, dim: int, bias: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.qkv: nn.Module = nn.Linear(dim, dim * 3, bias=bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return q, k, v

    @torch.no_grad()
    def load_from_qkv(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        q_bias: torch.Tensor | None = None,
        k_bias: torch.Tensor | None = None,
        v_bias: torch.Tensor | None = None,
    ) -> None:
        assert isinstance(self.qkv, nn.Linear)
        self.qkv.weight.copy_(torch.cat([q_weight, k_weight, v_weight], dim=0))
        if self.qkv.bias is not None:
            if q_bias is None or k_bias is None or v_bias is None:
                raise ValueError("PackedQKVLinear expects all three q/k/v biases when bias=True")
            self.qkv.bias.copy_(torch.cat([q_bias, k_bias, v_bias], dim=0))


class FP8Linear(nn.Module):
    """W8A8 FP8 linear backed by ``torch._scaled_mm`` on SM>=8.9 (Hopper/Ada) GPUs.

    Zero host sync in forward (CUDA-Graph safe). Safely handles FP32 inputs
    (adding bias outside ``_scaled_mm`` per PyTorch cuBLASLt constraints) and
    falls back to dequantized dense matmul on CPU or SM<8.9 devices.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        bias_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_fp8",
            torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn),
        )
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=bias_dtype)) if bias else None
        self._use_scaled_mm = False

    def _apply(self, fn):  # type: ignore[override]
        super()._apply(fn)
        self._use_scaled_mm = _supports_scaled_mm(
            self.weight_fp8.device, self.in_features, self.out_features
        )
        return self

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> FP8Linear:
        bias_dtype = linear.bias.dtype if linear.bias is not None else linear.weight.dtype
        mod = cls(
            linear.in_features, linear.out_features,
            bias=linear.bias is not None, bias_dtype=bias_dtype,
        ).to(linear.weight.device)
        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
        w_f32 = linear.weight.detach().float()
        scale = (w_f32.abs().amax() / fp8_max).clamp(min=1e-12)
        mod.weight_fp8.copy_((w_f32 / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn))
        mod.weight_scale.copy_(scale.reshape(1))
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        if self._use_scaled_mm:
            x_2d = x.reshape(-1, self.in_features).contiguous()
            fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
            x_scale = (x_2d.abs().amax().float() / fp8_max).clamp(min=1e-12).reshape(1)
            x_fp8 = (x_2d.float() / x_scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            fused_bias = (
                self.bias
                if (self.bias is not None and x.dtype in (torch.bfloat16, torch.float16) and self.bias.dtype == x.dtype)
                else None
            )
            out = torch._scaled_mm(
                x_fp8,
                self.weight_fp8.t(),
                scale_a=x_scale,
                scale_b=self.weight_scale,
                out_dtype=x.dtype,
                bias=fused_bias,
            )
            if self.bias is not None and fused_bias is None:
                out = out + self.bias.to(x.dtype)
            return out.reshape(*orig_shape, self.out_features)

        w_dequant = (self.weight_fp8.float() * self.weight_scale).to(x.dtype)
        bias = self.bias.to(x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
        return F.linear(x, w_dequant, bias)


def apply_fp8_quantization(dit: nn.Module) -> int:
    """Selectively quantize transformer block linears to ``FP8Linear``.

    Strictly preserves ``patch_embedding``, ``time_embedding``, ``time_projection``,
    ``text_embedding``, ``head``, norms, and AdaLN ``modulation`` in BF16/FP32.
    """
    blocks = getattr(dit, "blocks", None)
    if blocks is None:
        raise ValueError("Expected DiT module with .blocks ModuleList")
    replaced = 0
    for blk in blocks:
        if isinstance(blk.self_attn.qkv.qkv, nn.Linear):
            blk.self_attn.qkv.qkv = FP8Linear.from_linear(blk.self_attn.qkv.qkv)
            replaced += 1
        if isinstance(blk.self_attn.o, nn.Linear):
            blk.self_attn.o = FP8Linear.from_linear(blk.self_attn.o)
            replaced += 1
        for attr in ("q", "k", "v", "o"):
            mod = getattr(blk.cross_attn, attr)
            if isinstance(mod, nn.Linear):
                setattr(blk.cross_attn, attr, FP8Linear.from_linear(mod))
                replaced += 1
        for idx, sub in enumerate(blk.ffn):
            if isinstance(sub, nn.Linear):
                blk.ffn[idx] = FP8Linear.from_linear(sub)
                replaced += 1
    return replaced
