"""Fused QKV and compute-scaling FP8 linear layers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PackedQKVLinear(nn.Module):
    """Single fused GEMM producing (q, k, v) with direct unpacked-weight loading."""

    def __init__(self, dim: int, bias: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.qkv = nn.Linear(dim, dim * 3, bias=bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``x: [B, L, D]`` into ``(q, k, v)`` each ``[B, L, D]``."""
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
        """Pack separate ``q, k, v`` checkpoint tensors into the fused projection."""
        self.qkv.weight.copy_(torch.cat([q_weight, k_weight, v_weight], dim=0))
        if self.qkv.bias is not None:
            if q_bias is None or k_bias is None or v_bias is None:
                raise ValueError("PackedQKVLinear expects all three q/k/v biases when bias=True")
            self.qkv.bias.copy_(torch.cat([q_bias, k_bias, v_bias], dim=0))


class FP8Linear(nn.Module):
    """W8A8 FP8 linear layer backed by ``torch._scaled_mm`` on Hopper/Ada GPUs.

    Stores quantized FP8 weight + per-tensor float32 scale. Falls back cleanly
    to dequantized dense matmul on CPU or pre-FP8 devices for parity testing.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_fp8",
            torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn),
        )
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> FP8Linear:
        mod = cls(linear.in_features, linear.out_features, bias=linear.bias is not None).to(
            linear.weight.device
        )
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        w_f32 = linear.weight.detach().float()
        scale = (w_f32.abs().amax() / fp8_max).clamp(min=1e-12)
        mod.weight_fp8.copy_((w_f32 / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn))
        mod.weight_scale.fill_(scale.item())
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        fp8_max = torch.finfo(torch.float8_e4m3fn).max

        if x_2d.is_cuda and hasattr(torch, "_scaled_mm"):
            x_scale = (x_2d.abs().amax().float() / fp8_max).clamp(min=1e-12).reshape(1)
            x_fp8 = (x_2d.float() / x_scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            out = torch._scaled_mm(
                x_fp8,
                self.weight_fp8.t(),
                scale_a=x_scale,
                scale_b=self.weight_scale,
                out_dtype=x.dtype,
                bias=self.bias.to(x.dtype) if self.bias is not None else None,
            )
            return out.reshape(*orig_shape, self.out_features)

        w_dequant = (self.weight_fp8.float() * self.weight_scale).to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_dequant, bias)
