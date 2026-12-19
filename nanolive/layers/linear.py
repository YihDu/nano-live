"""Fused QKV, compute-scaling FP8 linear, and minimal Tensor Parallelism (TP=2/4)."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from nanolive.layers.kernels import quantize_fp8_dynamic


def _supports_scaled_mm(device: torch.device, in_features: int, out_features: int) -> bool:
    if device.type != "cuda" or not hasattr(torch, "_scaled_mm"):
        return False
    return (in_features % 16) == 0 and (out_features % 16) == 0 and torch.cuda.get_device_capability(device) >= (8, 9)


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
        self, q_weight: torch.Tensor, k_weight: torch.Tensor, v_weight: torch.Tensor,
        q_bias: torch.Tensor | None = None, k_bias: torch.Tensor | None = None, v_bias: torch.Tensor | None = None,
    ) -> None:
        assert isinstance(self.qkv, nn.Linear)
        self.qkv.weight.copy_(torch.cat([q_weight, k_weight, v_weight], dim=0))
        if self.qkv.bias is not None:
            if q_bias is None or k_bias is None or v_bias is None:
                raise ValueError("PackedQKVLinear expects all three q/k/v biases when bias=True")
            self.qkv.bias.copy_(torch.cat([q_bias, k_bias, v_bias], dim=0))


class RowParallelLinear(nn.Module):
    """Row-sharded linear with NCCL all-reduce and post-reduce bias (BF16 / FP8 / CUDA-Graph safe)."""

    def __init__(self, linear: nn.Module, bias: nn.Parameter | None, tp_group: Any) -> None:
        super().__init__()
        self.linear = linear
        self.bias = bias
        self.tp_group = tp_group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        dist.all_reduce(out, group=self.tp_group)
        return out + self.bias.to(out.dtype) if self.bias is not None else out


class FP8Linear(nn.Module):
    """W8A8 FP8 linear backed by ``torch._scaled_mm`` on SM>=8.9 GPUs (CUDA-Graph safe)."""

    def __init__(
        self, in_features: int, out_features: int, bias: bool = True, bias_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight_fp8", torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=bias_dtype)) if bias else None
        self._use_scaled_mm = False

    def _apply(self, fn):  # type: ignore[override]
        super()._apply(fn)
        self._use_scaled_mm = _supports_scaled_mm(self.weight_fp8.device, self.in_features, self.out_features)
        return self

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> FP8Linear:
        bias_dtype = linear.bias.dtype if linear.bias is not None else linear.weight.dtype
        mod = cls(linear.in_features, linear.out_features, bias=linear.bias is not None, bias_dtype=bias_dtype).to(
            linear.weight.device
        )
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
            x_fp8, x_scale = quantize_fp8_dynamic(x_2d)
            fused_bias = (
                self.bias
                if (self.bias is not None and x.dtype in (torch.bfloat16, torch.float16) and self.bias.dtype == x.dtype)
                else None
            )
            out = torch._scaled_mm(
                x_fp8, self.weight_fp8.t(), scale_a=x_scale, scale_b=self.weight_scale,
                out_dtype=x.dtype, bias=fused_bias,
            )
            if self.bias is not None and fused_bias is None:
                out = out + self.bias.to(x.dtype)
            return out.reshape(*orig_shape, self.out_features)
        w_dequant = (self.weight_fp8.float() * self.weight_scale).to(x.dtype)
        bias = self.bias.to(x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
        return F.linear(x, w_dequant, bias)


def _shard_col_linear(lin: nn.Linear, rank: int, tp_size: int) -> nn.Linear:
    out_local = lin.out_features // tp_size
    s, e = rank * out_local, (rank + 1) * out_local
    new = nn.Linear(lin.in_features, out_local, bias=lin.bias is not None, device=lin.weight.device, dtype=lin.weight.dtype)
    new.weight.data.copy_(lin.weight.data[s:e])
    if lin.bias is not None and new.bias is not None:
        new.bias.data.copy_(lin.bias.data[s:e])
    return new


def _shard_row_linear(lin: nn.Linear, rank: int, tp_size: int, tp_group: Any) -> RowParallelLinear:
    in_local = lin.in_features // tp_size
    s, e = rank * in_local, (rank + 1) * in_local
    sub = nn.Linear(in_local, lin.out_features, bias=False, device=lin.weight.device, dtype=lin.weight.dtype)
    sub.weight.data.copy_(lin.weight.data[:, s:e])
    bias = nn.Parameter(lin.bias.detach().clone()) if lin.bias is not None else None
    return RowParallelLinear(sub, bias, tp_group)


@torch.no_grad()
def apply_tensor_parallel(dit: nn.Module, tp_rank: int, tp_size: int, tp_group: Any = None) -> None:
    """Shard ``CausalWanDiT`` transformer blocks across ``tp_size`` ranks (exact QK-RMSNorm + RowParallel)."""
    if tp_size <= 1:
        return
    blocks = getattr(dit, "blocks", None)
    if blocks is None:
        raise ValueError("Expected DiT module with .blocks ModuleList")
    for blk in blocks:
        sa, ca = blk.self_attn, blk.cross_attn
        if sa.num_heads % tp_size != 0 or blk.ffn[0].out_features % tp_size != 0:
            raise ValueError(f"num_heads={sa.num_heads} or ffn_dim={blk.ffn[0].out_features} not divisible by tp_size={tp_size}")
        local_dim = sa.dim // tp_size
        s, e = tp_rank * local_dim, (tp_rank + 1) * local_dim
        # Shard PackedQKV along each of Q, K, V independently
        qkv = sa.qkv.qkv
        wq, wk, wv = qkv.weight.data.chunk(3, dim=0)
        new_qkv = nn.Linear(qkv.in_features, local_dim * 3, bias=qkv.bias is not None, device=qkv.weight.device, dtype=qkv.weight.dtype)
        new_qkv.weight.data.copy_(torch.cat([wq[s:e], wk[s:e], wv[s:e]], dim=0))
        if qkv.bias is not None and new_qkv.bias is not None:
            bq, bk, bv = qkv.bias.data.chunk(3, dim=0)
            new_qkv.bias.data.copy_(torch.cat([bq[s:e], bk[s:e], bv[s:e]], dim=0))
        sa.qkv.qkv, sa.qkv.dim = new_qkv, local_dim
        sa.num_heads, sa.dim, sa.tp_size, sa.tp_group = sa.num_heads // tp_size, local_dim, tp_size, tp_group
        sa.o = _shard_row_linear(sa.o, tp_rank, tp_size, tp_group)
        for attn_mod in (sa, ca):
            for n_attr in ("norm_q", "norm_k"):
                nm = getattr(attn_mod, n_attr)
                if hasattr(nm, "weight") and nm.weight is not None:
                    nm.full_dim = int(nm.weight.numel())
                    nm.tp_size = tp_size
                    nm.tp_group = tp_group
                    nm.weight = nn.Parameter(nm.weight.data[s:e].clone())
        for attr in ("q", "k", "v"):
            setattr(ca, attr, _shard_col_linear(getattr(ca, attr), tp_rank, tp_size))
        ca.num_heads, ca.dim = ca.num_heads // tp_size, local_dim
        ca.o = _shard_row_linear(ca.o, tp_rank, tp_size, tp_group)
        blk.ffn[0] = _shard_col_linear(blk.ffn[0], tp_rank, tp_size)
        blk.ffn[2] = _shard_row_linear(blk.ffn[2], tp_rank, tp_size, tp_group)


def _quantize_linear_or_row(mod: nn.Module) -> tuple[nn.Module, int]:
    if isinstance(mod, nn.Linear):
        return FP8Linear.from_linear(mod), 1
    if isinstance(mod, RowParallelLinear) and isinstance(mod.linear, nn.Linear):
        mod.linear = FP8Linear.from_linear(mod.linear)
        return mod, 1
    return mod, 0


def apply_fp8_quantization(dit: nn.Module) -> int:
    """Selectively quantize transformer block linears (including TP-sharded ones) to ``FP8Linear``."""
    blocks = getattr(dit, "blocks", None)
    if blocks is None:
        raise ValueError("Expected DiT module with .blocks ModuleList")
    replaced = 0
    for blk in blocks:
        blk.self_attn.qkv.qkv, r = _quantize_linear_or_row(blk.self_attn.qkv.qkv); replaced += r
        blk.self_attn.o, r = _quantize_linear_or_row(blk.self_attn.o); replaced += r
        for attr in ("q", "k", "v", "o"):
            new_m, r = _quantize_linear_or_row(getattr(blk.cross_attn, attr))
            setattr(blk.cross_attn, attr, new_m); replaced += r
        for idx, sub in enumerate(blk.ffn):
            blk.ffn[idx], r = _quantize_linear_or_row(sub); replaced += r
    return replaced
