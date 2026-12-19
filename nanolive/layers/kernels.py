"""Zero-copy KV scatter and O(1) temporal RoPE rewind kernels (Triton + CPU fallback)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _scatter_kv_chunk_kernel(
        kv_ptr, k_ptr, v_ptr, offset_ptr,
        stride_kv_pair, stride_kv_b, stride_kv_s, stride_kv_h,
        stride_k_b, stride_k_s, stride_k_h,
        stride_v_b, stride_v_s, stride_v_h,
        num_heads: tl.constexpr, head_dim: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_t, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        dst_s = tl.load(offset_ptr + pid_b) + pid_t
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim

        k_in = tl.load(k_ptr + pid_b * stride_k_b + pid_t * stride_k_s + pid_h * stride_k_h + offs_d, mask=mask_d, other=0.0)
        v_in = tl.load(v_ptr + pid_b * stride_v_b + pid_t * stride_v_s + pid_h * stride_v_h + offs_d, mask=mask_d, other=0.0)

        dst_base = pid_b * stride_kv_b + dst_s * stride_kv_s + pid_h * stride_kv_h + offs_d
        tl.store(kv_ptr + dst_base, k_in, mask=mask_d)
        tl.store(kv_ptr + stride_kv_pair + dst_base, v_in, mask=mask_d)

    @triton.jit
    def _amax_scale_kernel(x_ptr, scale_ptr, n_elements, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs, mask=offs < n_elements, other=0.0).to(tl.float32)
        tl.atomic_max(scale_ptr, tl.max(tl.abs(x), axis=0) / 448.0)

    @triton.jit
    def _quant_fp8_kernel(x_ptr, out_ptr, scale_ptr, n_elements, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        inv_s = 1.0 / tl.load(scale_ptr)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv), mask=mask)


def quantize_fp8_dynamic(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-intermediate 2-kernel Triton BF16/FP16 -> FP8 dynamic quantization."""
    if x_2d.is_cuda and _HAS_TRITON:
        x_c = x_2d.contiguous()
        n = x_c.numel()
        scale = torch.full((1,), 1e-12, dtype=torch.float32, device=x_c.device)
        out = torch.empty(x_c.shape, dtype=torch.float8_e4m3fn, device=x_c.device)
        grid = (triton.cdiv(n, 4096),)
        _amax_scale_kernel[grid](x_c, scale, n, BLOCK=4096)
        _quant_fp8_kernel[grid](x_c, out, scale, n, BLOCK=4096)
        return out, scale
    scale = (x_2d.abs().amax().float() / 448.0).clamp(min=1e-12).reshape(1)
    return (x_2d.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), scale


def scatter_kv_chunk(
    kv_buf: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, write_offset: torch.Tensor,
) -> None:
    """Write ``k_new`` and ``v_new`` in-place into static slab ``kv_buf``."""
    b, l_chunk, h, d = k_new.shape
    if l_chunk == 0:
        return
    if kv_buf.is_cuda and _HAS_TRITON:
        k_c, v_c = k_new.contiguous(), v_new.contiguous()
        _scatter_kv_chunk_kernel[(l_chunk, b, h)](
            kv_buf, k_c, v_c, write_offset,
            kv_buf.stride(0), kv_buf.stride(1), kv_buf.stride(2), kv_buf.stride(3),
            k_c.stride(0), k_c.stride(1), k_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            num_heads=h, head_dim=d, BLOCK_D=triton.next_power_of_2(d),
        )
        return

    # Pure-PyTorch zero-sync fallback (CPU / non-Triton) using tensor index_copy_.
    rel = torch.arange(l_chunk, dtype=torch.long, device=kv_buf.device)
    for bi in range(b):
        idx = write_offset[bi].to(torch.long) + rel
        kv_buf[0, bi].index_copy_(0, idx, k_new[bi])
        kv_buf[1, bi].index_copy_(0, idx, v_new[bi])


def rope_rewind_temporal_(
    k_buf: torch.Tensor,
    start_slot: int,
    num_slots: int,
    delta_frames: int,
    freqs_t: torch.Tensor,
) -> None:
    """In-place O(1) backward temporal phase shift on post-RoPE cached keys.

    Shifts temporal coordinates of ``k_buf[:, start_slot:start_slot+num_slots]``
    backward by ``delta_frames`` while keeping spatial H/W RoPE channels untouched:
        ``(x * exp(i * theta * t)) * exp(-i * theta * delta) = x * exp(i * theta * (t - delta))``

    Args:
        k_buf: ``[B, total_slots, H, D]`` cached key tensor (post-RoPE).
        start_slot: Start token index (typically ``sink_tokens`` to protect sinks).
        num_slots: Number of ring tokens to phase-shift.
        delta_frames: Positive integer number of frames to rewind.
        freqs_t: ``[max_seq_len, c_t]`` complex temporal RoPE table.
    """
    if num_slots <= 0 or delta_frames == 0:
        return
    if delta_frames < 0 or delta_frames >= freqs_t.shape[0]:
        raise ValueError(f"delta_frames={delta_frames} out of bounds for freqs_t len {freqs_t.shape[0]}")

    c_t = freqs_t.shape[1]
    t_dim = c_t * 2
    target = k_buf[:, start_slot : start_slot + num_slots, :, :t_dim]
    orig_dtype = target.dtype

    # exp(-i * theta * delta) == conj(freqs_t[delta])
    phase_inv = torch.conj(freqs_t[delta_frames]).to(device=k_buf.device)  # [c_t] complex128
    k_complex = torch.view_as_complex(
        target.to(torch.float64).reshape(k_buf.shape[0], num_slots, k_buf.shape[2], c_t, 2)
    )
    shifted = torch.view_as_real(k_complex * phase_inv.view(1, 1, 1, c_t)).flatten(-2)
    target.copy_(shifted.to(orig_dtype))
