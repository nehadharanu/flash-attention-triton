"""User-facing API: a torch.autograd.Function wrapping the Triton kernels.

    from flash_attn_triton import flash_attention
    out = flash_attention(q, k, v, causal=True)

Tensors are (batch, heads, seqlen, head_dim), matching torch's
scaled_dot_product_attention layout.
"""

import math

import torch
import triton

from .kernels import (
    _attn_bwd_dkdv,
    _attn_bwd_dq,
    _attn_bwd_preprocess,
    _attn_fwd_kernel,
)
from .utils import backward_config, forward_config, next_power_of_two

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
MAX_HEAD_DIM = 128


def _check_inputs(q, k, v, causal):
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("flash_attention requires CUDA tensors")
    if q.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"dtype {q.dtype} not supported; use float16 or bfloat16. "
            "fp32 would not use the tensor cores the tiling is built around."
        )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError("q, k and v must share a dtype")
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("expected 4D tensors of shape (batch, heads, seqlen, head_dim)")

    b, h, m, d = q.shape
    if k.shape[0] != b or v.shape[0] != b:
        raise ValueError("q, k and v must agree on batch size")
    if k.shape[1] != v.shape[1]:
        raise ValueError(
            f"k and v must have the same head count; got {k.shape[1]} and {v.shape[1]}"
        )
    h_kv = k.shape[1]
    if h % h_kv != 0:
        # GQA groups query heads evenly across KV heads. A non-divisor would leave
        # some KV head serving a different number of queries, which is not GQA.
        raise ValueError(
            f"query head count {h} must be divisible by key/value head count {h_kv} "
            "(grouped-query attention requires equal-sized groups)"
        )
    if k.shape[2] != v.shape[2]:
        raise ValueError("k and v must have the same sequence length")
    if k.shape[3] != d or v.shape[3] != d:
        raise ValueError("q, k and v must have the same head_dim")
    if d > MAX_HEAD_DIM:
        raise ValueError(f"head_dim {d} exceeds the supported maximum of {MAX_HEAD_DIM}")
    if causal and k.shape[2] != m:
        # Cross-length causal masking is ambiguous (top-left vs bottom-right
        # alignment). Rather than pick silently, refuse.
        raise ValueError(
            "causal=True requires equal query and key sequence lengths; "
            f"got {m} and {k.shape[2]}"
        )


def _as_last_dim_contiguous(t):
    """Kernels index with explicit strides, but assume head_dim is the fast axis."""
    return t if t.stride(-1) == 1 else t.contiguous()


class _FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, sm_scale):
        _check_inputs(q, k, v, causal)
        q, k, v = (_as_last_dim_contiguous(t) for t in (q, k, v))

        b, h, m, d = q.shape
        h_kv = k.shape[1]
        group = h // h_kv
        n = k.shape[2]
        if sm_scale is None:
            sm_scale = 1.0 / math.sqrt(d)

        out = torch.empty_like(q)
        # logsumexp per query row, kept in fp32 -- the backward pass recomputes P
        # from it, so precision here directly limits gradient accuracy.
        lse = torch.empty((b, h, m), device=q.device, dtype=torch.float32)

        block_d = next_power_of_two(d)
        block_m, block_n, num_warps, num_stages = forward_config(d, q.element_size())

        grid = (triton.cdiv(m, block_m), b * h)
        _attn_fwd_kernel[grid](
            q, k, v, out, lse,
            sm_scale,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *out.stride(),
            *lse.stride(),
            h, m, n, d,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            IS_CAUSAL=causal,
            EVEN_D=(block_d == d),
            GROUP=group,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        ctx.save_for_backward(q, k, v, out, lse)
        ctx.sm_scale = sm_scale
        ctx.causal = causal
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse = ctx.saved_tensors
        sm_scale, causal = ctx.sm_scale, ctx.causal

        do = _as_last_dim_contiguous(do)
        b, h, m, d = q.shape
        h_kv = k.shape[1]
        group = h // h_kv
        n = k.shape[2]

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        # D_i = rowsum(O_i * dO_i); same layout as lse so it can reuse its strides.
        delta = torch.empty_like(lse)

        block_d = next_power_of_two(d)
        block_m, block_n, num_warps, num_stages = backward_config(d, q.element_size())
        even_d = block_d == d

        pre_block_m = 128
        _attn_bwd_preprocess[(triton.cdiv(m, pre_block_m), b * h)](
            out, do, delta,
            *out.stride(),
            *do.stride(),
            *delta.stride(),
            h, m, d,
            BLOCK_M=pre_block_m,
            BLOCK_D=block_d,
            EVEN_D=even_d,
            num_warps=4,
        )

        _attn_bwd_dkdv[(triton.cdiv(n, block_n), b * h_kv)](
            q, k, v, do, dk, dv, lse, delta,
            sm_scale,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *do.stride(),
            *dk.stride(),
            *dv.stride(),
            *lse.stride(),
            h_kv, m, n, d,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            IS_CAUSAL=causal,
            EVEN_D=even_d,
            GROUP=group,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        _attn_bwd_dq[(triton.cdiv(m, block_m), b * h)](
            q, k, v, do, dq, lse, delta,
            sm_scale,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *do.stride(),
            *dq.stride(),
            *lse.stride(),
            h, m, n, d,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            IS_CAUSAL=causal,
            EVEN_D=even_d,
            GROUP=group,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        # gradients for (q, k, v, causal, sm_scale)
        return dq, dk, dv, None, None


def flash_attention(q, k, v, causal=False, sm_scale=None):
    """Memory-efficient exact attention.

    Args:
        q, k, v: (batch, heads, seqlen, head_dim), fp16 or bf16, on CUDA.
            head_dim <= 128. Query and key lengths may differ unless causal.
        causal: apply a lower-triangular mask (requires equal q/k lengths).
        sm_scale: score scale; defaults to 1/sqrt(head_dim).

    Returns:
        Tensor of q's shape and dtype.
    """
    return _FlashAttention.apply(q, k, v, causal, sm_scale)
