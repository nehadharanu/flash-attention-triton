"""Test helpers.

The comparison strategy is the important design decision here. Comparing an fp16
kernel against an fp16 reference with a fixed atol is fragile: both are wrong, and
the tolerance ends up encoding whatever error the reference happened to have.

Instead we compute a *ground truth* in fp64 and measure how far each fp16
implementation lands from it. The Triton kernel passes if its error is no worse
than a small multiple of the error the naive fp16 implementation already incurs.
That directly expresses the claim we actually care about -- "the kernel is as
accurate as ordinary fp16 attention" -- and it scales correctly with sequence
length, where accumulated softmax error naturally grows.
"""

import torch

from flash_attn_triton.reference import naive_attention

# How much worse than the naive fp16 baseline the kernel may be. FlashAttention
# is usually *more* accurate than naive fp16 (fp32 accumulators throughout), so
# a factor of 2 is generous but still catches real bugs.
ERROR_RATIO_TOLERANCE = 2.0
# Absolute floor, for cases where the baseline error is essentially zero and the
# ratio becomes meaningless.
ABSOLUTE_FLOOR = 2e-3


def make_qkv(batch, heads, seqlen, head_dim, dtype=torch.float16, seqlen_k=None,
             requires_grad=False, device="cuda", std=0.5, kv_heads=None):
    """Random Q/K/V. std=0.5 keeps pre-softmax scores in a realistic range.

    kv_heads < heads produces a grouped-query shape; None means ordinary MHA.
    """
    seqlen_k = seqlen_k if seqlen_k is not None else seqlen
    kv_heads = kv_heads if kv_heads is not None else heads
    shapes = [
        (batch, heads, seqlen, head_dim),
        (batch, kv_heads, seqlen_k, head_dim),
        (batch, kv_heads, seqlen_k, head_dim),
    ]
    return tuple(
        torch.empty(s, dtype=dtype, device=device)
        .normal_(mean=0.0, std=std)
        .requires_grad_(requires_grad)
        for s in shapes
    )


def max_abs_error(a, b):
    return (a.float() - b.float()).abs().max().item()


def assert_no_worse_than_naive(name, triton_out, ref_fp64, q, k, v, causal, sm_scale):
    """Assert the Triton result is at least as accurate as naive fp16 attention."""
    baseline = naive_attention(q, k, v, causal=causal, sm_scale=sm_scale)

    err_triton = max_abs_error(triton_out, ref_fp64)
    err_naive = max_abs_error(baseline, ref_fp64)
    budget = max(ERROR_RATIO_TOLERANCE * err_naive, ABSOLUTE_FLOOR)

    assert torch.isfinite(triton_out.float()).all(), f"{name}: output contains NaN/Inf"
    assert err_triton <= budget, (
        f"{name}: max abs error {err_triton:.3e} exceeds budget {budget:.3e} "
        f"(naive fp16 baseline error {err_naive:.3e})"
    )


def assert_grad_no_worse_than_naive(name, tri_grad, ref_grad_fp64, naive_grad):
    err_triton = max_abs_error(tri_grad, ref_grad_fp64)
    err_naive = max_abs_error(naive_grad, ref_grad_fp64)
    budget = max(ERROR_RATIO_TOLERANCE * err_naive, ABSOLUTE_FLOOR)

    assert torch.isfinite(tri_grad.float()).all(), f"{name}: gradient contains NaN/Inf"
    assert err_triton <= budget, (
        f"{name}: max abs error {err_triton:.3e} exceeds budget {budget:.3e} "
        f"(naive fp16 baseline error {err_naive:.3e})"
    )
