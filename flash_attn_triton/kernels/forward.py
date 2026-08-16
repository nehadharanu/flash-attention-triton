"""FlashAttention forward pass as a Triton kernel.

The kernel computes, for each query block, the exact softmax attention output
without ever materialising the full N x N score matrix. It streams K/V tiles
through on-chip SRAM and maintains a running max and running sum so that the
softmax normalisation can be corrected incrementally (the "online softmax" of
Milakov & Gimelshein, adapted to a matrix output by Dao et al.).

Notation inside the kernel
--------------------------
    q      : (BLOCK_M, BLOCK_D)  query tile, resident for the whole loop
    k, v   : (BLOCK_N, BLOCK_D)  key/value tiles, streamed
    m_i    : (BLOCK_M,)          running row max, in *base-2* units
    l_i    : (BLOCK_M,)          running row sum of exp2(s - m_i)
    acc    : (BLOCK_M, BLOCK_D)  running unnormalised output, fp32

Base-2 trick
------------
Rather than exp(x) we use exp2(x * log2(e)), folding log2(e) into the score
scale. exp2 maps to a single hardware instruction (ex2.approx.f32) on NVIDIA
GPUs, whereas exp costs an extra multiply. The saved log-sum-exp is converted
back to natural log at the end so the backward pass and any external consumer
see a standard logsumexp.
"""

import triton
import triton.language as tl

# These must be tl.constexpr, not plain Python floats: a @triton.jit function can
# only close over globals that are already constexpr.
LOG2_E = tl.constexpr(1.4426950408889634)  # log2(e)
LN_2 = tl.constexpr(0.6931471805599453)  # ln(2)

# Sentinel used to initialise the running max. A finite value (rather than -inf)
# keeps rows that end up fully masked -- padding rows past the end of the
# sequence -- from producing (-inf) - (-inf) = NaN. Those rows are discarded by
# the masked store anyway, but NaNs are easier to avoid than to debug.
NEG_LARGE = tl.constexpr(-1.0e30)


@triton.jit
def _attn_fwd_kernel(
    Q,
    K,
    V,
    Out,
    Lse,
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_lb, stride_lh, stride_lm,
    H,
    M,
    N,
    HEAD_DIM,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    EVEN_D: tl.constexpr,
    GROUP: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H
    off_h = off_bh % H
    # Grouped-query attention: GROUP consecutive query heads share one K/V head.
    # GROUP == 1 is ordinary MHA and this is an exact no-op.
    off_h_kv = off_h // GROUP

    q_base = Q + off_b * stride_qb + off_h * stride_qh
    k_base = K + off_b * stride_kb + off_h_kv * stride_kh
    v_base = V + off_b * stride_vb + off_h_kv * stride_vh
    o_base = Out + off_b * stride_ob + off_h * stride_oh
    l_base = Lse + off_b * stride_lb + off_h * stride_lh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    mask_m = offs_m < M
    mask_d = offs_d < HEAD_DIM

    # ---- load the query tile once; it stays in registers/SRAM for the whole loop
    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    if EVEN_D:
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
    else:
        q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], NEG_LARGE, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    qk_scale = sm_scale * LOG2_E

    # For causal attention a query at position i can only see keys j <= i, so the
    # whole upper-right triangle of key blocks is skipped outright -- this is where
    # roughly half the work disappears, not just half the values.
    if IS_CAUSAL:
        hi = tl.minimum(N, (start_m + 1) * BLOCK_M)
    else:
        hi = N

    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n_cur = start_n + offs_n
        mask_n = offs_n_cur < N

        k_ptrs = k_base + offs_n_cur[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = v_base + offs_n_cur[:, None] * stride_vn + offs_d[None, :] * stride_vd
        if EVEN_D:
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            k = tl.load(k_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        # scores for this tile, already in base-2 units
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        qk = tl.where(mask_n[None, :], qk, float("-inf"))
        if IS_CAUSAL:
            qk = tl.where(offs_m[:, None] >= offs_n_cur[None, :], qk, float("-inf"))

        # ---- online softmax rescale
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)

        # alpha corrects everything accumulated so far for the new, larger max
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    # A fully masked row would divide by zero; those rows are never stored, but
    # guard anyway so no NaN can leak into the output tile.
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_safe[:, None]

    # logsumexp back in natural log, for the backward pass to recompute P from.
    lse = m_i * LN_2 + tl.log(l_safe)
    tl.store(l_base + offs_m * stride_lm, lse, mask=mask_m)

    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    if EVEN_D:
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=mask_m[:, None])
    else:
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])
