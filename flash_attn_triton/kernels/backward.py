"""FlashAttention backward pass as Triton kernels.

Gradients are derived from first principles in docs/DERIVATION.md; the result is:

    P_ij  = exp(S_ij - L_i)                 (recomputed, never stored)
    dV_j  = sum_i P_ij * dO_i
    dP_ij = dO_i . V_j
    D_i   = sum_d O_id * dO_id  =  sum_j P_ij * dP_ij
    dS_ij = P_ij * (dP_ij - D_i)
    dQ_i  = scale * sum_j dS_ij * K_j
    dK_j  = scale * sum_i dS_ij * Q_i

The row constant D_i is what makes the backward pass tractable: it collapses the
softmax Jacobian (a full N x N term per row) into a single scalar per row, so no
N x N intermediate is ever needed here either.

Work partitioning
-----------------
dQ and dK/dV want to be reduced along opposite axes: dK_j/dV_j sum over queries i,
dQ_i sums over keys j. Doing all three in one kernel forces one of the reductions
to cross thread blocks, which means atomic adds -- non-deterministic, and slow in
fp16. Instead we run two kernels:

    _attn_bwd_dkdv : one program per K/V block, loops over Q blocks
    _attn_bwd_dq   : one program per Q block,   loops over K/V blocks

Each recomputes S and P for the tiles it touches. That doubles the score FLOPs
relative to a fused version, but the whole point of the algorithm is that FLOPs
are cheap and HBM traffic is not.
"""

import triton
import triton.language as tl

# Must be tl.constexpr: @triton.jit functions can only close over constexpr globals.
LOG2_E = tl.constexpr(1.4426950408889634)


@triton.jit
def _attn_bwd_preprocess(
    Out,
    DO,
    Delta,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_db, stride_dh, stride_dm,
    H,
    M,
    HEAD_DIM,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    """Compute D_i = rowsum(O_i * dO_i), one value per query position.

    Cheap (it touches O and dO once each, no matmul) and it saves both backward
    kernels from recomputing the same reduction on every tile.
    """
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H
    off_h = off_bh % H

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < M
    mask_d = offs_d < HEAD_DIM
    mask = mask_m[:, None] if EVEN_D else (mask_m[:, None] & mask_d[None, :])

    o_ptrs = (
        Out + off_b * stride_ob + off_h * stride_oh
        + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    )
    do_ptrs = (
        DO + off_b * stride_dob + off_h * stride_doh
        + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod
    )

    o = tl.load(o_ptrs, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(do_ptrs, mask=mask, other=0.0).to(tl.float32)
    delta = tl.sum(o * do, axis=1)

    tl.store(
        Delta + off_b * stride_db + off_h * stride_dh + offs_m * stride_dm,
        delta,
        mask=mask_m,
    )


@triton.jit
def _attn_bwd_dkdv(
    Q,
    K,
    V,
    DO,
    DK,
    DV,
    Lse,
    Delta,
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    stride_lb, stride_lh, stride_lm,
    H_KV,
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
    """One program owns a K/V block and accumulates its dK and dV over all queries.

    Under grouped-query attention a single K/V head is read by GROUP query heads,
    so dK_j and dV_j are sums over all of them. This program is indexed by the *K/V*
    head and loops over its group internally, which keeps the entire reduction inside
    one program -- no atomics, and bitwise-reproducible results, exactly as in the
    MHA case. Indexing by query head instead would split the reduction across GROUP
    programs and force `atomic_add`, which is the trade the two-kernel split in
    docs/DERIVATION.md section 3 exists to avoid.

    The cost is parallelism: the grid's second dimension is batch * H_KV rather than
    batch * H_Q, so GQA launches GROUP times fewer programs, each doing GROUP times
    more work. K and V are loaded once and reused across the whole group, which is
    where the bandwidth saving comes from.
    """
    start_n = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H_KV
    off_h_kv = off_bh % H_KV

    k_base = K + off_b * stride_kb + off_h_kv * stride_kh
    v_base = V + off_b * stride_vb + off_h_kv * stride_vh

    offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_n = offs_n < N
    mask_d = offs_d < HEAD_DIM
    kv_mask = mask_n[:, None] if EVEN_D else (mask_n[:, None] & mask_d[None, :])

    k = tl.load(
        k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        mask=kv_mask, other=0.0,
    )
    v = tl.load(
        v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        mask=kv_mask, other=0.0,
    )

    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    # Under causal masking, key block n is invisible to every query below it, so
    # start the query loop at the diagonal. BLOCK_M == BLOCK_N keeps this aligned.
    lo = start_n * BLOCK_N if IS_CAUSAL else 0

    # Outer loop over the query heads sharing this K/V head. GROUP is constexpr, so
    # for MHA (GROUP == 1) this unrolls away entirely and the kernel is identical to
    # the pre-GQA version.
    for g in tl.static_range(GROUP):
        off_h_q = off_h_kv * GROUP + g

        q_base = Q + off_b * stride_qb + off_h_q * stride_qh
        do_base = DO + off_b * stride_dob + off_h_q * stride_doh
        l_base = Lse + off_b * stride_lb + off_h_q * stride_lh
        d_base = Delta + off_b * stride_lb + off_h_q * stride_lh

        for start_m in range(lo, M, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            qdo_mask = mask_m[:, None] if EVEN_D else (mask_m[:, None] & mask_d[None, :])

            q = tl.load(
                q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=qdo_mask, other=0.0,
            )
            do = tl.load(
                do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
                mask=qdo_mask, other=0.0,
            )
            lse = tl.load(l_base + offs_m * stride_lm, mask=mask_m, other=0.0)
            delta = tl.load(d_base + offs_m * stride_lm, mask=mask_m, other=0.0)

            # ---- recompute P for this tile from the stored logsumexp
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            p = tl.math.exp2((qk - lse[:, None]) * LOG2_E)

            valid = mask_m[:, None] & mask_n[None, :]
            if IS_CAUSAL:
                valid = valid & (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(valid, p, 0.0)

            # dV_j = sum_i P_ij dO_i
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)

            # dS_ij = P_ij (dP_ij - D_i),  dP_ij = dO_i . V_j
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            ds = tl.where(valid, ds, 0.0)

            # dK_j = scale * sum_i dS_ij Q_i
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

    dk *= sm_scale

    tl.store(
        DK + off_b * stride_dkb + off_h_kv * stride_dkh
        + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk.to(DK.dtype.element_ty),
        mask=kv_mask,
    )
    tl.store(
        DV + off_b * stride_dvb + off_h_kv * stride_dvh
        + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv.to(DV.dtype.element_ty),
        mask=kv_mask,
    )


@triton.jit
def _attn_bwd_dq(
    Q,
    K,
    V,
    DO,
    DQ,
    Lse,
    Delta,
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dqb, stride_dqh, stride_dqm, stride_dqd,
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
    """One program owns a Q block and accumulates its dQ over all keys.

    dQ_i depends on exactly one K/V head, so GQA needs nothing more here than a
    remapped head index -- unlike dK/dV above, no reduction crosses heads.
    """
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H
    off_h = off_bh % H
    off_h_kv = off_h // GROUP

    q_base = Q + off_b * stride_qb + off_h * stride_qh
    k_base = K + off_b * stride_kb + off_h_kv * stride_kh
    v_base = V + off_b * stride_vb + off_h_kv * stride_vh
    do_base = DO + off_b * stride_dob + off_h * stride_doh
    l_base = Lse + off_b * stride_lb + off_h * stride_lh
    d_base = Delta + off_b * stride_lb + off_h * stride_lh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < M
    mask_d = offs_d < HEAD_DIM
    q_mask = mask_m[:, None] if EVEN_D else (mask_m[:, None] & mask_d[None, :])

    q = tl.load(
        q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=q_mask, other=0.0,
    )
    do = tl.load(
        do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
        mask=q_mask, other=0.0,
    )
    lse = tl.load(l_base + offs_m * stride_lm, mask=mask_m, other=0.0)
    delta = tl.load(d_base + offs_m * stride_lm, mask=mask_m, other=0.0)

    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    hi = tl.minimum(N, (start_m + 1) * BLOCK_M) if IS_CAUSAL else N

    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        kv_mask = mask_n[:, None] if EVEN_D else (mask_n[:, None] & mask_d[None, :])

        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=kv_mask, other=0.0,
        )
        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=kv_mask, other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)) * sm_scale
        p = tl.math.exp2((qk - lse[:, None]) * LOG2_E)

        valid = mask_m[:, None] & mask_n[None, :]
        if IS_CAUSAL:
            valid = valid & (offs_m[:, None] >= offs_n[None, :])
        p = tl.where(valid, p, 0.0)

        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        ds = tl.where(valid, ds, 0.0)

        # dQ_i = scale * sum_j dS_ij K_j
        dq += tl.dot(ds.to(k.dtype), k)

    dq *= sm_scale

    tl.store(
        DQ + off_b * stride_dqb + off_h * stride_dqh
        + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
        dq.to(DQ.dtype.element_ty),
        mask=q_mask,
    )
