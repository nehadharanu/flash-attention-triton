"""Grouped-query attention: forward and gradients across head-group ratios.

GQA lets several query heads share one K/V head. The correctness question it
raises is entirely about the backward pass: dK_j and dV_j become sums over every
query head in the group, so a kernel that gets the forward right can still silently
drop or double-count group members in the gradient. These tests therefore weight
the backward heavily, and check the MHA case (group == 1) alongside, since that
path must remain bit-identical in behaviour to the pre-GQA kernel.
"""

import pytest
import torch

from flash_attn_triton import flash_attention, naive_attention
from flash_attn_triton.reference import expand_kv_heads
from tests.common import (
    assert_grad_no_worse_than_naive,
    assert_no_worse_than_naive,
    make_qkv,
    max_abs_error,
)
from tests.conftest import supports_bf16

# (query heads, kv heads). Includes the two ratios that matter in practice --
# Llama-2-70B and Llama-3-8B are both 8 query heads per KV head -- plus MQA
# (a single shared KV head) and MHA (no sharing) as the boundary cases.
HEAD_RATIOS = [(8, 8), (8, 4), (8, 2), (8, 1), (32, 4)]


def _fp64_grads(q, k, v, do, causal, sm_scale=None):
    qd = q.detach().double().requires_grad_(True)
    kd = k.detach().double().requires_grad_(True)
    vd = v.detach().double().requires_grad_(True)
    out = naive_attention(qd, kd, vd, causal=causal, sm_scale=sm_scale)
    out.backward(do.detach().double())
    return out.detach(), qd.grad, kd.grad, vd.grad


def _grads(fn, q, k, v, do, **kwargs):
    q = q.detach().requires_grad_(True)
    k = k.detach().requires_grad_(True)
    v = v.detach().requires_grad_(True)
    out = fn(q, k, v, **kwargs)
    out.backward(do)
    return out.detach(), q.grad, k.grad, v.grad


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("h_q,h_kv", HEAD_RATIOS)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gqa_forward(h_q, h_kv, head_dim, causal):
    q, k, v = make_qkv(2, h_q, 256, head_dim, kv_heads=h_kv)
    out = flash_attention(q, k, v, causal=causal)
    ref = naive_attention(q.double(), k.double(), v.double(), causal=causal)

    assert out.shape == q.shape
    assert_no_worse_than_naive(
        f"gqa fwd {h_q}:{h_kv} d={head_dim} causal={causal}",
        out, ref.to(out.dtype), q, k, v, causal, None,
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("h_q,h_kv", HEAD_RATIOS)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gqa_backward(h_q, h_kv, head_dim, causal):
    q, k, v = make_qkv(2, h_q, 256, head_dim, kv_heads=h_kv)
    do = torch.randn_like(q)

    _, dq_t, dk_t, dv_t = _grads(flash_attention, q, k, v, do, causal=causal)
    _, dq_n, dk_n, dv_n = _grads(naive_attention, q, k, v, do, causal=causal)
    _, dq_r, dk_r, dv_r = _fp64_grads(q, k, v, do, causal)

    label = f"gqa bwd {h_q}:{h_kv} d={head_dim} causal={causal}"
    assert dk_t.shape == k.shape and dv_t.shape == v.shape
    for name, tri, ref, naive in (
        ("dq", dq_t, dq_r, dq_n),
        ("dk", dk_t, dk_r, dk_n),
        ("dv", dv_t, dv_r, dv_n),
    ):
        assert_grad_no_worse_than_naive(f"{label} {name}", tri, ref.to(tri.dtype), naive)


@pytest.mark.parametrize("seqlen", [1, 17, 100, 255])
def test_gqa_non_multiple_of_block(seqlen):
    """Group accumulation must not disturb the ragged-tail masking."""
    q, k, v = make_qkv(1, 8, seqlen, 64, kv_heads=2)
    do = torch.randn_like(q)

    _, dq_t, dk_t, dv_t = _grads(flash_attention, q, k, v, do, causal=True)
    _, dq_n, dk_n, dv_n = _grads(naive_attention, q, k, v, do, causal=True)
    _, dq_r, dk_r, dv_r = _fp64_grads(q, k, v, do, True)

    for name, tri, ref, naive in (
        ("dq", dq_t, dq_r, dq_n),
        ("dk", dk_t, dk_r, dk_n),
        ("dv", dv_t, dv_r, dv_n),
    ):
        assert_grad_no_worse_than_naive(f"gqa N={seqlen} {name}", tri,
                                        ref.to(tri.dtype), naive)


def test_gqa_equals_expanded_mha():
    """GQA must be exactly MHA on broadcast K/V, not merely close to it.

    This is the sharpest available check on the group reduction: run the same
    problem through the kernel twice -- once with grouped K/V, once with K/V
    already expanded to full head count -- and the outputs must agree far more
    tightly than either agrees with fp64, since both take the same code path
    with the same tile ordering.
    """
    torch.manual_seed(0)
    q, k, v = make_qkv(2, 8, 256, 64, kv_heads=2)
    k_exp, v_exp = expand_kv_heads(q, k, v)

    out_gqa = flash_attention(q, k, v, causal=True)
    out_mha = flash_attention(q, k_exp, v_exp, causal=True)

    err = max_abs_error(out_gqa, out_mha)
    assert err < 1e-6, f"GQA and expanded-MHA forward disagree by {err:.3e}"

    # dK/dV are summed over the group in GQA and produced per-head in MHA, so the
    # expanded gradient must be summed back down before comparing.
    do = torch.randn_like(q)
    _, _, dk_g, dv_g = _grads(flash_attention, q, k, v, do, causal=True)
    _, _, dk_m, dv_m = _grads(flash_attention, q, k_exp, v_exp, do, causal=True)

    group = q.shape[1] // k.shape[1]
    dk_m = dk_m.view(dk_m.shape[0], k.shape[1], group, *dk_m.shape[2:]).sum(dim=2)
    dv_m = dv_m.view(dv_m.shape[0], k.shape[1], group, *dv_m.shape[2:]).sum(dim=2)

    # Tolerance is looser than the forward: the two paths accumulate the group in a
    # different order, and fp16 addition is not associative.
    for name, a, b in (("dk", dk_g, dk_m), ("dv", dv_g, dv_m)):
        err = max_abs_error(a, b)
        assert err < 5e-3, f"GQA {name} disagrees with summed expanded-MHA by {err:.3e}"


def test_mha_still_works_unchanged():
    """group == 1 must remain a no-op path."""
    q, k, v = make_qkv(2, 4, 256, 64, kv_heads=4)
    out = flash_attention(q, k, v, causal=True)
    ref = naive_attention(q.double(), k.double(), v.double(), causal=True)
    assert_no_worse_than_naive("mha regression", out, ref.to(out.dtype),
                               q, k, v, True, None)


@pytest.mark.skipif(not supports_bf16(), reason="bf16 requires sm_80+")
def test_gqa_bf16():
    q, k, v = make_qkv(2, 8, 256, 64, dtype=torch.bfloat16, kv_heads=2)
    out = flash_attention(q, k, v, causal=True)
    ref = naive_attention(q.double(), k.double(), v.double(), causal=True)
    assert_no_worse_than_naive("gqa bf16", out, ref.to(out.dtype),
                               q, k, v, True, None)


def test_indivisible_head_counts_rejected():
    """7 query heads over 2 KV heads is not a valid grouping; refuse rather than
    silently truncate."""
    q, k, v = make_qkv(1, 7, 128, 64, kv_heads=1)
    k = k.repeat(1, 2, 1, 1)  # 2 kv heads, 7 query heads -> not divisible
    v = v.repeat(1, 2, 1, 1)
    with pytest.raises(ValueError, match="divisible"):
        flash_attention(q, k, v, causal=False)


def test_mismatched_kv_head_counts_rejected():
    q, k, v = make_qkv(1, 8, 128, 64, kv_heads=2)
    v = v[:, :1]
    with pytest.raises(ValueError, match="same head count"):
        flash_attention(q, k, v, causal=False)
