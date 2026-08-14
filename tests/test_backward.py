"""Backward-pass correctness: dQ, dK, dV against fp64 autograd."""

import pytest
import torch

from flash_attn_triton import flash_attention, naive_attention
from tests.common import (
    assert_grad_no_worse_than_naive,
    make_qkv,
    max_abs_error,
)
from tests.conftest import supports_bf16


def _grads(fn, q, k, v, do, **kwargs):
    q = q.detach().requires_grad_(True)
    k = k.detach().requires_grad_(True)
    v = v.detach().requires_grad_(True)
    out = fn(q, k, v, **kwargs)
    out.backward(do)
    return out.detach(), q.grad, k.grad, v.grad


def _fp64_grads(q, k, v, do, causal, sm_scale=None):
    qd = q.detach().double().requires_grad_(True)
    kd = k.detach().double().requires_grad_(True)
    vd = v.detach().double().requires_grad_(True)
    out = naive_attention(qd, kd, vd, causal=causal, sm_scale=sm_scale)
    out.backward(do.detach().double())
    return out.detach(), qd.grad, kd.grad, vd.grad


def _compare(label, q, k, v, do, causal, sm_scale=None):
    _, dq_t, dk_t, dv_t = _grads(
        flash_attention, q, k, v, do, causal=causal, sm_scale=sm_scale
    )
    _, dq_n, dk_n, dv_n = _grads(
        naive_attention, q, k, v, do, causal=causal, sm_scale=sm_scale
    )
    _, dq_r, dk_r, dv_r = _fp64_grads(q, k, v, do, causal, sm_scale)

    for name, tri, ref, naive in (
        ("dq", dq_t, dq_r, dq_n),
        ("dk", dk_t, dk_r, dk_n),
        ("dv", dv_t, dv_r, dv_n),
    ):
        assert_grad_no_worse_than_naive(f"{label} {name}", tri, ref.to(tri.dtype), naive)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seqlen", [128, 256, 1024])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
def test_backward_matches_reference(seqlen, head_dim, causal):
    q, k, v = make_qkv(2, 4, seqlen, head_dim)
    do = torch.randn_like(q)
    _compare(f"bwd seqlen={seqlen} d={head_dim} causal={causal}", q, k, v, do, causal)


@pytest.mark.parametrize("seqlen", [1, 17, 63, 100, 255, 513])
def test_backward_non_multiple_of_block(seqlen):
    q, k, v = make_qkv(1, 2, seqlen, 64)
    do = torch.randn_like(q)
    for causal in (False, True):
        _compare(f"bwd ragged seqlen={seqlen} causal={causal}", q, k, v, do, causal)


@pytest.mark.parametrize("head_dim", [16, 40, 72, 96])
def test_backward_odd_head_dims(head_dim):
    q, k, v = make_qkv(1, 2, 256, head_dim)
    do = torch.randn_like(q)
    _compare(f"bwd d={head_dim}", q, k, v, do, False)


def test_backward_cross_attention_shapes():
    q, k, v = make_qkv(2, 3, 128, 64, seqlen_k=333)
    do = torch.randn_like(q)
    _compare("bwd cross-attn", q, k, v, do, False)


def test_backward_custom_scale():
    q, k, v = make_qkv(1, 2, 256, 64)
    do = torch.randn_like(q)
    _compare("bwd custom scale", q, k, v, do, False, sm_scale=0.137)


@pytest.mark.skipif(not supports_bf16(), reason="bf16 unsupported on this GPU")
def test_backward_bfloat16():
    q, k, v = make_qkv(2, 4, 512, 64, dtype=torch.bfloat16)
    do = torch.randn_like(q)
    _compare("bwd bf16", q, k, v, do, True)


def test_backward_is_deterministic():
    """The split-kernel design uses no atomics, so repeated runs must be bit-identical.
    This is the property a fused-with-atomics dQ accumulation would give up."""
    q, k, v = make_qkv(2, 4, 512, 64)
    do = torch.randn_like(q)

    first = _grads(flash_attention, q, k, v, do, causal=True)[1:]
    for _ in range(3):
        again = _grads(flash_attention, q, k, v, do, causal=True)[1:]
        for a, b in zip(first, again):
            assert torch.equal(a, b), "backward pass is not deterministic"


def test_gradcheck_style_finite_difference():
    """A directional finite-difference check, independent of the analytic
    reference: it validates the derivation itself, not just its transcription.

    Everything is done in fp64 on a small problem, with the Triton kernel's fp16
    gradient projected onto the same random direction.
    """
    torch.manual_seed(7)
    b, h, n, d = 1, 2, 64, 32
    q, k, v = make_qkv(b, h, n, d)
    do = torch.randn_like(q)

    _, dq, dk, dv = _grads(flash_attention, q, k, v, do, causal=True)

    # random unit-ish perturbation direction
    uq, uk, uv = (torch.randn_like(t) for t in (q, k, v))
    eps = 1e-2

    def loss(qq, kk, vv):
        out = naive_attention(
            qq.double(), kk.double(), vv.double(), causal=True
        )
        return (out * do.double()).sum()

    plus = loss(q + eps * uq, k + eps * uk, v + eps * uv)
    minus = loss(q - eps * uq, k - eps * uk, v - eps * uv)
    numeric = ((plus - minus) / (2 * eps)).item()

    analytic = (
        (dq.float() * uq.float()).sum()
        + (dk.float() * uk.float()).sum()
        + (dv.float() * uv.float()).sum()
    ).item()

    rel = abs(numeric - analytic) / max(abs(numeric), 1.0)
    assert rel < 0.05, f"directional derivative mismatch: {numeric=} {analytic=} {rel=}"


def test_grads_are_finite_under_extreme_scores():
    q, k, v = make_qkv(1, 2, 512, 64, std=6.0)
    do = torch.randn_like(q)
    _, dq, dk, dv = _grads(flash_attention, q, k, v, do, causal=True)
    for name, g in (("dq", dq), ("dk", dk), ("dv", dv)):
        assert torch.isfinite(g.float()).all(), f"{name} has NaN/Inf"


def test_causal_backward_respects_mask_structure():
    """Under causal masking dV_j = sum_{i>=j} P_ij dO_i, so zeroing dO for the
    first half of the queries must leave dV for the second half *bit-identical*
    (those keys are only ever reached by later queries), while changing dV for
    the first half."""
    q, k, v = make_qkv(1, 2, 256, 64)
    do = torch.randn_like(q)

    _, _, _, dv_full = _grads(flash_attention, q, k, v, do, causal=True)

    do_trunc = do.clone()
    do_trunc[:, :, :128, :] = 0
    _, _, _, dv_trunc = _grads(flash_attention, q, k, v, do_trunc, causal=True)

    assert torch.equal(dv_full[:, :, 128:, :], dv_trunc[:, :, 128:, :]), (
        "dV beyond the split changed, so the causal mask is leaking gradient "
        "from queries that should not see those keys"
    )
    assert max_abs_error(dv_full[:, :, :128, :], dv_trunc[:, :, :128, :]) > 1e-3, (
        "dV before the split did not change, so the test is not exercising anything"
    )
