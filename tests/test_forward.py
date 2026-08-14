"""Forward-pass correctness against an fp64 reference."""

import pytest
import torch

from flash_attn_triton import flash_attention, naive_attention
from tests.common import assert_no_worse_than_naive, make_qkv, max_abs_error
from tests.conftest import supports_bf16


def _fp64_reference(q, k, v, causal, sm_scale=None):
    return naive_attention(q, k, v, causal=causal, sm_scale=sm_scale, upcast=True)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seqlen", [128, 256, 1024])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
def test_forward_matches_reference(seqlen, head_dim, causal):
    q, k, v = make_qkv(2, 4, seqlen, head_dim)
    out = flash_attention(q, k, v, causal=causal)
    ref = _fp64_reference(q, k, v, causal)
    assert_no_worse_than_naive(
        f"fwd seqlen={seqlen} d={head_dim} causal={causal}",
        out, ref, q, k, v, causal, None,
    )


@pytest.mark.parametrize("seqlen", [1, 17, 63, 100, 255, 513])
def test_forward_non_multiple_of_block(seqlen):
    """Sequence lengths that do not divide the block size exercise the masking
    paths -- historically where tiled kernels break first."""
    q, k, v = make_qkv(1, 2, seqlen, 64)
    for causal in (False, True):
        out = flash_attention(q, k, v, causal=causal)
        ref = _fp64_reference(q, k, v, causal)
        assert_no_worse_than_naive(
            f"fwd ragged seqlen={seqlen} causal={causal}", out, ref, q, k, v, causal, None
        )


@pytest.mark.parametrize("head_dim", [16, 40, 48, 72, 96, 128])
def test_forward_odd_head_dims(head_dim):
    """head_dim need not be a power of two; the kernel pads to one and masks."""
    q, k, v = make_qkv(1, 2, 256, head_dim)
    out = flash_attention(q, k, v, causal=False)
    ref = _fp64_reference(q, k, v, False)
    assert_no_worse_than_naive(f"fwd d={head_dim}", out, ref, q, k, v, False, None)


def test_forward_cross_attention_shapes():
    """Query and key lengths may differ when not causal."""
    q, k, v = make_qkv(2, 3, 128, 64, seqlen_k=333)
    out = flash_attention(q, k, v, causal=False)
    ref = _fp64_reference(q, k, v, False)
    assert_no_worse_than_naive("fwd cross-attn", out, ref, q, k, v, False, None)


def test_forward_custom_scale():
    q, k, v = make_qkv(1, 2, 256, 64)
    scale = 0.137
    out = flash_attention(q, k, v, causal=False, sm_scale=scale)
    ref = naive_attention(q, k, v, causal=False, sm_scale=scale, upcast=True)
    assert_no_worse_than_naive("fwd custom scale", out, ref, q, k, v, False, scale)


@pytest.mark.skipif(not supports_bf16(), reason="bf16 unsupported on this GPU")
def test_forward_bfloat16():
    q, k, v = make_qkv(2, 4, 512, 64, dtype=torch.bfloat16)
    out = flash_attention(q, k, v, causal=True)
    ref = _fp64_reference(q, k, v, True)
    assert_no_worse_than_naive("fwd bf16", out, ref, q, k, v, True, None)


def test_forward_extreme_scores_are_stable():
    """Large-magnitude inputs would overflow a naive exp(); the running-max
    subtraction is what keeps this finite."""
    q, k, v = make_qkv(1, 2, 512, 64, std=6.0)
    out = flash_attention(q, k, v, causal=True)
    assert torch.isfinite(out.float()).all()

    ref = _fp64_reference(q, k, v, True)
    # Softmax saturates to near-one-hot here, so errors stay small in absolute terms.
    assert max_abs_error(out, ref) < 5e-2


def test_causal_first_row_equals_first_value():
    """Query 0 attends only to key 0, so out[..., 0, :] must equal v[..., 0, :]."""
    q, k, v = make_qkv(1, 1, 128, 64)
    out = flash_attention(q, k, v, causal=True)
    assert max_abs_error(out[:, :, 0, :], v[:, :, 0, :]) < 1e-2


def test_causal_masks_future_positions():
    """Perturbing a future key must not change an earlier query's output."""
    q, k, v = make_qkv(1, 2, 256, 64)
    out_a = flash_attention(q, k, v, causal=True)

    v2 = v.clone()
    v2[:, :, 200:, :] += 3.0
    out_b = flash_attention(q, k, v2, causal=True)

    assert torch.equal(out_a[:, :, :200, :], out_b[:, :, :200, :])
