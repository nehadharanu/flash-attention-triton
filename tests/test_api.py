"""Input validation and autograd-integration behaviour."""

import pytest
import torch

from flash_attn_triton import flash_attention
from tests.common import make_qkv


def test_rejects_fp32():
    q, k, v = make_qkv(1, 1, 64, 64, dtype=torch.float32)
    with pytest.raises(ValueError, match="not supported"):
        flash_attention(q, k, v)


def test_rejects_mixed_dtypes():
    q, k, v = make_qkv(1, 1, 64, 64)
    with pytest.raises(ValueError, match="share a dtype"):
        flash_attention(q, k.to(torch.bfloat16), v)


def test_rejects_head_dim_over_128():
    q, k, v = make_qkv(1, 1, 64, 160)
    with pytest.raises(ValueError, match="exceeds the supported maximum"):
        flash_attention(q, k, v)


def test_rejects_causal_with_unequal_lengths():
    q, k, v = make_qkv(1, 1, 64, 64, seqlen_k=128)
    with pytest.raises(ValueError, match="equal query and key sequence lengths"):
        flash_attention(q, k, v, causal=True)


def test_rejects_wrong_rank():
    q, k, v = make_qkv(1, 1, 64, 64)
    with pytest.raises(ValueError, match="4D tensors"):
        flash_attention(q[0], k[0], v[0])


def test_rejects_cpu_tensors():
    q = torch.randn(1, 1, 64, 64, dtype=torch.float16)
    with pytest.raises(ValueError, match="CUDA"):
        flash_attention(q, q, q)


def test_output_dtype_and_shape():
    q, k, v = make_qkv(2, 3, 128, 64)
    out = flash_attention(q, k, v)
    assert out.shape == q.shape
    assert out.dtype == q.dtype
    assert out.device == q.device


def test_non_contiguous_inputs():
    """Transposed views are common in real models (the (B,N,H,D) -> (B,H,N,D)
    permute after the QKV projection), so they must work without a manual copy."""
    base = torch.randn(2, 128, 4, 64, dtype=torch.float16, device="cuda")
    q, k, v = (base.clone().transpose(1, 2) for _ in range(3))
    assert not q.is_contiguous()

    out = flash_attention(q, k, v, causal=True)
    ref = flash_attention(q.contiguous(), k.contiguous(), v.contiguous(), causal=True)
    assert torch.equal(out, ref)


def test_composes_with_autograd_graph():
    """The kernel must behave as an ordinary op inside a larger graph."""
    q, k, v = make_qkv(1, 2, 128, 64, requires_grad=True)
    w = torch.randn(64, 64, dtype=torch.float16, device="cuda", requires_grad=True)

    out = flash_attention(q, k, v, causal=True)
    loss = (out @ w).square().mean()
    loss.backward()

    for name, t in (("q", q), ("k", k), ("v", v), ("w", w)):
        assert t.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(t.grad.float()).all()


def test_no_grad_mode():
    q, k, v = make_qkv(1, 2, 128, 64, requires_grad=True)
    with torch.no_grad():
        out = flash_attention(q, k, v)
    assert not out.requires_grad
