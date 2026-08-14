"""Reference attention implementations used as correctness and speed baselines.

Two are provided deliberately:

* `naive_attention` materialises the full N x N score matrix. It is the thing
  FlashAttention exists to avoid, which makes it the honest memory baseline and,
  when run in fp32/fp64, the numerical ground truth.
* `torch_sdpa_attention` calls torch's fused kernel. It is the fair *speed*
  baseline -- beating naive attention proves nothing, since naive attention is
  bandwidth-bound by construction.
"""

import math

import torch
import torch.nn.functional as F


def naive_attention(q, k, v, causal=False, sm_scale=None, upcast=False):
    """Textbook attention: build S, softmax it, multiply by V.

    Args:
        upcast: compute in fp64 regardless of input dtype. Used to obtain a
            ground truth that is not itself polluted by fp16 rounding, so the
            error attributable to the Triton kernel can be isolated.
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])

    in_dtype = q.dtype
    if upcast:
        q, k, v = q.double(), k.double(), v.double()

    scores = torch.matmul(q, k.transpose(-2, -1)) * sm_scale
    if causal:
        m, n = scores.shape[-2], scores.shape[-1]
        mask = torch.ones(m, n, device=scores.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask, float("-inf"))

    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)
    return out.to(in_dtype) if upcast else out


def torch_sdpa_attention(q, k, v, causal=False, sm_scale=None):
    """torch.nn.functional.scaled_dot_product_attention (fused backend)."""
    kwargs = {"is_causal": causal}
    if sm_scale is not None:
        kwargs["scale"] = sm_scale
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


def reference_attention_with_grads(q, k, v, do, causal=False, sm_scale=None):
    """Ground-truth output *and* gradients, computed in fp64 via autograd.

    Returns (out, dq, dk, dv) cast back to the input dtype.
    """
    in_dtype = q.dtype
    qd = q.detach().double().requires_grad_(True)
    kd = k.detach().double().requires_grad_(True)
    vd = v.detach().double().requires_grad_(True)

    out = naive_attention(qd, kd, vd, causal=causal, sm_scale=sm_scale)
    out.backward(do.detach().double())

    return (
        out.detach().to(in_dtype),
        qd.grad.to(in_dtype),
        kd.grad.to(in_dtype),
        vd.grad.to(in_dtype),
    )
