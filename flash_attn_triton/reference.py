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


def expand_kv_heads(q, k, v):
    """Broadcast grouped K/V heads up to the query head count.

    This is the *definition* of grouped-query attention, and materialising it is
    exactly what the Triton kernel avoids: it reads each K/V head once and reuses
    it across the group, whereas this reference expands K and V to full MHA size
    and then does the ordinary thing. Correct, and deliberately wasteful, which is
    what a reference should be.
    """
    h_q, h_kv = q.shape[1], k.shape[1]
    if h_q == h_kv:
        return k, v
    group = h_q // h_kv
    return (k.repeat_interleave(group, dim=1),
            v.repeat_interleave(group, dim=1))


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

    k, v = expand_kv_heads(q, k, v)

    scores = torch.matmul(q, k.transpose(-2, -1)) * sm_scale
    if causal:
        m, n = scores.shape[-2], scores.shape[-1]
        mask = torch.ones(m, n, device=scores.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask, float("-inf"))

    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)
    return out.to(in_dtype) if upcast else out


def torch_sdpa_attention(q, k, v, causal=False, sm_scale=None):
    """torch.nn.functional.scaled_dot_product_attention (fused backend).

    On grouped inputs K/V are *expanded* to full head count first. See
    `torch_sdpa_gqa_attention` for the alternative and why both exist.
    """
    k, v = expand_kv_heads(q, k, v)
    kwargs = {"is_causal": causal}
    if sm_scale is not None:
        kwargs["scale"] = sm_scale
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


def torch_sdpa_gqa_attention(q, k, v, causal=False, sm_scale=None):
    """SDPA consuming grouped heads natively via `enable_gqa=True`.

    There is no single fair way to baseline a GQA kernel against PyTorch, so both
    options are provided and the report quotes both:

    * `torch_sdpa_attention` expands K/V and runs ordinary MHA. Every backend
      supports this, so it reaches FlashAttention -- but it materialises full-size
      K/V and re-reads each KV head once per query head. Its memory column
      therefore includes a cost that GQA exists to remove, and comparing against it
      alone would flatter this kernel.
    * this function passes grouped heads straight through. Semantically it is the
      right comparison, but `enable_gqa` is not supported by every backend: on a
      build without FlashAttention it silently falls through to the MATH backend,
      which materialises the N x N score matrix and is far slower than the expanded
      path. Quoting it alone would flatter this kernel even more.

    Which one is the honest baseline depends on the build, so `bench.py` exposes
    them as separate impls (`sdpa`, `sdpa_gqa`) rather than choosing silently.
    """
    kwargs = {"is_causal": causal}
    if sm_scale is not None:
        kwargs["scale"] = sm_scale
    if q.shape[1] == k.shape[1]:
        return F.scaled_dot_product_attention(q, k, v, **kwargs)
    try:
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kwargs)
    except TypeError:
        # torch < 2.5 has no enable_gqa; nothing to measure here.
        k, v = expand_kv_heads(q, k, v)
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
