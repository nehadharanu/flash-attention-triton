"""Runtime and peak-memory benchmarks vs. PyTorch baselines.

Two baselines, because they answer different questions:

* naive (materialised N x N) -- shows the asymptotic memory blow-up
  FlashAttention removes. This is the honest "before" picture, and it is what
  OOMs first as sequence length grows.
* torch SDPA (fused) -- the fair speed comparison. PyTorch's own backend is
  itself a FlashAttention implementation, so this measures how close a
  from-scratch Triton kernel gets to production-quality code.

Usage:
    python benchmarks/bench.py --mode fwd --config llama7b
    python benchmarks/bench.py --mode both --seqlens 512,1024,2048,4096 --csv results/bench.csv
"""

import argparse
import csv
import gc
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flash_attn_triton import (flash_attention, naive_attention,
                               torch_sdpa_attention, torch_sdpa_gqa_attention)

# Attention shapes taken from real model configurations, so the numbers are
# interpretable rather than arbitrary.
#
# Batch sizes shrink as the models grow, which is what actually happens when a
# larger model is trained on fixed hardware -- holding batch constant while heads
# triple would measure a shape nobody runs.
#
# `kv_heads` is the grouped-query head count; omitted means MHA (kv_heads == heads).
# The GQA entries use each model's real ratio, so llama70b below is genuinely
# 64 query heads over 8 KV heads rather than an MHA stand-in for it.
MODEL_CONFIGS = {
    "small": dict(batch=8, heads=8, head_dim=64),
    "gpt2": dict(batch=4, heads=12, head_dim=64),         # GPT-2 124M
    "gpt2xl": dict(batch=2, heads=25, head_dim=64),       # GPT-2 1.5B
    "llama7b": dict(batch=2, heads=32, head_dim=128),     # Llama-2 7B (MHA)
    "llama13b": dict(batch=2, heads=40, head_dim=128),    # Llama-2 13B (MHA)
    "llama70b": dict(batch=1, heads=64, head_dim=128, kv_heads=8),   # Llama-2 70B
    "llama3_8b": dict(batch=2, heads=32, head_dim=128, kv_heads=8),  # Llama-3 8B
    "mistral7b": dict(batch=2, heads=32, head_dim=128, kv_heads=8),  # Mistral 7B
    "gpt3": dict(batch=1, heads=96, head_dim=128),        # GPT-3 175B (MHA)
}

# `sdpa` expands grouped K/V to full MHA; `sdpa_gqa` passes them through natively.
# Neither is universally the fair baseline -- see reference.torch_sdpa_gqa_attention.
# On MHA shapes the two are identical.
IMPLS = {
    "triton": flash_attention,
    "sdpa": torch_sdpa_attention,
    "sdpa_gqa": torch_sdpa_gqa_attention,
    "naive": naive_attention,
}


def report_sdpa_backends():
    """Print which SDPA backends this torch build can actually use.

    This matters more than it looks. PyTorch's *Windows* wheels are built without
    FlashAttention, so `scaled_dot_product_attention` silently falls back to the
    memory-efficient backend. Benchmarking against it then compares this kernel to
    a different algorithm than the name suggests, which would quietly invalidate
    any "vs. FlashAttention" claim. Print it so the comparison is never ambiguous.
    """
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        print("SDPA backend introspection unavailable in this torch version")
        return

    q = torch.randn(1, 4, 256, 64, dtype=torch.float16, device="cuda")
    names = [("flash", SDPBackend.FLASH_ATTENTION),
             ("mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
             ("math", SDPBackend.MATH)]
    usable = []
    import warnings
    for name, backend in names:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with sdpa_kernel(backend):
                    torch.nn.functional.scaled_dot_product_attention(q, q, q)
            usable.append(name)
        except Exception:
            pass
    print(f"SDPA backends available: {', '.join(usable) if usable else 'none'}")
    if "flash" not in usable:
        print("  NOTE: this torch build has no FlashAttention backend, so the "
              "'sdpa' column below is the memory-efficient kernel, NOT FlashAttention.")


def _make_inputs(batch, heads, seqlen, head_dim, dtype, requires_grad, kv_heads=None):
    kv_heads = kv_heads if kv_heads is not None else heads
    return tuple(
        torch.randn(
            batch, h, seqlen, head_dim,
            dtype=dtype, device="cuda", requires_grad=requires_grad,
        )
        for h in (heads, kv_heads, kv_heads)
    )


def attention_flops(batch, heads, seqlen, head_dim, causal, backward):
    """Useful FLOPs in one attention call.

    Two matmuls: QK^T is (N x d) @ (d x N) and PV is (N x N) @ (N x d). Each is
    N*N*d multiply-accumulates, so 2*N^2*d MACs total, and a MAC is 2 FLOPs:

        forward = 4 * N^2 * d   per (batch, head)

    Causal masking halves the useful work, since the skipped tiles are never
    computed. The backward pass costs ~2.5x the forward (dV, dP, dS, dK, dQ,
    plus the recomputed scores in both kernels); the timed region for
    `backward=True` includes the forward, hence 3.5x rather than 2.5x.
    """
    flops = 4.0 * seqlen * seqlen * head_dim * batch * heads
    if causal:
        flops *= 0.5
    if backward:
        flops *= 3.5
    return flops


def bench_runtime(fn, q, k, v, causal, backward):
    """Median wall time in ms, via triton.testing.do_bench (handles warmup,
    L2-cache flushing between reps, and CUDA-graph-free timing)."""
    if backward:
        out = fn(q, k, v, causal=causal)
        do = torch.randn_like(out)

        def run():
            for t in (q, k, v):
                t.grad = None
            out = fn(q, k, v, causal=causal)
            out.backward(do, retain_graph=False)
    else:
        def run():
            with torch.no_grad():
                fn(q, k, v, causal=causal)

    try:
        return triton.testing.do_bench(run, warmup=25, rep=100)
    except torch.cuda.OutOfMemoryError:
        return float("nan")


def bench_memory(fn, q, k, v, causal, backward):
    """Peak *additional* allocated bytes, excluding the inputs themselves.

    torch.cuda.max_memory_allocated tracks the caching allocator, which is what
    determines whether a real training step OOMs.
    """
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    try:
        if backward:
            for t in (q, k, v):
                t.grad = None
            out = fn(q, k, v, causal=causal)
            out.backward(torch.randn_like(out))
        else:
            with torch.no_grad():
                fn(q, k, v, causal=causal)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return float("nan")

    return (peak - baseline) / 2**20  # MiB


def run(args):
    cfg = dict(MODEL_CONFIGS[args.config])
    for key, val in (("batch", args.batch), ("heads", args.heads),
                     ("head_dim", args.head_dim), ("kv_heads", args.kv_heads)):
        if val is not None:
            cfg[key] = val
    cfg.setdefault("kv_heads", cfg["heads"])
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    seqlens = [int(s) for s in args.seqlens.split(",")]
    modes = ["fwd", "bwd"] if args.mode == "both" else [args.mode]
    impls = [i for i in args.impls.split(",") if i in IMPLS]

    # Record the tile configuration alongside the timings. These numbers are
    # device-dependent and env-tunable (FA_SMEM_MARGIN, FA_PORTABLE), so a CSV that
    # does not carry them cannot be compared against another CSV with confidence.
    from flash_attn_triton.utils import (backward_config, forward_config,
                                         shared_memory_budget)

    fwd_cfg = forward_config(cfg["head_dim"])
    bwd_cfg = backward_config(cfg["head_dim"])
    shape = dict(batch=cfg["batch"], heads=cfg["heads"], head_dim=cfg["head_dim"],
                 kv_heads=cfg["kv_heads"])
    tiles = dict(
        smem_budget=shared_memory_budget(),
        fwd_tile=f"{fwd_cfg[0]}x{fwd_cfg[1]}w{fwd_cfg[2]}s{fwd_cfg[3]}",
        bwd_tile=f"{bwd_cfg[0]}x{bwd_cfg[1]}w{bwd_cfg[2]}s{bwd_cfg[3]}",
    )
    print(f"shared memory budget: {tiles['smem_budget']} B   "
          f"fwd tile {tiles['fwd_tile']}   bwd tile {tiles['bwd_tile']}")

    rows = []
    for mode in modes:
        backward = mode == "bwd"
        print(f"\n=== {mode.upper()}  config={args.config} "
              f"batch={cfg['batch']} heads={cfg['heads']}:{cfg['kv_heads']} d={cfg['head_dim']} "
              f"causal={args.causal} dtype={args.dtype} ===")
        header = f"{'seqlen':>8}" + "".join(f"{i:>22}" for i in impls)
        print(header)
        print("-" * len(header))

        for seqlen in seqlens:
            cells = []
            for impl in impls:
                # naive attention is O(N^2) memory; skip where it is hopeless
                if impl == "naive" and seqlen > args.naive_limit:
                    cells.append("  (skipped: OOM)")
                    rows.append(dict(mode=mode, seqlen=seqlen, impl=impl,
                                     ms=float("nan"), tflops=float("nan"),
                                     mem_mib=float("nan"), **shape, **tiles))
                    continue

                q, k, v = _make_inputs(
                    cfg["batch"], cfg["heads"], seqlen, cfg["head_dim"],
                    dtype, requires_grad=backward, kv_heads=cfg["kv_heads"],
                )
                fn = IMPLS[impl]
                ms = bench_runtime(fn, q, k, v, args.causal, backward)
                mem = bench_memory(fn, q, k, v, args.causal, backward)

                flops = attention_flops(
                    cfg["batch"], cfg["heads"], seqlen, cfg["head_dim"],
                    args.causal, backward,
                )
                tflops = flops / (ms * 1e-3) / 1e12 if ms == ms else float("nan")

                rows.append(dict(mode=mode, seqlen=seqlen, impl=impl,
                                 ms=ms, tflops=tflops, mem_mib=mem,
                                 **shape, **tiles))
                cells.append(f"{ms:8.2f}ms {mem:7.0f}MiB" if ms == ms else "     OOM")

                del q, k, v
                gc.collect()
                torch.cuda.empty_cache()

            print(f"{seqlen:>8}" + "".join(f"{c:>22}" for c in cells))

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["mode", "seqlen", "impl", "ms",
                                              "tflops", "mem_mib",
                                              "batch", "heads", "kv_heads", "head_dim",
                                              "smem_budget", "fwd_tile", "bwd_tile"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")

    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["fwd", "bwd", "both"], default="both")
    p.add_argument("--config", choices=sorted(MODEL_CONFIGS), default="gpt2")
    # Overrides on top of --config, so one dimension can be varied while the rest
    # are held fixed. The named configs differ in batch, heads AND head_dim at
    # once, which is fine for "how does a real model shape run" but useless for
    # attributing a result to any single one of them.
    p.add_argument("--batch", type=int, default=None, help="override config batch")
    p.add_argument("--heads", type=int, default=None, help="override config heads")
    p.add_argument("--head-dim", type=int, default=None, help="override config head_dim")
    p.add_argument("--kv-heads", type=int, default=None,
                   help="override config kv_heads (grouped-query attention)")
    p.add_argument("--seqlens", default="512,1024,2048,4096,8192")
    p.add_argument("--impls", default="triton,sdpa,naive")
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--causal", action="store_true")
    p.add_argument("--naive-limit", type=int, default=4096,
                   help="skip the naive baseline above this sequence length")
    p.add_argument("--csv", default="")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU available")
    print(f"GPU: {torch.cuda.get_device_name(0)}  torch {torch.__version__}  "
          f"triton {triton.__version__}")
    report_sdpa_backends()
    run(args)


if __name__ == "__main__":
    main()
