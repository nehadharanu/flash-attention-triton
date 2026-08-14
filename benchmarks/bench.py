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

from flash_attn_triton import flash_attention, naive_attention, torch_sdpa_attention

# Attention shapes taken from real model configurations, so the numbers are
# interpretable rather than arbitrary.
MODEL_CONFIGS = {
    "gpt2": dict(batch=4, heads=12, head_dim=64),
    "llama7b": dict(batch=2, heads=32, head_dim=128),
    "small": dict(batch=8, heads=8, head_dim=64),
}

IMPLS = {
    "triton": flash_attention,
    "sdpa": torch_sdpa_attention,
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


def _make_inputs(batch, heads, seqlen, head_dim, dtype, requires_grad):
    return tuple(
        torch.randn(
            batch, heads, seqlen, head_dim,
            dtype=dtype, device="cuda", requires_grad=requires_grad,
        )
        for _ in range(3)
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
    cfg = MODEL_CONFIGS[args.config]
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    seqlens = [int(s) for s in args.seqlens.split(",")]
    modes = ["fwd", "bwd"] if args.mode == "both" else [args.mode]
    impls = [i for i in args.impls.split(",") if i in IMPLS]

    rows = []
    for mode in modes:
        backward = mode == "bwd"
        print(f"\n=== {mode.upper()}  config={args.config} "
              f"batch={cfg['batch']} heads={cfg['heads']} d={cfg['head_dim']} "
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
                                     mem_mib=float("nan")))
                    continue

                q, k, v = _make_inputs(
                    cfg["batch"], cfg["heads"], seqlen, cfg["head_dim"],
                    dtype, requires_grad=backward,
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
                                 ms=ms, tflops=tflops, mem_mib=mem))
                cells.append(f"{ms:8.2f}ms {mem:7.0f}MiB" if ms == ms else "     OOM")

                del q, k, v
                gc.collect()
                torch.cuda.empty_cache()

            print(f"{seqlen:>8}" + "".join(f"{c:>22}" for c in cells))

    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["mode", "seqlen", "impl", "ms",
                                              "tflops", "mem_mib"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")

    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["fwd", "bwd", "both"], default="both")
    p.add_argument("--config", choices=sorted(MODEL_CONFIGS), default="gpt2")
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
