# FlashAttention in Triton — Technical Report

> **Status: measured on an RTX 3060.** All numbers in §6 are real. They carry
> one significant caveat — PyTorch's Windows build has no FlashAttention
> backend, so the `sdpa` baseline here is the *memory-efficient* kernel, not
> FlashAttention. See §6.1. A Linux re-run is needed before the SDPA comparison
> can be stated as "vs. FlashAttention".

---

## 1. Problem

Self-attention computes $O = \mathrm{softmax}(\tau QK^\top)V$. A direct
implementation materialises the $N \times N$ score matrix in GPU HBM, which
costs $O(N^2)$ memory and, more importantly, $O(N^2)$ HBM read/write traffic.

The arithmetic intensity is the issue. On an A100, peak fp16 tensor-core
throughput is ~312 TFLOP/s while HBM bandwidth is ~1.5 TB/s — a ratio of about
200 FLOPs per byte. Attention's two matmuls are compute-bound in isolation, but
the softmax between them is not: it reads and writes the whole $N \times N$
matrix while doing $O(1)$ work per element. At long sequence lengths the kernel
spends most of its time moving the score matrix, not multiplying anything.

FlashAttention removes the intermediate entirely by fusing the whole operation
into one pass and computing the softmax incrementally over tiles held in SRAM.

## 2. Objective and scope

Implement the forward and backward passes from first principles in Triton —
deriving the gradients by hand rather than delegating the kernel internals to
autograd — and validate correctness and performance against PyTorch.

**In scope:** core FlashAttention, causal and non-causal, fp16 and bf16,
head_dim ≤ 128, arbitrary sequence lengths.

**Out of scope, deliberately:** hand-written CUDA C++; the Hopper-specific
asynchrony and FP8 work of FlashAttention-3; multi-GPU; dropout; sliding-window
and other structured sparsity; grouped-query attention. Beating the production
`flash-attn` library is a non-goal — that library carries years of per-
architecture tuning, and the point here is understanding, not a benchmark win.

## 3. Algorithm

Fully derived in [`DERIVATION.md`](DERIVATION.md). In brief:

**Forward.** Stream K/V tiles past a resident Q tile, maintaining a running row
max $m$, running sum $\ell$, and running output accumulator. When a new tile
raises the max, correct everything accumulated so far by $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$.
Because $\alpha \le 1$, the correction can never overflow. Store $O$ and the
row log-sum-exp $L$; store nothing of size $N^2$.

**Backward.** Recompute $P_{ij} = \exp(S_{ij} - L_i)$ tile by tile from the saved
$L$. The softmax Jacobian collapses to $dS_{ij} = P_{ij}(dP_{ij} - D_i)$ with
$D_i = \sum_d O_{id}\,dO_{id}$ — a row-wise dot product of tensors already in
memory, no $N^2$ reduction required.

## 4. Implementation

```
flash_attn_triton/
  kernels/forward.py    _attn_fwd_kernel        1 program per (Q block, batch*head)
  kernels/backward.py   _attn_bwd_preprocess    computes D = rowsum(O * dO)
                        _attn_bwd_dkdv          1 program per K/V block
                        _attn_bwd_dq            1 program per Q block
  interface.py          torch.autograd.Function wrapper
  reference.py          naive and SDPA baselines
```

### 4.1 Design decisions

**Two backward kernels, not one.** $dK$/$dV$ reduce over queries while $dQ$
reduces over keys. Fusing them forces one reduction across thread blocks, i.e.
`atomic_add`, which is non-deterministic and slow in fp16. Splitting costs one
extra $QK^\top$ recomputation and buys determinism, atomic-free writes, and
exactly one write per output element.

**Store $L$, not $(m, \ell)$.** One fp32 array instead of two, and it is the
exact form the backward recomputation consumes.

**Base-2 exponentials.** `exp2` is one hardware instruction; $\log_2 e$ folds
into the score scale for free. Converted back to natural log once, when writing $L$.

**fp32 accumulators throughout.** Inputs and outputs are fp16/bf16 for tensor
cores and bandwidth; every running sum is fp32. Accumulating thousands of
softmax terms in fp16 loses roughly three decimal digits by $N = 4096$.

**Block-skipping for causal masks.** Whole tiles above the diagonal are never
loaded, so causal attention is genuinely ~2x cheaper rather than 2x masked.
`BLOCK_M == BLOCK_N` in the backward kernels keeps those loop bounds aligned.

**Finite sentinel instead of $-\infty$.** Padding rows past the sequence end
would otherwise compute $(-\infty)-(-\infty) = \mathrm{NaN}$. Their results are
discarded by masked stores regardless, but a NaN that never forms is a NaN that
never has to be traced.

**Block sizes chosen for the smallest target, not the largest.** Shared memory
per SM is 100 KB on consumer Ampere (RTX 3060/4090) versus 164 KB on A100. The
defaults in `utils.py` fit the 100 KB budget so the kernel compiles everywhere;
`FA_AUTOTUNE=1` opts into a per-GPU search.

## 5. Validation methodology

Comparing an fp16 kernel to an fp16 reference with a fixed `atol` is
unsatisfying: both are wrong, and the tolerance ends up encoding whatever error
the reference happened to have. Instead the suite computes ground truth in
**fp64** and requires the Triton kernel's error to be no worse than **2x** that
of naive fp16 attention. The claim being tested is thus "as accurate as ordinary
fp16 attention", which is what actually matters and which scales correctly with
sequence length.

Coverage:

- forward and backward, causal and non-causal, seqlen ∈ {128, 256, 1024}, head_dim ∈ {32, 64, 128}
- ragged sequence lengths {1, 17, 63, 100, 255, 513} — the masking paths, where tiled kernels break first
- non-power-of-two head dims {16, 40, 48, 72, 96}
- cross-attention shapes (unequal query/key lengths)
- fp16 and bf16
- extreme score magnitudes (σ=6), verifying the running-max subtraction prevents overflow
- **a finite-difference directional-derivative check**, which validates the derivation itself rather than merely its transcription against another implementation of the same formula
- structural causal properties: perturbing a future key cannot change an earlier output (bit-exact)
- determinism: repeated backward passes must be bit-identical
- API contract: dtype/shape rejection, non-contiguous inputs, composition inside a larger autograd graph

Run with `pytest -q`.

## 6. Results

**Environment:** RTX 3060 12 GB (sm_86) · driver 591.86 · Windows 11 ·
torch 2.13.0+cu126 · Triton 3.3.1 (`triton-windows`) · fp16 · causal

Raw data: `results/gpt2_causal_3060.csv`, `results/llama7b_causal_3060.csv`.

### 6.1 A caveat that shapes every comparison below

PyTorch's Windows wheels are **built without the FlashAttention backend**:

```
UserWarning: Torch was not compiled with flash attention.
head_dim=64:  ['FLASH:FAIL(RuntimeError)', 'MEM_EFF', 'MATH']
head_dim=128: ['FLASH:FAIL(RuntimeError)', 'MEM_EFF', 'MATH']
```

So the `sdpa` column is the **memory-efficient** (xFormers-lineage) backend, not
FlashAttention. That backend is itself IO-aware and avoids the $N^2$
materialisation, so it remains a meaningful baseline — but any statement of the
form "this kernel is faster than PyTorch's FlashAttention" **cannot** be made
from this data. `benchmarks/bench.py` now prints the available backends at
startup so this can never be misread from a stale log.

### 6.2 Correctness

`pytest` — **81 passed**, 0 skipped, in 2.41 s (warm Triton cache). bf16 tests
executed; the 3060 supports it.

Representative max-abs errors vs. the **fp64** reference, B=1 H=2 N=256:

| | forward | dQ | dK | dV |
|---|---|---|---|---|
| non-causal, d=32 | 1.6e-4 | 2.3e-4 | 2.6e-4 | 2.1e-4 |
| non-causal, d=64 | 1.6e-4 | 3.5e-4 | 2.4e-4 | 2.9e-4 |
| non-causal, d=128 | 2.0e-4 | 2.3e-4 | 2.9e-4 | 2.1e-4 |
| causal, d=32 | 5.7e-4 | 6.8e-4 | 9.6e-4 | 1.3e-3 |
| causal, d=64 | 6.1e-4 | 6.2e-4 | 9.5e-4 | 1.3e-3 |
| causal, d=128 | 9.4e-4 | 8.3e-4 | 1.3e-3 | 1.3e-3 |

These sit at the fp16 noise floor (fp16 has ~3 decimal digits of mantissa). The
causal errors are consistently larger, which is expected rather than suspicious:
early query rows attend to very few keys, so a single rounded term is a larger
fraction of the result. Every case passes the "no worse than naive fp16"
criterion of §5.

### 6.3 GPT-2 shape (B=4, H=12, d=64), causal

**Forward**

| seqlen | naive (ms) | SDPA (ms) | Triton (ms) | Triton TFLOP/s | vs. naive | vs. SDPA |
|---|---|---|---|---|---|---|
| 512 | 0.88 | 0.12 | 0.14 | 11.7 | 6.3x | 0.86x |
| 1024 | 3.63 | 0.37 | 0.40 | 16.3 | 9.1x | 0.93x |
| 2048 | 14.60 | 1.32 | 1.35 | 19.1 | 10.8x | 0.98x |
| 4096 | OOM | 5.13 | 5.14 | 20.0 | — | 1.00x |
| 8192 | OOM | 20.05 | 19.86 | 20.8 | — | 1.01x |

**Forward + backward**

| seqlen | naive (ms) | SDPA (ms) | Triton (ms) | Triton TFLOP/s | vs. naive | vs. SDPA |
|---|---|---|---|---|---|---|
| 512 | 2.34 | 0.69 | 0.63 | 9.0 | 3.7x | 1.10x |
| 1024 | 8.95 | 2.11 | 2.01 | 11.2 | 4.5x | 1.05x |
| 2048 | 35.52 | 7.73 | 7.34 | 12.3 | 4.8x | 1.05x |
| 4096 | OOM | 30.15 | 28.06 | 12.9 | — | 1.07x |
| 8192 | OOM | 117.77 | 106.78 | 13.5 | — | 1.10x |

**Peak memory (MiB)**

| seqlen | naive fwd | Triton fwd | naive fwd+bwd | SDPA fwd+bwd | Triton fwd+bwd |
|---|---|---|---|---|---|
| 512 | 51 | 3.1 | 96 | 12.2 | 6.2 |
| 1024 | 199 | 6.2 | 385 | 24.4 | 12.4 |
| 2048 | 785 | 12.4 | 1540 | 48.8 | 24.8 |
| 4096 | OOM | 24.8 | OOM | 97.5 | 49.5 |
| 8192 | OOM | 49.5 | OOM | 195.6 | 99.0 |

Naive memory quadruples per doubling of $N$ (51 → 199 → 785 MiB: fitted exponent
**1.98**, i.e. $O(N^2)$). Triton exactly doubles (3.09 → 6.19 → 12.38 →
24.75 → 49.5: exponent **1.00**, i.e. $O(N)$). This is the central claim of the
project and it reproduces cleanly.

### 6.4 Llama-7B shape (B=2, H=32, d=128), causal

**Forward**

| seqlen | naive (ms) | SDPA (ms) | Triton (ms) | vs. SDPA |
|---|---|---|---|---|
| 512 | 1.33 | 0.38 | 0.41 | 0.93x |
| 1024 | 5.30 | 1.29 | 1.30 | 0.99x |
| 2048 | 21.91 | 4.60 | 4.97 | 0.93x |
| 4096 | OOM | 17.76 | 18.87 | 0.94x |
| 8192 | OOM | 67.90 | 73.54 | 0.92x |

**Forward + backward**

| seqlen | naive (ms) | SDPA (ms) | Triton (ms) | vs. SDPA |
|---|---|---|---|---|
| 512 | 3.66 | 2.87 | 1.33 | 2.16x |
| 1024 | 13.21 | 10.47 | 4.56 | 2.30x |
| 2048 | 58.05 | 36.92 | 17.52 | 2.11x |
| 4096 | OOM | 149.92 | 64.40 | 2.33x |
| 8192 | OOM | 591.69 | 258.54 | 2.29x |

### 6.5 Interpretation

**Memory scaling reproduces the paper's central claim.** Linear vs. quadratic,
fitted exponents 1.00 vs. 1.98. Naive attention OOMs on a 12 GB card between
$N=2048$ and $N=4096$; the Triton kernel is still using 50 MiB at $N=8192$ — a
**16x** reduction at 2048 and unbounded thereafter, since the baseline simply
cannot run.

**Forward reaches parity with SDPA only at long sequences.** At $d=64$ the
forward is 14% *slower* at $N=512$, closing steadily to parity at 4096 and a
1% edge at 8192. The gap at short lengths is fixed overhead — kernel launch and
the fp32 accumulator setup — amortised away as $N$ grows. At $d=128$ the forward
stays 6–8% behind at every length, which is the smaller `BLOCK_M=64` tile
costing occupancy. Parity with a production kernel is the honest headline here;
the forward pass is not a win.

**Forward+backward is 1.05–1.10x faster than SDPA at $d=64$.** Modest, real, and
the number to quote for the like-for-like comparison.

**The 2.1–2.3x backward advantage at $d=128$ is a baseline artifact, not a
result.** PyTorch's memory-efficient backend handles $d=128$ backward poorly, and
it is not FlashAttention. Reporting that 2.3x as "faster than FlashAttention"
would be wrong. The $d=64$ figure (1.05–1.10x) is the defensible one.

**Throughput is close to the practical roofline.** Forward peaks at
20.8 TFLOP/s. The RTX 3060's dense fp16 tensor-core rate *with fp32 accumulate*
is ~25.5 TFLOP/s (consumer Ampere runs fp32-accumulate at half the
fp16-accumulate rate, and Triton's `tl.dot` accumulates in fp32), so this is
about **81%** of the achievable ceiling — good for a hand-written kernel with
autotuning switched off. Combined forward+backward plateaus at 13.5 TFLOP/s,
consistent with its lower arithmetic intensity: backward streams Q, K, V, dO and
three gradient outputs where the forward streams three tensors and writes one.

**Backward costs ~4.4x the forward, not the ~2.5x the FLOP count predicts.** At
$N=8192$, forward is 19.9 ms and combined is 106.8 ms, so backward alone is
~86.9 ms. Two causes: the deliberate recomputation of $S$ in *both* backward
kernels, and `BLOCK_M=BLOCK_N=64` in backward versus 128x64 in forward, which
halves the work per program and raises launch and indexing overhead. This is the
clearest optimisation target — see §8.

**Throughput was still climbing at $N=8192$** (20.0 → 20.8 TFLOP/s from 4096),
so the GPU is not yet saturated at that length. Causal block-skipping keeps the
useful-work fraction roughly constant as the tile count grows.

**A note on measurement stability.** Timings moved 1–4% between two identical
runs (e.g. forward $N=8192$: 19.83 then 19.86 ms; backward 109.88 then
106.78 ms). Differences under ~5% in these tables should not be read as
meaningful, which is precisely why the $d=64$ forward "win" at 8192 (1.01x) is
described above as parity rather than an improvement.

## 7. Challenges encountered

**Triton cannot close over plain Python globals.** The first compile failed with
`NameError: Cannot access global variable NEG_LARGE from within @jit'ed
function`. Module-level constants used inside a kernel must be
`tl.constexpr(...)`, not bare floats — and notably *not* a `constexpr`-annotated
variable, which is a different and unsupported thing. Fixed by wrapping `LOG2_E`,
`LN_2` and `NEG_LARGE`.

**The FLOP counter was wrong by 2x, and the error was flattering.** The first
version counted $4N^2d$ MACs instead of $2N^2d$, inflating every reported
TFLOP/s figure by a factor of two — to 41.6 TFLOP/s forward, which *exceeds* the
RTX 3060's fp32-accumulate tensor-core roofline and was therefore impossible.
The tell was not the code but the physics: a throughput number above the
hardware ceiling means the FLOP model is wrong, not that the kernel is fast.
Worth checking any benchmark against a roofline for exactly this reason.

**The SDPA baseline was not what it claimed to be.** A 2.3x backward win at
$d=128$ looked implausible against a production kernel, and it was: PyTorch's
Windows wheels are compiled without FlashAttention, so `scaled_dot_product_attention`
had been silently falling back to the memory-efficient backend. `bench.py` now
prints the available backends at startup. An unexplained large win against a
mature baseline is nearly always a measurement artifact.

**Windows toolchain friction.** Triton JIT-compiles via `cl.exe`, which requires
an initialised MSVC developer environment; `scripts/run_local.bat` handles this.
Separately, VS 2019's own `vcvars64.bat` emits a spurious `'vswhere.exe' is not
recognized` warning that is harmless — time was lost attributing it to the
wrapper script before testing `vcvars64.bat` in isolation.

**Masked rows produce NaN.** $(-\infty) - (-\infty)$ in the online-softmax
rescale. Resolved with a finite sentinel initial max.

**Choosing a tolerance.** The first instinct — `torch.allclose` against fp16
naive attention — either passes trivially or fails for reasons unrelated to the
kernel. Reframing the test as an *error-ratio against fp64 ground truth* made
the suite both stricter and more stable.

**Shared memory is the real block-size constraint.** `head_dim=128` does not fit
the same tiling as `head_dim=64` on a 100 KB-per-SM consumer GPU; the failure
mode is a compile-time resource error, not a slowdown.

**Causal loop bounds must be block-aligned.** Mismatched `BLOCK_M`/`BLOCK_N` in
the dK/dV kernel silently drops or double-counts diagonal tiles.

## 8. Limitations and future work

- No dropout, no additive attention bias, no arbitrary masks.
- MHA only — no grouped-query or multi-query attention, which is what modern
  inference stacks actually run.
- No KV-cache / single-query decode path; this is a training-shaped kernel.
- Block sizes are heuristic; autotuning exists but is off by default.
- FlashAttention-2's improved warp partitioning within a block, and FA-3's
  Hopper asynchrony and FP8 support, are both out of scope and both would be the
  natural next step.

## References

See [`DERIVATION.md`](DERIVATION.md#references).
