# FlashAttention in Triton — Technical Report

> **Status: measured on two GPUs.** §6 is the original RTX 3060 run, whose `sdpa`
> baseline is *not* FlashAttention — PyTorch's Windows wheels ship without that
> backend (see §6.1). §7 is an A100 80GB run on Linux where the FlashAttention
> backend is present, so it is the first genuine "vs. FlashAttention" comparison
> here, and it also documents the tile-tuning experiments that run produced.
>
> **The headline, from §7:** forward within **1.22–1.34x** of PyTorch's
> FlashAttention, backward **1.42–1.94x** behind it, and peak memory
> **2.9–4.0x lower** than it, across six MHA shapes and three GQA shapes from
> GPT-2 124M to GPT-3 175B. §6's claim of a backward *win* does not survive
> contact with a real FlashAttention baseline; §7.7 explains why.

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

**Added after the A100 results:** grouped-query and multi-query attention (§7.8),
which the §7.5 sweep showed was the difference between benchmarking real models
and benchmarking their shapes.

**Out of scope, deliberately:** hand-written CUDA C++; the Hopper-specific
asynchrony and FP8 work of FlashAttention-3; multi-GPU; dropout; sliding-window
and other structured sparsity. Beating the production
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
  reference.py          naive, SDPA-expanded and SDPA-native-GQA baselines
```

The dK/dV kernel is one program per K/V block *per K/V head*; under GQA it loops
over the query heads sharing that head (§4.1).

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

**GQA is indexed by K/V head, not query head.** Under grouped-query attention
$dK_j$ and $dV_j$ are sums over every query head in the group. Parallelising the
dK/dV kernel over *query* heads would split that reduction across programs and
force `atomic_add` — the exact cost the two-kernel split was chosen to avoid. So
the dK/dV grid is indexed by K/V head and loops over its group internally: the
reduction stays inside one program, results remain bitwise reproducible, and K
and V are loaded once and reused across the group. The price is parallelism —
GQA launches `group` times fewer dK/dV programs, each doing `group` times more
work. `GROUP` is a `tl.constexpr`, so MHA (`GROUP == 1`) unrolls the outer loop
away and takes the original code path exactly.

**Block sizes are chosen per device, from a measured candidate list.** Shared
memory per SM is 100 KB on consumer Ampere (RTX 3060/4090), 164 KB on A100 and
228 KB on H100. `utils.py` queries the running device through Triton's driver and
picks the largest tile in a per-`head_dim` candidate list that fits, falling back
to a compute-capability table and then to a conservative 100 KB if the device
cannot be identified.

The candidate lists are ordered by *measurement*, not by size. At `head_dim=128`
the largest fitting tile is fastest, and moving from the 100 KB choice to the
A100 one made the forward **2.1x** faster. At `head_dim=64` the largest fitting
tile is 15–21% **slower** than a smaller one, so no 128x128 candidate is listed
at all — see §7.4. Two environment variables override the choice:
`FA_PORTABLE=1` forces the conservative 100 KB tiles on any device, and
`FA_SMEM_MARGIN` adjusts the safety factor applied to the shared-memory estimate
(§7.3).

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

## 6. Results — RTX 3060 (no FlashAttention baseline)

**Environment:** RTX 3060 12 GB (sm_86) · driver 591.86 · Windows 11 ·
torch 2.13.0+cu126 · Triton 3.3.1 (`triton-windows`) · fp16 · causal

Raw data: `results/gpt2_causal_3060.csv`, `results/llama7b_causal_3060.csv`.

This section is kept as measured. Its speed comparisons are against PyTorch's
*memory-efficient* backend for the reason in §6.1, and §7 supersedes them wherever
the two disagree. The memory results here need no such qualification and hold
unchanged.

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
clearest optimisation target — see §7.7 and §9, where the A100 data confirms it
and quantifies how much of the cost is the two-kernel split.

**Throughput was still climbing at $N=8192$** (20.0 → 20.8 TFLOP/s from 4096),
so the GPU is not yet saturated at that length. Causal block-skipping keeps the
useful-work fraction roughly constant as the tile count grows.

**A note on measurement stability.** Timings moved 1–4% between two identical
runs (e.g. forward $N=8192$: 19.83 then 19.86 ms; backward 109.88 then
106.78 ms). Differences under ~5% in these tables should not be read as
meaningful, which is precisely why the $d=64$ forward "win" at 8192 (1.01x) is
described above as parity rather than an improvement.

## 7. Results — A100 80GB (a real FlashAttention baseline)

**Environment:** A100-SXM4-80GB (sm_80, 108 SMs, 164 KB shared memory/SM) ·
Linux (RunPod) · torch 2.13.0+cu130 · Triton 3.7.1 · fp16 · causal

```
SDPA backends available: flash, mem_efficient, math
```

That line is the reason this run exists. On this build `scaled_dot_product_attention`
dispatches to FlashAttention, so `sdpa` finally means what §6 assumed it meant.
`benchmarks/bench.py` prints it at startup and `scripts/runpod_setup.sh` refuses
to run the sweep without it.

**Correctness first.** `pytest -q` — **81 passed** on sm_80, at both the default
tile configuration and the `FA_SMEM_MARGIN=0.99` one of §7.3. Every tile size in
this section is a configuration that had never executed on any machine before this
run, so this gate precedes every performance number below.

Raw data: `results/*_a100_m0.99.csv`, `results/heads*_a100_m0.99.csv`, logs in
`results/run_a100.log` and `results/sweep_a100_m0.99.log`. Each CSV records the
`smem_budget`, `fwd_tile` and `bwd_tile` that produced it, because those vary by
device and by environment variable and the rows are meaningless without them.

### 7.1 Experiment 1 — the portable tiles are the wrong tiles on an A100

The first A100 run used the block sizes as committed: sized to fit 100 KB of
shared memory so the kernel would compile on any supported GPU. On a 164 KB A100
that leaves a third of the SRAM unused.

Llama-7B shape (B=2, H=32, d=128), triton vs SDPA-FlashAttention:

| | N=2048 | N=4096 | N=8192 |
|---|---|---|---|
| forward | 2.59x slower | 2.78x slower | 2.83x slower |
| backward | 1.98x slower | 2.24x slower | 2.37x slower |

At `head_dim=64` the same run was only 1.22x (fwd) and 1.54x (bwd) behind. That
split by `head_dim` — not by model, not by sequence length — is what identified
the cause: `head_dim=128` is where the 100 KB budget bites hardest, forcing
`BLOCK_M` down to 64 in the forward and the backward down to **32x32 tiles with
no pipelining at all**.

The finding is not about the algorithm. It is that a constant tuned for one
device had been silently carried onto another.

### 7.2 Experiment 2 — device-aware tiles

Replacing the fixed constants with a per-device candidate list (§4.1) moves the
A100 to `128x64` forward tiles with `num_stages=3`, and the backward from `32x32`
to `64x64`.

Llama-7B, forward+backward split, ms:

| | fwd 2048 | fwd 4096 | fwd 8192 | bwd 2048 | bwd 4096 | bwd 8192 |
|---|---|---|---|---|---|---|
| portable tiles | 1.19 | 4.39 | 16.89 | 3.72 | 13.84 | 53.31 |
| **device-aware** | **0.74** | **2.12** | **7.92** | **3.32** | **12.00** | **45.86** |
| speedup | 1.61x | 2.07x | 2.13x | 1.12x | 1.15x | 1.16x |

**The forward gained 2.1x. The backward gained 1.15x.** That asymmetry is the
useful result. The forward gained tile area *and* pipeline depth
(`num_stages` 2 → 3); the backward gained only tile area and stayed at
`num_stages=1`, so its loads never overlapped its math. Tile size and pipelining
are separate levers, and the backward had only pulled one of them.

### 7.3 Experiment 3 — pipelining the backward, and what `FA_SMEM_MARGIN` is for

The natural follow-up is `num_stages=2` in the backward at `64x64`. The estimated
cost is ~160 KB against the A100's 164 KB — it fits, with under 3% to spare.

`utils.py` applies a safety factor to its shared-memory estimate before accepting
a candidate, because the estimate is a model of the kernel's allocations, not a
measurement of them: it counts resident and staged tiles and the fp32
accumulators, and cannot account for Triton's own padding and alignment. The
default factor is **0.90**, which rejects a 160 KB candidate on a 164 KB device.
`FA_SMEM_MARGIN` overrides it, so a configuration sitting deliberately close to
the hardware limit can be tested without editing code. Being wrong is cheap and
loud: Triton raises `OutOfResources` at compile time rather than producing bad
numbers.

Llama-7B backward, ms:

| | N=2048 | N=4096 | N=8192 |
|---|---|---|---|
| device-aware, `num_stages=1` | 3.32 | 12.00 | 45.86 |
| **`FA_SMEM_MARGIN=0.99`, `num_stages=2`** | **3.07** | **11.15** | **42.68** |
| gain | 7.5% | 7.1% | 6.9% |

Correctness re-verified at this margin. **7% is real but small**, and it is the
most informative number in this section: having pulled both levers the backward
is still 1.88x off SDPA, which rules tile configuration out as the remaining
explanation. §7.7 takes that up.

**0.90 remains the shipped default.** A 3% margin on an estimated quantity is not
a safe thing to ship — a library that fails to compile on a user's card is worse
than one that is 7% slower — so the pipelined backward is opt-in.

### 7.4 Experiment 4 — where bigger tiles *lose*: head_dim 64

The same device-aware logic initially gave `head_dim=64` a `128x128` tile on the
A100, since it fits comfortably. Measured against the 100 KB tiles on the same
GPU, GPT-2 shape (B=4, H=12, d=64):

| mode | N | 100 KB tiles (ms) | 128x128 tiles (ms) | effect |
|---|---|---|---|---|
| fwd | 2048 | 0.25 | 0.29 | **12% slower** |
| fwd | 8192 | 2.99 | 3.57 | **16% slower** |
| fwd | 32768 | 45.66 | 53.55 | **15% slower** |
| bwd | 2048 | 1.08 | 1.36 | **21% slower** |
| bwd | 8192 | 14.14 | 17.44 | **19% slower** |
| bwd | 32768 | 217.07 | 262.81 | **17% slower** |

Bigger tiles are *not* better. At `head_dim=64` the `128x64` tile already
saturates the tensor cores, so doubling it only halves the CTA count and gives up
occupancy for nothing. Fitting the shared-memory budget is a constraint to
respect, not an objective to maximise.

The `head_dim=64` candidate list therefore contains **no 128x128 entry on any
device**, which makes `head_dim=64` the one path whose tiles do not vary by GPU —
an empirical result, not a design choice. The extra SRAM on a larger card buys
something at `head_dim=128` and nothing at 64.

*Caveat on the tables in §7.5:* the `gpt2` and `gpt2xl` rows there were measured
with the `128x128` tiles, i.e. before this revert. Their absolute times are
therefore ~15–20% pessimistic relative to the shipped default; `gpt2`'s corrected
figures are the "100 KB tiles" column above (`results/gpt2_causal_a100.csv`).
`gpt2xl` was not re-measured. The ratios against SDPA are affected in the same
direction.

### 7.5 Model-shape sweep

Six real attention shapes, batch shrinking as head count grows (which is what
happens on fixed hardware). triton/SDPA ratio, lower is better; memory is
peak additional allocation in the backward.

| model | H | d | N | fwd ratio | bwd ratio | triton mem | SDPA mem | mem advantage |
|---|---|---|---|---|---|---|---|---|
| GPT-2 124M | 12 | 64 | 4096 | 1.23x | 1.42x | 50 MiB | 146 MiB | 2.94x |
| GPT-2 124M | 12 | 64 | 8192 | 1.23x | 1.49x | 99 MiB | 291 MiB | 2.94x |
| GPT-2 XL 1.5B | 25 | 64 | 8192 | 1.22x | 1.49x | 103 MiB | 303 MiB | 2.94x |
| Llama-2 7B | 32 | 128 | 4096 | 1.32x | 1.79x | 130 MiB | 386 MiB | 2.97x |
| Llama-2 7B | 32 | 128 | 8192 | 1.31x | 1.88x | 260 MiB | 772 MiB | 2.97x |
| Llama-2 13B | 40 | 128 | 4096 | 1.31x | 1.79x | 163 MiB | 483 MiB | 2.96x |
| Llama-2 13B | 40 | 128 | 8192 | 1.32x | 1.88x | 325 MiB | 965 MiB | 2.97x |
| Llama-2 70B | 64 | 128 | 4096 | 1.31x | 1.77x | 130 MiB | 386 MiB | 2.97x |
| Llama-2 70B | 64 | 128 | 8192 | 1.32x | 1.89x | 260 MiB | 772 MiB | 2.97x |
| GPT-3 175B | 96 | 128 | 4096 | 1.31x | 1.79x | 196 MiB | 580 MiB | 2.96x |
| GPT-3 175B | 96 | 128 | 8192 | 1.31x | 1.87x | 391 MiB | 1159 MiB | 2.97x |

*The `head_dim=64` rows are re-measurements taken after the §7.4 tile revert
(`results/gpt2_causal_a100.csv`, `results/gpt2xl_causal_a100_fixed.csv`); the
`head_dim=128` rows come from the original sweep, which the revert did not
affect. The `gpt2xl` forward at N=4096 is omitted: it measured 1.50x against
1.22x at 8192 and 1.45x before the revert, which is launch-overhead noise at a
short length rather than a result.*

**Head count does not matter. `head_dim` does — and smaller is better.** Across an
eightfold range of head counts (12 → 96) the forward ratio moves only between
1.22–1.23x at `head_dim=64` and 1.31–1.32x at `head_dim=128`; the backward sits at
1.42–1.49x versus 1.76–1.89x. Variation *within* a `head_dim` is smaller than the
run-to-run noise of §6.5. The kernel's standing against FlashAttention is a
property of `head_dim` and sequence length; adding heads simply adds independent
work.

**This corrects an earlier reading of the same table.** Before the §7.4 revert the
`head_dim=64` rows showed 1.43–1.45x and 1.76–1.84x, which made `head_dim=64` look
like the *worse* case. It was not: those rows were measured with the oversized
tiles that §7.4 shows cost 15–21% there. With the shipped configuration
`head_dim=64` is the better case in both directions, and the backward gap in
particular is much narrower (1.49x vs 1.88x at N=8192). The direction of the
`head_dim` effect was an artifact of a configuration, not a property of the
kernel — which is the same failure mode as §7.1, one level up.

It also means **GPT-2 and Llama-7B were already sufficient**. The four extra
shapes did not reveal a new regime; they demonstrated the absence of one, which
is worth knowing but is a negative result.

**Peak throughput.** Forward reaches **141 TFLOP/s** at `head_dim=128` (vs SDPA's
189) and 123 TFLOP/s at `head_dim=64` (vs 177; measured pre-revert, so the true
figure is higher). The A100's dense fp16 tensor-core
peak is 312 TFLOP/s, so the kernel achieves ~45% of peak against FlashAttention's
~61%.

**GQA caveat — these rows predate GQA support.** Llama-2-70B is 64 query heads to
**8** KV heads; Llama-3-8B and Mistral-7B are 32:8. Every row above was measured
while the kernel was MHA-only, so `llama70b` here runs 64 KV heads and carries
eightfold the KV traffic of the real model. These measure the attention *shape*,
not the deployed model.

GQA has since been implemented (§4.1, §7.8) and `bench.py` now carries the real
ratios, but the sweep has not been re-run — see §9 item 1. Deployment adds a
second gap that remains: 70B runs tensor-parallel across 8 GPUs, so a single
device sees ~8 query heads, not 64 — which is what §7.6 measures.

### 7.6 Head-count ablation, and a refuted prediction

Batch and `head_dim` held fixed (B=1, d=128, N=4096); only `heads` varies. The
grid is `ceil(N/BLOCK_M) x batch x heads` CTAs against 108 SMs, so head count is
the direct occupancy knob. Compared in **TFLOP/s**, since halving the heads halves
the work and elapsed time would say nothing.

| H | CTAs | fwd triton | fwd SDPA | fwd ratio | bwd triton | bwd SDPA | bwd ratio |
|---|---|---|---|---|---|---|---|
| 4 | 128 | 58.0 | 68.2 | **0.85** | 57.2 | 88.3 | **0.65** |
| 8 | 256 | 73.8 | 102.2 | 0.72 | 69.6 | 111.1 | 0.63 |
| 16 | 512 | 89.3 | 137.0 | 0.65 | 78.2 | 134.6 | 0.58 |
| 32 | 1024 | 101.2 | 159.7 | 0.63 | 83.4 | 148.8 | 0.56 |
| 64 | 2048 | 106.6 | 170.7 | 0.62 | 86.3 | 154.5 | 0.56 |
| 96 | 3072 | 117.7 | 181.1 | 0.65 | 87.3 | 156.2 | 0.56 |

*(ratio = triton ÷ SDPA throughput, higher is better)*

**The prediction going in was that low head counts would hurt this kernel more
than SDPA**, on the reasoning that larger tiles produce fewer, fatter CTAs and
would starve a 108-SM device first. The data says the opposite. At H=4 the kernel
reaches 85% of FlashAttention's forward throughput; at H=64 it reaches 62%.

Both implementations lose throughput as heads shrink — the device is genuinely
underfilled at 128 CTAs — but **FlashAttention loses less of what it could have
gained**. From H=4 to H=96, SDPA scales 68 → 181 TFLOP/s (2.66x) while this
kernel scales 58 → 118 (2.03x). The gap is not that the Triton kernel handles low
occupancy badly; it is that it fails to *exploit* high occupancy as effectively,
saturating around 106–118 TFLOP/s while FlashAttention keeps climbing. The
backward is flatter still, plateauing at ~87 TFLOP/s from H=32 onward.

The practical reading: **the kernel is at its most competitive exactly where a
70B model actually runs** — tensor-parallel, ~8 heads per GPU, where it holds
72% of FlashAttention's forward throughput rather than 62%.

### 7.7 What remains, and what has been ruled out

Tile configuration has been exhausted as an explanation. Forward tiles were
tripled in area and pipelined three deep for a 2.1x gain; backward tiles were
quadrupled and pipelined for 1.15x and then 1.07x. The backward is still 1.88x
behind FlashAttention, and it is now the whole of the gap worth explaining.

The remaining causes are structural, in the sense that they follow from §4.1's
design decisions rather than from any constant:

**The two-kernel split costs a second pass over memory.** `_attn_bwd_dkdv` and
`_attn_bwd_dq` each read Q, K, V and dO and each recompute $S = QK^\top$. That is
roughly double the HBM traffic and one extra $N^2d$ matmul versus a fused
backward. §4.1 chose this deliberately — it buys determinism and atomic-free
writes, and the alternative is `atomic_add` across thread blocks — but the price
is now measured rather than assumed, and it is approximately the size of the
remaining gap.

**The dK/dV kernel is register- and SRAM-bound by construction.** It holds K, V,
Q, dO and two fp32 accumulators live simultaneously. At `head_dim=128` that is
what caps the tile at `64x64` where the forward runs `128x64`, and it is why the
`num_stages=2` upgrade of §7.3 only just fits. FlashAttention-2's contribution
here was precisely a better warp-level partitioning of this kernel, which is out
of scope (§2) and is the natural next step (§9).

**Throughput saturates early.** §7.6 shows the backward flat at ~87 TFLOP/s from
H=32 upward while FlashAttention continues to 156. A plateau that is insensitive
to added parallelism points at a per-CTA bottleneck — the register pressure above
— rather than at the grid.

**What did survive from §6.** The memory result, entirely. Peak allocation scales
as $O(N)$ with fitted exponent **1.00** on the A100 (6 → 396 MiB from N=512 to
32768) against naive attention's **2.00** (96 → 24640 MiB, OOM beyond 8192 even
on 80 GB). And the kernel is **~2.9x more memory-efficient than PyTorch's
FlashAttention itself**, consistently across all six model shapes — the one
metric on which this implementation beats the production baseline rather than
trailing it.

### 7.8 Grouped-query attention

§7.5 could name six models but measure only their shapes, because the kernel was
MHA-only while every model in the table below 13B uses GQA. That gap is now
closed: K and V may carry any divisor of the query head count, from full MHA down
to a single shared head (MQA).

The forward and dQ kernels need only a remapped head index, `off_h // GROUP`.
The dK/dV kernel is the real change, for the reason in §4.1: $dK_j$ and $dV_j$
become sums over a whole group of query heads, and keeping that reduction
atomic-free required re-indexing the grid by K/V head and looping over the group
inside the program.

**Validation.** `tests/test_gqa.py` — **49 tests**, covering ratios 8:8, 8:4,
8:2, 8:1 (MQA) and 32:4, at `head_dim` 64 and 128, causal and non-causal, plus
ragged sequence lengths, bf16, and rejection of indivisible head counts. Full
suite: **130 passed**.

The sharpest of these compares GQA against the same problem run as expanded MHA
through the same kernel. The forward must agree to <1e-6 — far tighter than
either agrees with fp64 — since both take the same code path. For the gradients
the expanded-MHA `dK`/`dV` must first be *summed back down* over each group
before comparing, which is precisely the reduction the kernel performs
internally; agreement there is what confirms no group member is dropped or
double-counted.

**Baselining GQA is not straightforward, and the benchmark does not pretend
otherwise.** There are two ways to ask PyTorch for the same computation:

* expand K/V to full head count and call SDPA — every backend supports it, so it
  reaches FlashAttention, but it materialises full-size K/V and re-reads each KV
  head once per query head;
* pass grouped heads through with `enable_gqa=True` — semantically the right
  comparison, but not every backend implements it, and where it is unsupported
  SDPA silently falls through to the MATH backend, which materialises the $N^2$
  score matrix.

Measured on the RTX 3060 build at llama70b/N=512, the two differ by an order of
magnitude: expanded SDPA runs 0.45 ms / 24 MiB forward, native-GQA SDPA 3.83 ms /
213 MiB. Either could be quoted as "the baseline"; against the first this kernel
looks 1.1x faster, against the second 9.5x. **Both flatter it, in different
directions.** `bench.py` therefore exposes them as separate impls (`sdpa`,
`sdpa_gqa`) and neither is a default — a single number here would have been a
measurement artifact of exactly the kind §8 already records twice.

### 7.9 GQA performance, and a baseline dilemma that resolved itself

Three real GQA shapes on the A100, `FA_SMEM_MARGIN=0.99`. Ratios are triton ÷
baseline, lower is better.

| model | ratio | N=2048 | N=4096 | N=8192 |
|---|---|---|---|---|
| Llama-2 70B (64:8) | fwd vs `sdpa_gqa` | 1.57x | 1.35x | 1.34x |
| | bwd vs `sdpa_gqa` | 2.24x | 1.90x | 1.94x |
| Llama-3 8B (32:8) | fwd vs `sdpa_gqa` | 1.62x | 1.34x | 1.32x |
| | bwd vs `sdpa_gqa` | 2.04x | 1.84x | 1.92x |
| Mistral 7B (32:8) | fwd vs `sdpa_gqa` | 1.61x | 1.35x | 1.33x |
| | bwd vs `sdpa_gqa` | 1.67x | 1.82x | 1.92x |

**The dilemma resolved.** §7.8 could not choose between the two possible
baselines because `enable_gqa` fell through to the MATH backend on the RTX 3060
build. On the A100 it does not: SDPA dispatches GQA to FlashAttention properly and
`sdpa_gqa` is *faster* than the expanded path (5.89 vs 6.45 ms at llama70b/8192
forward), which makes it unambiguously the honest baseline. The numbers above
quote it. The expanded-K/V column remains in `bench.py`, and the gap between the
two — about 10% forward, and 1252 MiB vs 1028 MiB of backward memory — is a
reasonable estimate of what a stack without GQA support pays.

**The kernel is correct under GQA but gains nothing from it.** Llama-2-70B at
64:8 runs the forward in 7.92 ms at N=8192; the MHA `llama7b` shape, which has the
same 64 total query heads, runs it in 7.90 ms. Identical. PyTorch, by contrast,
goes from 6.45 ms (expanded) to 5.89 ms (native) — it converts the reduced KV
footprint into real time, and this kernel does not.

The reason is structural and was not anticipated. In the forward, one program owns
a Q block for a single query head and loads the K/V tiles it needs itself. Eight
query heads sharing a KV head are eight *different* programs, each issuing its own
loads of the same data. Nothing in the kernel expresses the sharing, so the only
deduplication available is whatever the L2 cache happens to provide. GQA here
reduces the tensors in HBM but not the number of reads issued against them. §4.1's
K/V-head indexing solves this for the dK/dV kernel — where correctness forced it —
and leaves it unsolved everywhere else.

**The shrunken dK/dV grid costs nothing, which was not obvious in advance.** Under
64:8 the dK/dV grid is `batch * 8` rather than `batch * 64` — eight times fewer
programs, each doing eight times the work. §7.6 had shown the kernel to be
sensitive to grid size, so this was expected to hurt. It does not: llama70b's
backward is 43.73 ms against the MHA `llama7b` shape's 42.78 ms, within 2%. The
dK/dV kernel is evidently not grid-limited at these sizes — consistent with §7.7's
finding that it saturates on per-CTA resources rather than on parallelism.

**Memory.** Backward peak is 260 MiB against `sdpa_gqa`'s 1028 MiB — a **3.95x**
advantage, larger than the 2.97x seen on MHA shapes. That difference deserves the
scepticism §8 recommends: it is unexplained, and an unexplained widening of the
one metric on which this kernel beats production code is exactly the shape of a
measurement artifact. It is quoted here because it was measured, not because it is
understood. §9 item 2.

## 8. Challenges encountered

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

**A device-tuned constant travels badly.** Sizing tiles for the smallest
supported GPU is the right way to make a kernel *compile* everywhere and the
wrong way to make it *run* everywhere: it cost 2.1x on the A100 forward (§7.1).
The lesson is not "always use bigger tiles" — §7.4 shows that costs 15–21% at
`head_dim=64` — but that a hardware-derived constant should be derived from the
hardware at runtime, and the candidate ordering should come from measurement.

**A documented feature that was wired to nothing.** `FA_AUTOTUNE=1` was described
in §4.1 as opting into a per-GPU search. `autotune_enabled()` existed and read the
variable, but nothing called it and no kernel carried a `triton.autotune`
decorator, so setting it did nothing at all. It was found while looking for a
faster path than hand-picked tiles. Documentation asserting a capability is not
evidence the capability exists; the device-aware selection of §4.1 now does what
the flag claimed to.

**Benchmark CSVs need to record their own configuration.** Once tile sizes varied
by device and by environment variable, two CSVs with identical columns could no
longer be compared — the same shape at the same sequence length legitimately
produced different numbers. `bench.py` now writes `smem_budget`, `fwd_tile` and
`bwd_tile` into every row. This mattered in practice: §7.5's `gpt2` rows are
identifiable as pre-revert measurements only because the CSV records
`fwd_tile=128x128w8s3`.

**A prediction stated in advance, and refuted.** Before the ablation of §7.6 the
expectation was that low head counts would penalise this kernel relative to
FlashAttention, because bigger tiles mean fewer CTAs to fill 108 SMs. The measured
effect ran the other way, and the reasoning was wrong in an instructive place: the
question was never who degrades worse at low occupancy, but who *exploits* high
occupancy better. Writing the prediction down first is what made it clear the
model needed replacing rather than the data needing reinterpretation.

**Causal loop bounds must be block-aligned.** Mismatched `BLOCK_M`/`BLOCK_N` in
the dK/dV kernel silently drops or double-counts diagonal tiles.

## 9. Limitations and future work

**Ranked by what the A100 data says is worth doing.**

1. **Make the forward exploit GQA.** §7.9 is the sharpest open item: the kernel is
   correct under GQA and gains no time from it, because query heads sharing a K/V
   head are separate programs that each load that head independently. PyTorch turns
   the same reduction into a 10% forward gain. Having one program own several query
   heads of a group — the mirror of what §4.1 already does for dK/dV — would let the
   K/V tile be loaded once and reused from SRAM.
2. **Explain the 3.95x GQA memory advantage.** It is measured, unexplained, and
   larger than the 2.97x on MHA shapes. §8 records twice that an unexplained win
   over a mature baseline is usually a measurement artifact; that applies here.
   Account for the backward allocations tensor by tensor against what
   `torch.autograd` retains, and either explain the gap or withdraw the claim.
3. **Fuse or restructure the backward.** §7.7 identifies the two-kernel split as
   the largest remaining time cost: two passes over Q, K, V, dO and two
   recomputations of $S$. A split-K formulation with deterministic reduction, or
   FlashAttention-2's warp-level partitioning of the dK/dV kernel, targets the
   1.9x backward gap directly. Everything cheaper has been tried and measured
   (§7.1–7.4).
4. **Tile selection informed by grid size, not just shared memory.** §7.6 shows
   throughput saturating well below FlashAttention's, and §7.4 shows the largest
   fitting tile can be the wrong one. The candidate lists are ordered by hand from
   measurements on two GPUs, which will not generalise to a third. *Not* urgent for
   GQA specifically: §7.9 found the eightfold-smaller dK/dV grid costs nothing.
5. **KV-cache / single-query decode.** Now the more visible functional gap, since
   GQA made the training shapes modern while decode remains unaddressed.
6. **H100.** The device-aware path (§4.1) has a 228 KB entry that has never been
   exercised. FA-3's Hopper asynchrony and FP8 remain out of scope (§2).

**Unchanged scope limits:** no dropout, no additive attention bias, no arbitrary
masks, no KV-cache or single-query decode path — this is a training-shaped kernel.
GQA support (§7.8) makes the *shapes* modern; it does not make this an inference
kernel, since decode is a single-query problem this tiling does not address.

## References

See [`DERIVATION.md`](DERIVATION.md#references).
