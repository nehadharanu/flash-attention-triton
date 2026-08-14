# FlashAttention in Triton — Technical Report

> **Status: results pending.** Sections 1–5 and 7–8 are complete. Section 6
> contains empty result tables; they are filled by running
> `bash scripts/runpod_setup.sh` on a CUDA GPU, which writes `results/*.csv`.
> No numbers are recorded here that have not been measured.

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

> Not yet measured. Run `bash scripts/runpod_setup.sh`, then fill in from
> `results/*.csv`. Record the GPU, driver, torch and Triton versions — kernel
> numbers are meaningless without them.

**Environment:** _GPU:_ ___ · _driver:_ ___ · _torch:_ ___ · _Triton:_ ___

### 6.1 Correctness

| suite | result |
|---|---|
| `pytest -q` | _pending_ |
| worst-case forward error ratio vs. naive fp16 | _pending_ |
| worst-case backward error ratio vs. naive fp16 | _pending_ |

### 6.2 Runtime — causal, GPT-2 shape (B=4, H=12, d=64)

| seqlen | naive (ms) | SDPA (ms) | Triton (ms) | Triton TFLOP/s | vs. naive | vs. SDPA |
|---|---|---|---|---|---|---|
| 512 | | | | | | |
| 1024 | | | | | | |
| 2048 | | | | | | |
| 4096 | | | | | | |
| 8192 | | | | | | |
| 16384 | | | | | | |

### 6.3 Peak memory — same shapes

| seqlen | naive (MiB) | SDPA (MiB) | Triton (MiB) | predicted $N^2$ term (MiB) |
|---|---|---|---|---|
| 512 | | | | |
| 1024 | | | | |
| 2048 | | | | |
| 4096 | | | | |
| 8192 | | | OOM expected for naive | |

The load-bearing claim is the **shape** of these curves: naive memory should
grow quadratically in $N$ while Triton grows linearly. Quote the fitted
exponent, not just the endpoints.

### 6.4 Forward + backward, Llama-7B shape (B=2, H=32, d=128)

| seqlen | SDPA (ms) | Triton (ms) | ratio |
|---|---|---|---|
| 512 | | | |
| 1024 | | | |
| 2048 | | | |
| 4096 | | | |
| 8192 | | | |

### 6.5 Interpretation

_To write after measuring. Points worth addressing:_

- _Does memory scale linearly, and at what $N$ does naive attention OOM?_
- _What fraction of SDPA's throughput does the Triton kernel reach, and does the
  gap widen or narrow with $N$? A widening gap at large $N$ suggests a tiling or
  occupancy issue; a constant factor suggests fixed overhead._
- _Is the backward pass roughly 2.5x the forward, as the FLOP count predicts? If
  it is much worse, the recomputation is likely not the bottleneck — check
  occupancy and register pressure._
- _Where does causal block-skipping actually deliver ~2x, and where does it not
  (small $N$, where the diagonal tiles dominate)?_

## 7. Challenges encountered

_To complete during implementation. Candidates already visible in the code:_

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
