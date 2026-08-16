# Rederiving FlashAttention

**A case study in GPU kernel engineering**

A forward *and* backward FlashAttention implementation written from scratch in
Triton, with the gradients derived by hand — then measured honestly against the
production kernel it imitates, on the GPU that kernel was published against.

| | |
|---|---|
| **Language** | Triton / Python |
| **Hardware** | A100 80GB · RTX 3060 |
| **Tests** | 130 passing |
| **Baseline** | PyTorch SDPA, FlashAttention backend (verified present at runtime) |

---

## The problem

Attention is memory-bound, not compute-bound. On an A100, fp16 tensor cores run
at ~312 TFLOP/s against ~1.5 TB/s of HBM bandwidth — roughly 200 FLOPs per byte
moved. Attention's two matmuls clear that bar easily; the softmax between them
does not. It reads and writes the entire $N \times N$ score matrix while doing
constant work per element, so at long sequence lengths the kernel spends its time
moving a matrix, not multiplying one. FlashAttention removes the matrix by fusing
the operation and computing the softmax incrementally over tiles held in SRAM.

That much is public. What is not public is the part an engineer actually has to
decide.

### The specific person, and what they cannot find out

An ML systems engineer has a model that needs something the `flash-attn` library
does not do — a custom mask, a fused bias, a different numeric contract, a new
accelerator. The question in front of them is whether to write the kernel
themselves. Every public source answers a *different* question:

- The papers report what a fully tuned, multi-year CUDA implementation achieves.
  That is a ceiling, not a forecast for a first attempt.
- Library benchmarks compare FlashAttention to naive attention — a comparison
  that cannot lose, and therefore says nothing about the margin that matters.
- Tutorial ports report a working kernel and stop before the backward pass, which
  is where the real difficulty and most of the runtime live.

So the engineer cannot answer: *if I write this myself and tune it seriously, how
far behind the production kernel do I land, in which direction, and what does the
gap actually consist of?* That is the asymmetry this project attacks. It is
closed by building the thing, tuning it until the cheap wins are exhausted, and
publishing the distance — including the parts that came out worse than expected.

---

## What I built

A drop-in attention operator. The distinguishing constraint: the backward pass is
**hand-derived and hand-written**. Applying `torch.autograd` to a tiled forward
pass would reconstruct the $N \times N$ matrix in the backward graph and forfeit
the entire point, so the gradients were derived on paper — the key identity being
$dS_{ij} = P_{ij}(dP_{ij} - D_i)$ with $D_i = \sum_d O_{id}\,dO_{id}$ — and then
implemented as kernels that recompute the score tiles instead of storing them.

```
HBM        Q, K, V          O              L                 S = QKᵀ
           inputs           output         logsumexp, fp32   ┄ never allocated ┄
           fp16/bf16                       O(N)

              ↕  tiles streamed in / accumulators written out

SRAM       _attn_fwd              online softmax; running max m, sum ℓ,
kernels                           rescale by α = e^(m_old − m_new)

           _attn_bwd_preprocess   D = rowsum(O ⊙ dO)

           _attn_bwd_dkdv         1 program per K/V block *per K/V head*;
                                  loops the GQA group internally

           _attn_bwd_dq           1 program per Q block
```

Two design decisions carry most of the character of the result, and both trade
speed for a property:

- **The backward is split into two kernels, not fused into one.** dK/dV reduce
  over queries while dQ reduces over keys; fusing them forces one reduction
  across thread blocks, meaning `atomic_add` — non-deterministic, and slow in
  fp16. Splitting costs an extra $QK^\top$ recomputation and one extra pass over
  memory. It buys bitwise-reproducible gradients and exactly one write per output
  element.
- **Grouped-query attention is indexed by K/V head, not query head.** Under GQA
  each $dK_j$ is a sum over a whole group of query heads. Parallelising over
  query heads would split that reduction across programs and reintroduce the
  atomics the split was chosen to avoid — so the dK/dV grid is indexed by K/V
  head and loops the group inside the program. `GROUP` is a `constexpr`, so plain
  MHA unrolls the loop away and takes the original code path exactly.

Also handled: causal block-skipping (whole tiles above the diagonal are never
loaded, so causal masking is genuinely ~2x cheaper rather than 2x masked), fp32
accumulators under fp16 I/O, base-2 exponentials with $\log_2 e$ folded into the
score scale, and a finite sentinel instead of $-\infty$ so padding rows cannot
produce NaN.

---

## The measurable improvement

The headline number is a before/after on a change I made, not a claim about the
design: **selecting tile sizes from the running device's shared-memory budget
made the A100 forward pass 2.1x faster.**

| | |
|---|---|
| **2.1x** | Forward, before → after. Device-aware tiles vs. tiles hardcoded for a consumer GPU, `head_dim`=128 |
| **2.94x lower** | Peak memory vs. FlashAttention, consistently across all six model shapes |
| **1.22x behind** | Forward vs. FlashAttention at `head_dim`=64; 1.31x at 128 |
| **1.42x behind** | Backward vs. FlashAttention at `head_dim`=64; 1.88x at 128 — the real gap |

The tile result deserves its own sentence because of what caused it. Block sizes
tuned on an RTX 3060 — 100 KB of shared memory per SM — were left hardcoded, and
the A100 has 164 KB. The kernel was correct, the tests passed, and it was leaving
more than half its forward throughput unused for no reason visible in any output.
`utils.py` now queries the device through Triton's driver and picks the largest
tile in a per-`head_dim` candidate list that fits within a margin.

> The candidate lists are ordered by **measurement, not by size**. At
> `head_dim`=128 the largest fitting tile is fastest. At `head_dim`=64 the
> largest fitting tile is **15–21% slower** than a smaller one — so no 128x128
> candidate is listed there at all. "Fill the SRAM" is wrong half the time, and
> only a measurement says which half.

### Standing against production FlashAttention

Six MHA shapes and three GQA shapes, A100 80GB, fp16, causal, N=8192. Ratios are
this kernel ÷ PyTorch SDPA — lower is better; the FlashAttention backend was
confirmed present at runtime rather than assumed.

| Model shape | Q heads | KV heads | head_dim | Forward | Backward | Peak memory |
|---|---|---|---|---|---|---|
| *Multi-head attention* | | | | | | |
| GPT-2 124M | 12 | 12 | 64 | 1.23x | 1.49x | **2.94x lower** |
| GPT-2 XL 1.5B | 25 | 25 | 64 | 1.22x | 1.49x | **2.94x lower** |
| Llama-2 7B | 32 | 32 | 128 | 1.31x | 1.88x | **2.97x lower** |
| Llama-2 13B | 40 | 40 | 128 | 1.32x | 1.88x | **2.97x lower** |
| Llama-2 70B | 64 | 64 | 128 | 1.32x | 1.89x | **2.97x lower** |
| GPT-3 175B | 96 | 96 | 128 | 1.31x | 1.87x | **2.97x lower** |
| *Grouped-query attention* | | | | | | |
| Llama-2 70B | 64 | 8 | 128 | 1.34x | 1.94x | **3.95x lower** |
| Llama-3 8B | 32 | 8 | 128 | 1.32x | 1.92x | **3.95x lower** |
| Mistral 7B | 32 | 8 | 128 | 1.33x | 1.92x | **3.95x lower** |

*GQA rows are measured against `enable_gqa=True` SDPA, which on the A100
dispatches to FlashAttention and is faster than the expanded-K/V path — so it is
the harder and therefore honest baseline.*

Read plainly: **slower than production FlashAttention in both directions, and
materially more memory-efficient than it.** The forward reaches 141 TFLOP/s —
about 45% of the A100's dense fp16 peak, against FlashAttention's ~61%. Against
naive materialised attention the memory scaling is $O(N)$ with a fitted exponent
of **1.00** versus **2.00**: 6 MiB against 96 MiB at N=512, and 396 MiB at
N=32768 where the naive path cannot run at all on 80 GB.

The ratios are flat across an eightfold range of head counts, which is itself the
finding: this kernel's standing against FlashAttention is a function of
`head_dim` and sequence length, not of model size. Four of the six shapes in that
table demonstrated the *absence* of a new regime rather than the presence of one
— a negative result, and worth the runs.

---

## Verified vs. inferred

### Verified — measured

- **Correctness against fp64, not against another fp16 kernel.** Ground truth is
  computed in double precision; the kernel must land no further from it than
  naive fp16 attention does. The claim under test is "as accurate as ordinary
  fp16 attention", which scales correctly with sequence length — a fixed `atol`
  would just encode the reference's own error.
- **The derivation itself**, via a finite-difference directional-derivative check
  — which tests the math, not merely its transcription against another
  implementation of the same formula.
- **Determinism.** Repeated backward passes are bit-identical.
- **Causal structure**, bit-exactly: perturbing a future key cannot change an
  earlier output.
- **The edges.** Ragged lengths {1, 17, 63, 100, 255, 513}, non-power-of-two head
  dims {16, 40, 48, 72, 96}, cross-attention shapes, bf16, and extreme score
  magnitudes that would overflow without the running-max subtraction. 130 tests,
  49 of them GQA-specific.
- **The GQA reduction**, by running the same problem as expanded MHA through the
  same kernel and summing the expanded dK/dV back down per group — which is
  exactly what confirms no group member is dropped or double-counted.
- **Every timing number**, on named hardware with the available SDPA backends
  printed at startup, so a stale log cannot be misread as a FlashAttention
  comparison.

### Inferred — my best explanation of the measurements

- **That the two-kernel split accounts for most of the remaining backward gap.**
  The reasoning is sound — two passes over Q, K, V, dO and two recomputations of
  S is roughly double the traffic, and that is about the size of the 1.88x gap —
  but I have not built the fused variant, so this is consistent-with, not
  demonstrated.
- **That register and SRAM pressure in the dK/dV kernel is the binding
  constraint.** Supported by two independent observations (the tile caps at 64x64
  where the forward runs 128x64; throughput plateaus at ~87 TFLOP/s regardless of
  added parallelism) but not profiled at the occupancy level.
- **That L2 caching is why GQA yields no forward speedup.** The mechanism is
  clear from the code — sharing is not expressed anywhere in the forward — but
  the specific claim about what L2 does or does not dedupe is an inference from
  timing, not a cache measurement.
- **The 3.95x GQA memory advantage.** Measured, reproducible, and *unexplained*.
  See the limitation below; I do not currently stand behind it as a result.

---

## Failure modes

### Loud failures — it refuses

fp32 inputs, `head_dim` above 128, a query head count not divisible by the KV
head count, and pre-Ampere hardware are all rejected at the API boundary with a
stated reason rather than producing wrong numbers. Dropout, additive attention
bias, arbitrary masks and KV-cache decode are simply not implemented: this is a
training-shaped kernel, and GQA support makes its *shapes* modern without making
it an inference kernel, since decode is a single-query problem this tiling does
not address.

### Quiet failures — it works, slowly

- **Wrong tiles on an unrecognised device.** The candidate lists were ordered by
  hand from measurements on exactly two GPUs. On a third, the fallback is a
  conservative 100 KB assumption — safe, and on an A100 that assumption cost
  2.1x. Nothing in the output announces it. The H100's 228 KB path exists and has
  never once been exercised.
- **GQA buys correctness, not speed.** At 64:8, the forward runs 7.92 ms; the
  equivalent MHA shape runs 7.90 ms — identical. PyTorch converts the same
  reduction into a 10% gain. Eight query heads sharing a KV head are eight
  separate programs, each issuing its own loads of the same data; nothing in the
  forward expresses the sharing. A user would reasonably expect GQA to be faster
  here, and it is not.
- **Low occupancy at short sequences.** The grid is
  `ceil(N/BLOCK_M) x batch x heads` against 108 SMs, so small shapes underfill
  the device. Interestingly this is where the kernel is *most* competitive — 85%
  of FlashAttention's forward throughput at 4 heads versus 62% at 64 — because it
  fails to exploit high occupancy rather than failing to tolerate low occupancy.
  That was the opposite of my prediction going in, and the prediction is kept in
  the report as refuted rather than deleted.

### The limitation it cannot verify

> **The kernel cannot tell you whether its own memory advantage is real.** It
> measures peak allocation through `torch.cuda` and reports 2.94–2.97x lower than
> PyTorch's FlashAttention on MHA — and **3.95x** on GQA. That widening is
> unexplained. This project's own history contains two cases where an unexplained
> win over a mature baseline turned out to be a measurement artifact: a FLOP
> counter that was wrong by 2x in the flattering direction, and an apparent
> backward win on the RTX 3060 that evaporated once a real FlashAttention
> baseline was available instead of the memory-efficient backend Windows wheels
> ship with. The same scepticism applies here, and nothing in the harness can
> resolve it. Settling it requires accounting for the backward allocations tensor
> by tensor against what `torch.autograd` retains — and until that is done the
> honest statement is that the number was measured, not that it is understood.

---

## Run it

> **There is no clickable demo, and there cannot be one.** This is a CUDA kernel,
> not a web app — it JIT-compiles through Triton against a specific GPU
> architecture and will not execute in a browser, a sandbox, or on CPU. The
> shapes it exists to serve make that worse rather than better: the numbers on
> this page were measured at N=8192 with 32–96 attention heads, which allocates
> tens of gigabytes of Q/K/V and needs an A100-class device to run at all. A
> hosted demo would either have to shrink the problem until it no longer
> demonstrates anything — small shapes underfill the device and measure launch
> overhead, not the kernel — or keep an 80 GB GPU running behind a public URL. So
> what follows is the reproduction path instead: the exact commands, on a rented
> A100, producing the CSVs committed in this repository.

The operator composes inside an ordinary autograd graph — including grouped K/V,
where K and V simply carry fewer heads than Q:

```python
import torch
from flash_attn_triton import flash_attention

# Llama-3-8B attention shape: 32 query heads, 8 KV heads
q = torch.randn(2, 32, 8192, 128, dtype=torch.float16, device="cuda", requires_grad=True)
k = torch.randn(2,  8, 8192, 128, dtype=torch.float16, device="cuda", requires_grad=True)
v = torch.randn(2,  8, 8192, 128, dtype=torch.float16, device="cuda", requires_grad=True)

out = flash_attention(q, k, v, causal=True)   # (B, H_q, N, D)
out.sum().backward()                          # dq, dk, dv from hand-written kernels
```

The full suite and the benchmark sweep, on any Linux CUDA box — Triton ships
inside the PyTorch wheel there, so PyTorch is the only dependency:

```bash
pip install -e ".[dev]"

pytest -q                       # 130 passed — fp64 ground truth, gradient check, GQA suite
bash scripts/runpod_setup.sh    # installs, tests, benchmarks, plots; fails fast if the
                                # FlashAttention backend is absent, so the baseline is
                                # never silently the memory-efficient one instead
```

Per-shape runs and the plots behind the table:

```bash
python benchmarks/bench.py --config llama3_8b --causal \
       --seqlens 2048,4096,8192 --csv results/llama3_8b.csv
python benchmarks/plot.py results/llama3_8b.csv --out results/llama3_8b.png
```

Every CSV and plot referenced above is committed under `results/`, alongside the
raw run logs. The derivation is in [`DERIVATION.md`](DERIVATION.md) and the full
technical report — including the four tuning experiments, the refuted prediction,
and the challenges log — is in [`REPORT.md`](REPORT.md).

---

*Benchmarks: A100 80GB (sm_80), Linux, PyTorch 2.7 + CUDA 12.6, fp16, causal,
N=8192 unless noted. Baseline is
`torch.nn.functional.scaled_dot_product_attention` with the FlashAttention
backend verified present at runtime. Earlier RTX 3060 figures appear in the
report and are marked as measured against the memory-efficient backend, because
PyTorch's Windows wheels ship without FlashAttention.*

*Beating the `flash-attn` library was never the goal — it carries years of
per-architecture tuning. The goal was to know the distance, and to be able to say
what it consists of.*
