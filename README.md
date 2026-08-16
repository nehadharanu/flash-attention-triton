# FlashAttention in Triton, from scratch

Forward **and** backward passes of FlashAttention, implemented as Triton kernels
with the gradients derived by hand — not a wrapper around `flash-attn`, and not
autograd applied to a tiled forward pass.

```python
import torch
from flash_attn_triton import flash_attention

q, k, v = (torch.randn(2, 32, 4096, 128, dtype=torch.float16,
                       device="cuda", requires_grad=True) for _ in range(3))

out = flash_attention(q, k, v, causal=True)   # (B, H, N, D)
out.sum().backward()                          # dq, dk, dv from custom kernels
```

The $N \times N$ attention matrix is never materialised, in either direction.

## What's here

| | |
|---|---|
| `flash_attn_triton/kernels/forward.py` | tiled forward with online softmax |
| `flash_attn_triton/kernels/backward.py` | `D = rowsum(O·dO)` preprocess, plus separate dK/dV and dQ kernels |
| `flash_attn_triton/interface.py` | `torch.autograd.Function` wrapper |
| `flash_attn_triton/reference.py` | naive and SDPA baselines (MHA and GQA) |
| `tests/` | correctness vs. fp64 ground truth, incl. a finite-difference gradient check and a grouped-query suite |
| `benchmarks/` | runtime + peak-memory sweep, and plotting |
| **[`docs/DERIVATION.md`](docs/DERIVATION.md)** | the full derivation — start here |
| [`docs/REPORT.md`](docs/REPORT.md) | technical report |
| [`docs/CASE_STUDY.md`](docs/CASE_STUDY.md) | short case study — the result, and what it cannot verify |

## Supported

- fp16 and bf16, on Ampere (sm_80) or newer
- causal and non-causal
- `head_dim` up to 128, including non-powers-of-two
- any sequence length (no padding to a block multiple required)
- unequal query/key lengths for cross-attention
- **grouped-query and multi-query attention** — pass K/V with fewer heads than Q
  (any divisor, down to a single shared KV head)
- non-contiguous inputs, e.g. the usual `(B,N,H,D) → (B,H,N,D)` transpose

**Not supported:** dropout, attention bias, arbitrary masks, KV-cache decode,
fp32 inputs.

## Install

### Linux (RunPod, Colab, most cloud GPUs) — recommended

Triton ships inside the PyTorch wheel on Linux, so PyTorch is the only dependency.

```bash
git clone <repo> && cd flash-attention-triton
pip install -e ".[dev]"
pytest -q
```

On RunPod, start from a PyTorch template (e.g. `runpod/pytorch:2.7.x-cu126`) and run:

```bash
bash scripts/runpod_setup.sh    # installs, tests, benchmarks, plots
```

### Windows

Two extra things are required compared to Linux.

**1. Triton.** There are no official Triton wheels for Windows. First check
whether your PyTorch build already ships one:

```powershell
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -c "import triton; print(triton.__version__)"
```

If that fails, install the community build — matching the Triton major/minor
version your torch expects, since a mismatched pair fails as obscure codegen
errors rather than a clean import error:

```powershell
.venv\Scripts\pip install triton-windows
```

Then `.venv\Scripts\pip install -e ".[dev]"`.

**2. An MSVC C++ toolchain.** Triton JIT-compiles each kernel by shelling out to
`cl.exe`, which is only on PATH inside a developer prompt. Install Visual Studio
Build Tools with the *Desktop development with C++* workload, then use the
provided launcher, which locates and initialises the toolchain for you:

```powershell
scripts\run_local.bat -m pytest -q
scripts\run_local.bat benchmarks\bench.py --config gpt2 --causal
```

Running `pytest` directly, outside that launcher, will fail at the first kernel
compile.

## GPU requirements

Ampere (sm_80) or newer. Turing will compile but lacks bf16 and has a tighter
shared-memory budget; anything older will not work.

| GPU | notes |
|---|---|
| RTX 3060 / 4090 (sm_86/89) | fine for development and testing; 100 KB shared memory per SM, so `head_dim=128` uses smaller tiles (handled automatically) |
| A100 (sm_80) | the GPU FlashAttention was published against — best choice for report numbers |
| H100 (sm_90) | works, but FA-3's Hopper-specific gains are out of scope here |

## Testing

```bash
pytest -q                       # full suite
pytest -q tests/test_backward.py
```

Correctness is measured against an **fp64** reference, not another fp16
implementation: the kernel must land no further from ground truth than naive
fp16 attention does. See [§5 of the report](docs/REPORT.md#5-validation-methodology)
for why that framing was chosen.

## Benchmarking

```bash
python benchmarks/bench.py --config gpt2 --causal \
    --seqlens 512,1024,2048,4096,8192 --csv results/gpt2.csv
python benchmarks/plot.py results/gpt2.csv --out results/gpt2.png
```

Compared against both PyTorch's SDPA (the fair speed baseline) and naive
materialised attention (the honest memory baseline).

### Measured results (A100 80GB, Linux, fp16, causal)

Benchmarked against PyTorch's **FlashAttention** backend — confirmed present at
runtime, not assumed. Ratios are triton ÷ SDPA, lower is better.

| model shape | H | H_kv | d | fwd | bwd | peak memory vs SDPA |
|---|---|---|---|---|---|---|
| GPT-2 124M | 12 | 12 | 64 | 1.23x | 1.49x | **2.94x lower** |
| GPT-2 XL 1.5B | 25 | 25 | 64 | 1.22x | 1.49x | **2.94x lower** |
| Llama-2 7B | 32 | 32 | 128 | 1.31x | 1.88x | **2.97x lower** |
| Llama-2 13B | 40 | 40 | 128 | 1.32x | 1.88x | **2.97x lower** |
| Llama-2 70B | 64 | 64 | 128 | 1.32x | 1.89x | **2.97x lower** |
| GPT-3 175B | 96 | 96 | 128 | 1.31x | 1.87x | **2.97x lower** |
| Llama-2 70B (GQA) | 64 | 8 | 128 | 1.34x | 1.94x | **3.95x lower** |
| Llama-3 8B (GQA) | 32 | 8 | 128 | 1.32x | 1.92x | **3.95x lower** |
| Mistral 7B (GQA) | 32 | 8 | 128 | 1.33x | 1.92x | **3.95x lower** |

*(N=8192; forward peaks at 141 TFLOP/s, ~45% of the A100's fp16 tensor-core peak.
The GQA rows are measured against `enable_gqa=True` SDPA, which on the A100
dispatches to FlashAttention and is faster than the expanded-K/V path — the
harder, and therefore honest, baseline. The MHA rows above them run each model's
attention *shape* at full KV heads, which for the GQA models is not the deployed
configuration; see [§7.5](docs/REPORT.md#75-model-shape-sweep).)*

**Honest summary:** slower than production FlashAttention — 1.22–1.34x on the
forward, 1.42–1.94x on the backward — and **2.9–4.0x more memory-efficient than
it**. The ratios are essentially flat across an eightfold range of head counts,
so standing against FlashAttention is a function of `head_dim`, not model size
([§7.5](docs/REPORT.md#75-model-shape-sweep)) — and smaller `head_dim` is the
better case in both directions.

Two results are worth reading before trusting the table. GQA is **correct but not
faster**: at 64:8 the forward runs 7.92 ms against the equivalent MHA shape's
7.90 ms, because query heads sharing a K/V head are separate programs that each
load it independently ([§7.9](docs/REPORT.md#79-gqa-performance-and-a-baseline-dilemma-that-resolved-itself)).
And the **3.95x GQA memory figure is unexplained** — larger than the 2.97x on MHA
shapes, quoted because it was measured, not because it is understood
([§9 item 2](docs/REPORT.md#9-limitations-and-future-work)).

Against naive materialised attention, memory scales as $O(N)$ (fitted exponent
1.00) versus $O(N^2)$ (2.00) — 6 MiB vs 96 MiB at $N=512$, and 396 MiB at
$N=32768$ where naive cannot run at all on 80 GB.

Getting there took four tuning experiments, all kept in
[§7 of the report](docs/REPORT.md#7-results--a100-80gb-a-real-flashattention-baseline):
block sizes tuned for a 3060 cost **2.1x** on the A100 forward, and — less
intuitively — the largest tile that *fits* is 15–21% slower at `head_dim=64`.

Earlier RTX 3060 numbers are in [§6](docs/REPORT.md#6-results--rtx-3060-no-flashattention-baseline).
They compare against PyTorch's *memory-efficient* backend, because Windows wheels
ship without FlashAttention — which is why §6 appeared to show a backward win and
§7 does not.

## References

Dao et al., *FlashAttention* (NeurIPS 2022) · Dao, *FlashAttention-2* (2023) ·
Shah et al., *FlashAttention-3* (2024) · Rabe & Staats, *Self-attention Does Not
Need O(n²) Memory* (2021) · Milakov & Gimelshein, *Online normalizer calculation
for softmax* (2018).
