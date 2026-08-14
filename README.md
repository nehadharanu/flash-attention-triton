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
| `flash_attn_triton/reference.py` | naive and SDPA baselines |
| `tests/` | correctness vs. fp64 ground truth, incl. a finite-difference gradient check |
| `benchmarks/` | runtime + peak-memory sweep, and plotting |
| **[`docs/DERIVATION.md`](docs/DERIVATION.md)** | the full derivation — start here |
| [`docs/REPORT.md`](docs/REPORT.md) | technical report |

## Supported

- fp16 and bf16, on Ampere (sm_80) or newer
- causal and non-causal
- `head_dim` up to 128, including non-powers-of-two
- any sequence length (no padding to a block multiple required)
- unequal query/key lengths for cross-attention
- non-contiguous inputs, e.g. the usual `(B,N,H,D) → (B,H,N,D)` transpose

**Not supported:** dropout, attention bias, arbitrary masks, GQA/MQA, KV-cache
decode, fp32 inputs.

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

### Measured results (RTX 3060, fp16, causal, GPT-2 shape B=4 H=12 d=64)

| seqlen | naive fwd+bwd | SDPA fwd+bwd | **Triton fwd+bwd** | naive mem | **Triton mem** |
|---|---|---|---|---|---|
| 512 | 2.34 ms | 0.69 ms | **0.63 ms** | 96 MiB | **6 MiB** |
| 2048 | 35.52 ms | 7.73 ms | **7.34 ms** | 1540 MiB | **25 MiB** |
| 8192 | OOM | 117.77 ms | **106.78 ms** | OOM | **99 MiB** |

Memory scales as $O(N)$ (fitted exponent 1.00) against naive attention's
$O(N^2)$ (1.98) — a **62x** reduction at $N=2048$, and the naive baseline cannot
run at all beyond that on 12 GB. Speed is at parity-to-1.10x versus SDPA.

**Read [§6.1 of the report](docs/REPORT.md#61-a-caveat-that-shapes-every-comparison-below)
before quoting the SDPA comparison:** PyTorch's *Windows* builds ship without a
FlashAttention backend, so on Windows `sdpa` is the memory-efficient kernel, not
FlashAttention. Re-run on Linux for a true FlashAttention comparison.

## References

Dao et al., *FlashAttention* (NeurIPS 2022) · Dao, *FlashAttention-2* (2023) ·
Shah et al., *FlashAttention-3* (2024) · Rabe & Staats, *Self-attention Does Not
Need O(n²) Memory* (2021) · Milakov & Gimelshein, *Online normalizer calculation
for softmax* (2018).
