#!/usr/bin/env bash
# One-shot setup + validation on a fresh RunPod (or any Linux CUDA) pod.
#
#   bash scripts/runpod_setup.sh
#
# Assumes a PyTorch template (e.g. runpod/pytorch:2.7.x-cu126). Triton ships
# inside the PyTorch wheel on Linux, so there is no separate Triton install.
#
# Results are tagged with a GPU slug (a100, h100, ...) so a run on new hardware
# never overwrites the numbers the report already cites. Everything printed here
# is also teed to results/run_<slug>.log, which captures the SDPA backend list
# alongside the timings -- the log is the evidence that the `sdpa` column really
# was FlashAttention.

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results

# GPU slug for filenames: "NVIDIA A100-SXM4-80GB" -> a100, "NVIDIA GeForce RTX 3060" -> 3060.
# Match the model designation rather than taking the first word, which would
# collapse every RTX card to "rtx".
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
SLUG="$(echo "$GPU_NAME" | grep -oiE 'A100|H200|H100|A6000|A40|L40S|L4|V100|[0-9]{4}' \
  | head -1 | tr 'A-Z' 'a-z')"
SLUG="${SLUG:-gpu}"

exec > >(tee "results/run_${SLUG}.log") 2>&1

echo "==> environment"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
python -c "import torch, triton; print(f'torch {torch.__version__}  triton {triton.__version__}  cuda {torch.version.cuda}  device {torch.cuda.get_device_name(0)}')"
echo "gpu slug: ${SLUG}"

echo
echo "==> installing"
pip install -q -e ".[dev]"

# The entire point of running on Linux is that PyTorch's SDPA can dispatch to its
# FlashAttention backend. Windows wheels ship without it and fall back to the
# memory-efficient kernel, which makes any "vs. FlashAttention" claim false.
# Check before spending an hour of GPU time producing the wrong baseline again.
echo
echo "==> checking SDPA has a FlashAttention backend"
if ! python - <<'PY'
import sys, warnings, torch
from torch.nn.attention import SDPBackend, sdpa_kernel

q = torch.randn(1, 4, 256, 64, dtype=torch.float16, device="cuda")
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
except Exception as e:
    print(f"FAIL: no FlashAttention backend in this torch build ({e})")
    print("The 'sdpa' baseline would be the memory-efficient kernel, exactly the")
    print("problem this run exists to fix. Set ALLOW_NO_FLASH=1 to run anyway.")
    sys.exit(1)
print("OK: SDPA FlashAttention backend is available")
PY
then
    if [ "${ALLOW_NO_FLASH:-0}" = "1" ]; then
        echo "ALLOW_NO_FLASH=1 set -- continuing with a non-FlashAttention baseline."
    else
        exit 1
    fi
fi

echo
echo "==> correctness"
pytest -q

echo
echo "==> benchmarks"
# An 80GB A100 holds far more than the 12GB card these sweeps were first written
# for, so the sweeps run longer and let the naive baseline climb until it really
# does OOM. bench.py catches OutOfMemoryError and records nan, so overshooting
# costs a wasted trial, not a dead run.
python benchmarks/bench.py --config gpt2 --causal \
    --seqlens 512,1024,2048,4096,8192,16384,32768 \
    --naive-limit 8192 \
    --csv "results/gpt2_causal_${SLUG}.csv"

python benchmarks/bench.py --config llama7b --causal \
    --seqlens 512,1024,2048,4096,8192,16384 \
    --naive-limit 4096 \
    --csv "results/llama7b_causal_${SLUG}.csv"

echo
echo "==> plots"
python benchmarks/plot.py "results/gpt2_causal_${SLUG}.csv"    --out "results/gpt2_causal_${SLUG}.png"
python benchmarks/plot.py "results/llama7b_causal_${SLUG}.csv" --out "results/llama7b_causal_${SLUG}.png"

echo
echo "done. results/ now holds:"
ls -1 results/*"${SLUG}"*
