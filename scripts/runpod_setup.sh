#!/usr/bin/env bash
# One-shot setup + validation on a fresh RunPod (or any Linux CUDA) pod.
#
#   bash scripts/runpod_setup.sh
#
# Assumes a PyTorch template (e.g. runpod/pytorch:2.7.x-cu126). Triton ships
# inside the PyTorch wheel on Linux, so there is no separate Triton install.

set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> environment"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
python -c "import torch, triton; print(f'torch {torch.__version__}  triton {triton.__version__}  cuda {torch.version.cuda}  device {torch.cuda.get_device_name(0)}')"

echo
echo "==> installing"
pip install -q -e ".[dev]"

echo
echo "==> correctness"
pytest -q

echo
echo "==> benchmarks"
mkdir -p results
python benchmarks/bench.py --config gpt2    --causal --seqlens 512,1024,2048,4096,8192,16384 --csv results/gpt2_causal.csv
python benchmarks/bench.py --config llama7b --causal --seqlens 512,1024,2048,4096,8192       --csv results/llama7b_causal.csv

echo
echo "==> plots"
python benchmarks/plot.py results/gpt2_causal.csv    --out results/gpt2_causal.png
python benchmarks/plot.py results/llama7b_causal.csv --out results/llama7b_causal.png

echo
echo "done. results/ now holds the CSVs and PNGs for the report."
