#!/usr/bin/env bash
# Model-shape sweep + head-count ablation, for the A100 section of the report.
#
#   bash scripts/sweep_models.sh
#
# Runs after runpod_setup.sh has already established correctness. Everything is
# tagged with the GPU slug and the shared-memory margin in use, because both
# change the tile sizes and therefore the numbers.

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
SLUG="$(echo "$GPU_NAME" | grep -oiE 'A100|H200|H100|A6000|A40|L40S|L4|V100|[0-9]{4}' \
  | head -1 | tr 'A-Z' 'a-z')"
SLUG="${SLUG:-gpu}"

# Margin is exported so every run below uses the same tile configuration. 0.99
# reaches the pipelined (num_stages=2) backward, which measured ~7% faster than
# the unpipelined one on an A100 and is the configuration the report quotes.
export FA_SMEM_MARGIN="${FA_SMEM_MARGIN:-0.99}"
TAG="${SLUG}_m${FA_SMEM_MARGIN}"

exec > >(tee "results/sweep_${TAG}.log") 2>&1

echo "==> $GPU_NAME   FA_SMEM_MARGIN=$FA_SMEM_MARGIN   tag=$TAG"

# Sequence lengths shrink as head count grows, to keep each run's total work and
# wall time in the same ballpark rather than letting gpt3 dominate the sweep.
run_cfg () {
    local cfg="$1" seqlens="$2" naive_limit="$3"
    echo
    echo "======================= $cfg ======================="
    python benchmarks/bench.py --config "$cfg" --causal \
        --seqlens "$seqlens" \
        --impls triton,sdpa,naive \
        --naive-limit "$naive_limit" \
        --csv "results/${cfg}_causal_${TAG}.csv"
}

run_cfg gpt2     512,1024,2048,4096,8192,16384,32768 8192
run_cfg gpt2xl   512,1024,2048,4096,8192,16384       8192
run_cfg llama7b  512,1024,2048,4096,8192,16384       4096
run_cfg llama13b 512,1024,2048,4096,8192,16384       4096
run_cfg llama70b 512,1024,2048,4096,8192             2048
run_cfg gpt3     512,1024,2048,4096,8192             2048

# Head-count ablation: batch and head_dim held fixed, only `heads` varies, so the
# effect is attributable. Compare the tflops column, not ms -- halving the heads
# halves the work, and the question is efficiency, not elapsed time.
echo
echo "======================= heads ablation (d=128, batch=1, N=4096) ======================="
for H in 4 8 16 32 64 96; do
    python benchmarks/bench.py --config llama70b --causal \
        --batch 1 --heads "$H" --head-dim 128 \
        --seqlens 4096 --impls triton,sdpa \
        --csv "results/heads${H}_${TAG}.csv"
done

echo
echo "==> plots"
for cfg in gpt2 gpt2xl llama7b llama13b llama70b gpt3; do
    python benchmarks/plot.py "results/${cfg}_causal_${TAG}.csv" \
        --out "results/${cfg}_causal_${TAG}.png"
done

echo
echo "==> heads ablation summary"
# Formatted with awk rather than `column`, which is not present in the RunPod
# PyTorch image. Compare the TFLOP/s column, not ms: fewer heads is proportionally
# less work, so the question this ablation asks is efficiency, not elapsed time.
printf "%-5s %-6s %-8s %12s %14s\n" mode heads impl "ms" "TFLOP/s"
for H in 4 8 16 32 64 96; do
    tail -n +2 "results/heads${H}_${TAG}.csv" \
        | awk -F, -v h="$H" '{printf "%-5s %-6s %-8s %12.2f %14.1f\n", $1, h, $3, $4, $5}'
done

echo
echo "done. results/ now holds:"
ls -1 results/*"${TAG}"*
