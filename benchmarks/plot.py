"""Turn a bench.py CSV into runtime and memory plots for the report.

    python benchmarks/bench.py --csv results/gpt2.csv --config gpt2 --causal
    python benchmarks/plot.py results/gpt2.csv --out results/gpt2.png
"""

import argparse
import csv
import math
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colour-blind-safe, and distinguishable in greyscale print.
COLORS = {"triton": "#0072B2", "sdpa": "#009E73", "naive": "#D55E00"}
LABELS = {
    "triton": "FlashAttention (Triton, ours)",
    # Deliberately not labelled "fused" or "FlashAttention": which backend SDPA
    # picks depends on the build (Windows wheels have no FlashAttention at all),
    # so naming a specific algorithm here would be a claim the data cannot support.
    "sdpa": "PyTorch SDPA",
    "naive": "PyTorch naive (N x N)",
}


def load(path):
    rows = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[r["mode"]][r["impl"]].append(
                (int(r["seqlen"]), float(r["ms"]), float(r["mem_mib"]))
            )
    return rows


def _plot(ax, series, idx, ylabel, title):
    for impl, points in series.items():
        pts = sorted(p for p in points if not math.isnan(p[idx]))
        if not pts:
            continue
        ax.plot(
            [p[0] for p in pts], [p[idx] for p in pts],
            marker="o", markersize=4, linewidth=1.8,
            color=COLORS.get(impl), label=LABELS.get(impl, impl),
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlabel("sequence length")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default="results/bench.png")
    args = p.parse_args()

    data = load(args.csv)
    modes = [m for m in ("fwd", "bwd") if m in data]

    fig, axes = plt.subplots(len(modes), 2, figsize=(11, 4.2 * len(modes)), squeeze=False)
    for row, mode in enumerate(modes):
        name = "forward" if mode == "fwd" else "forward + backward"
        _plot(axes[row][0], data[mode], 1, "time (ms)", f"Runtime — {name}")
        _plot(axes[row][1], data[mode], 2, "peak memory (MiB)", f"Memory — {name}")

    axes[0][0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
