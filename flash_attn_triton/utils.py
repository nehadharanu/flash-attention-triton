"""Shared helpers: block-size selection and small tensor utilities."""

import os


def next_power_of_two(n: int) -> int:
    """Smallest power of two >= n, floored at 16 (Triton's minimum tile dim for tl.dot)."""
    p = 16
    while p < n:
        p *= 2
    return p


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").lower() in ("1", "true", "yes", "on")


def forward_config(head_dim: int, dtype_size: int = 2):
    """Pick (BLOCK_M, BLOCK_N, num_warps, num_stages) for the forward kernel.

    The constraint that matters is shared memory: the kernel keeps a Q tile resident
    and pipelines `num_stages` K and V tiles. Bytes staged per iteration are roughly

        num_stages * 2 * BLOCK_N * BLOCK_D * dtype_size

    which must fit the SM's shared-memory budget (100 KB on consumer Ampere such as
    the RTX 3060, 164 KB on A100, 228 KB on H100). The defaults below are chosen to
    fit the *smallest* of those so the kernel compiles everywhere; set FA_AUTOTUNE=1
    to let Triton search for something faster on a specific GPU.
    """
    block_d = next_power_of_two(head_dim)
    if block_d <= 64:
        return 128, 64, 4, 3
    # head_dim 128: halve the Q tile and shorten the pipeline to stay under 100 KB.
    return 64, 64, 8, 2


def backward_config(head_dim: int, dtype_size: int = 2):
    """Pick (BLOCK_M, BLOCK_N, num_warps, num_stages) for the backward kernels.

    Backward is far more shared-memory hungry than forward: the dK/dV kernel holds
    K, V, Q, dO and two fp32 accumulators live at once. BLOCK_M == BLOCK_N is
    required here so that the causal loop bounds stay block-aligned without an
    extra partial-block path.
    """
    block_d = next_power_of_two(head_dim)
    if block_d <= 64:
        return 64, 64, 4, 2
    return 32, 32, 4, 1


def autotune_enabled() -> bool:
    """Whether to wrap kernels in triton.autotune. Off by default: it makes the
    first call to every new shape very slow, which is painful in the test suite."""
    return _env_flag("FA_AUTOTUNE")
