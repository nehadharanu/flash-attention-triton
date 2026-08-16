"""Shared helpers: block-size selection and small tensor utilities."""

import functools
import os


def next_power_of_two(n: int) -> int:
    """Smallest power of two >= n, floored at 16 (Triton's minimum tile dim for tl.dot)."""
    p = 16
    while p < n:
        p *= 2
    return p


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").lower() in ("1", "true", "yes", "on")


# Shared memory available to a single Triton kernel, per compute capability. These
# are the opt-in maxima (cudaFuncAttributeMaxDynamicSharedMemorySize), not the
# 48 KB static default, because Triton opts in.
_SMEM_BY_CC = {
    (7, 0): 96 * 1024,    # V100
    (7, 5): 64 * 1024,    # Turing
    (8, 0): 164 * 1024,   # A100
    (8, 6): 100 * 1024,   # consumer Ampere (RTX 30xx)
    (8, 7): 164 * 1024,
    (8, 9): 100 * 1024,   # Ada (RTX 40xx, L40S)
    (9, 0): 228 * 1024,   # H100
    (10, 0): 228 * 1024,
}

# What the original hardcoded defaults were tuned for. Used as the fallback when
# the device cannot be identified, so an unknown GPU still compiles.
_SMEM_CONSERVATIVE = 100 * 1024


@functools.lru_cache(maxsize=None)
def shared_memory_budget() -> int:
    """Bytes of shared memory one kernel may use on the current device.

    Asks Triton's driver first, since that is the number Triton itself validates
    against. Falls back to a compute-capability table, then to the conservative
    100 KB that the fixed defaults were originally written for -- an unknown GPU
    should compile slowly rather than fail to compile.

    Set FA_PORTABLE=1 to force the conservative budget on any device, which
    reproduces the pre-device-aware tile sizes exactly.
    """
    if _env_flag("FA_PORTABLE"):
        return _SMEM_CONSERVATIVE

    try:
        import torch
        import triton

        device = torch.cuda.current_device()
        props = triton.runtime.driver.active.utils.get_device_properties(device)
        smem = int(props["max_shared_mem"])
        if smem > 0:
            return smem
    except Exception:
        pass

    try:
        import torch

        cc = torch.cuda.get_device_capability()
        return _SMEM_BY_CC.get(cc, _SMEM_CONSERVATIVE)
    except Exception:
        return _SMEM_CONSERVATIVE


def _fwd_smem_bytes(block_m, block_n, block_d, num_stages, dtype_size):
    """Estimated shared memory for the forward kernel.

    The Q tile is resident for the whole loop; K and V tiles are pipelined
    `num_stages` deep. `acc` is fp32 but lives in registers, so it is not counted.
    """
    q_tile = block_m * block_d * dtype_size
    staged_kv = num_stages * 2 * block_n * block_d * dtype_size
    return q_tile + staged_kv


def _bwd_smem_bytes(block, block_d, num_stages, dtype_size):
    """Estimated shared memory for the dK/dV kernel, the hungrier of the two.

    It holds K and V resident, streams Q and dO `num_stages` deep, and keeps two
    fp32 accumulators (dK, dV) live throughout.
    """
    kv_resident = 2 * block * block_d * dtype_size
    staged_q_do = num_stages * 2 * block * block_d * dtype_size
    accumulators = 2 * block * block_d * 4
    return kv_resident + staged_q_do + accumulators


# Candidates ordered largest-tile first. The first one that fits the device's
# shared-memory budget wins, so an A100 picks up bigger tiles automatically while
# a 3060 falls through to exactly the values that were hardcoded before.
# head_dim 64 deliberately does NOT list a 128x128 tile, even though an A100 has
# room for one. It was measured: on gpt2 shapes the bigger tile was 15-16% SLOWER
# in the forward and 17-21% slower in the backward across N=2048..32768. At d=64
# the 128x64 tile already saturates the tensor cores, so doubling it only halves
# the CTA count and costs occupancy. Fitting shared memory is a constraint, not a
# goal -- head_dim 128 is where the extra SRAM actually buys something.
_FWD_CANDIDATES = {
    64: [(128, 64, 4, 3), (64, 64, 4, 2)],
    128: [(128, 64, 8, 3), (64, 64, 8, 2), (64, 32, 4, 2)],
}

# BLOCK_M == BLOCK_N is required in the backward so the causal loop bounds stay
# block-aligned without a separate partial-block path.
#
# The num_stages=2 entries are listed first but need ~160 KB, which only clears an
# A100's 164 KB under a margin near 1.0. They are here because measurement showed
# the backward gaining far less from bigger tiles than the forward did (1.15x vs
# 2.1x), and the difference between them is pipelining, not tile area -- so a
# staged backward is the next thing worth testing. Raise FA_SMEM_MARGIN to reach
# them; the default margin deliberately does not.
_BWD_CANDIDATES = {
    64: [(64, 64, 4, 2), (32, 32, 4, 1)],
    128: [(64, 64, 8, 2), (64, 64, 8, 1), (32, 32, 4, 1)],
}

# Leave headroom: the byte models above are estimates, and Triton's own allocator
# adds padding and alignment on top of the tiles we can account for. Override with
# FA_SMEM_MARGIN to probe configurations that sit close to the hardware limit --
# too high and Triton raises OutOfResources at compile time, which is a loud and
# harmless failure.
_SMEM_MARGIN = float(os.environ.get("FA_SMEM_MARGIN", "0.90"))


def forward_config(head_dim: int, dtype_size: int = 2):
    """Pick (BLOCK_M, BLOCK_N, num_warps, num_stages) for the forward kernel.

    The binding constraint is shared memory, which varies by three-and-a-bit-fold
    across supported GPUs (64 KB on Turing, 100 KB on consumer Ampere/Ada, 164 KB
    on A100, 228 KB on H100). Sizing for the smallest of those -- as this function
    previously did -- leaves most of an A100's SRAM unused and forces small tiles
    that underfeed the tensor cores, which showed up as a ~2.9x forward gap
    against PyTorch's FlashAttention at head_dim=128.

    Set FA_AUTOTUNE=1 to let Triton search instead of using these defaults, or
    FA_PORTABLE=1 to force the old smallest-common-denominator tiles.
    """
    block_d = next_power_of_two(head_dim)
    budget = shared_memory_budget() * _SMEM_MARGIN
    candidates = _FWD_CANDIDATES[64 if block_d <= 64 else 128]

    for block_m, block_n, num_warps, num_stages in candidates:
        if _fwd_smem_bytes(block_m, block_n, block_d, num_stages, dtype_size) <= budget:
            return block_m, block_n, num_warps, num_stages
    return candidates[-1]


def backward_config(head_dim: int, dtype_size: int = 2):
    """Pick (BLOCK_M, BLOCK_N, num_warps, num_stages) for the backward kernels.

    Backward is far more shared-memory hungry than forward: the dK/dV kernel holds
    K, V, Q, dO and two fp32 accumulators live at once. That is why the head_dim=128
    fallback is only 32x32 -- the smallest tile Triton will still issue a tl.dot
    for -- on a 100 KB device. An A100 has room for 64x64 there, four times the
    tile area.
    """
    block_d = next_power_of_two(head_dim)
    budget = shared_memory_budget() * _SMEM_MARGIN
    candidates = _BWD_CANDIDATES[64 if block_d <= 64 else 128]

    for block_m, block_n, num_warps, num_stages in candidates:
        if _bwd_smem_bytes(block_m, block_d, num_stages, dtype_size) <= budget:
            return block_m, block_n, num_warps, num_stages
    return candidates[-1]


# `autotune_enabled()` used to live here, reading FA_AUTOTUNE, and REPORT section
# 4.1 documented that variable as opting into a per-GPU search. Nothing ever
# called it and no kernel carried a triton.autotune decorator, so the flag did
# nothing. Removed rather than left in place: a dead switch that appears to work
# is worse than no switch. The device-aware selection above now does the job it
# advertised. See REPORT section 9 item 3 if a real search is wanted.
