"""FlashAttention forward and backward, implemented from scratch in Triton."""

from .interface import flash_attention
from .reference import (
    naive_attention,
    reference_attention_with_grads,
    torch_sdpa_attention,
)

__version__ = "0.1.0"

__all__ = [
    "flash_attention",
    "naive_attention",
    "torch_sdpa_attention",
    "reference_attention_with_grads",
]
