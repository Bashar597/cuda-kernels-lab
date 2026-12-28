"""The lab's CUDA kernels as PyTorch functions.

Inputs must be float32 tensors on a CUDA device. These are forward-only: they
have no gradient formulas, so use them for inference, not training.
"""
from pathlib import Path

import torch

_libraries = list(Path(__file__).parent.glob("_C*.so"))
if not _libraries:
    raise ImportError("labops is not built. Run: pip install --no-build-isolation .")
torch.ops.load_library(str(_libraries[0]))

MATMUL_VERSIONS = (
    "v1_naive",
    "v2_coalesced",
    "v3_smem",
    "v4a_reg1d",
    "v4b_b64x64x16_t8x8",
    "v4b_b128x128x16_t8x8",
    "v4b_b64x64x16_t4x4",
)
SOFTMAX_VERSIONS = ("v1_three_pass", "v2_online")


def matmul(a, b, version="auto"):
    """Matrix product of two 2D tensors, like torch.matmul.

    "auto" picks the faster v4b setting for the size of the result. Pass one of
    MATMUL_VERSIONS to choose a kernel yourself.
    """
    return torch.ops.labops.matmul(a, b, version)


def softmax(x, version="v2_online"):
    """Softmax over the last dimension, like torch.softmax(x, dim=-1)."""
    return torch.ops.labops.softmax(x, version)


def layernorm(x, weight=None, bias=None, eps=1e-5):
    """LayerNorm over the last dimension, like torch.nn.functional.layer_norm."""
    return torch.ops.labops.layernorm(x, weight, bias, eps)
