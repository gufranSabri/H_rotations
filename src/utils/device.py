# Device and dtype selection, so the same code runs on a CUDA cluster and an
# Apple Silicon Mac without config edits.
#
# Order is cuda > mps > cpu. MPS has no float64 and no guaranteed bfloat16,
# so the dtype a config asks for is resolved against the device it lands on:
# fitting code (eigenproblems, LDA, sklearn) stays on CPU in float64, and
# only LLM forward passes and detector training go to the accelerator.

from __future__ import annotations

import os

# Must be set before torch initialises MPS: an op MPS lacks falls back to the
# CPU instead of raising. Harmless on CUDA/CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from src.utils.logger import get_logger

logger = get_logger(__name__)

DTYPES = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}


def pick_device(cuda_idx: int = 0) -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{cuda_idx}")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mps_supports_bf16() -> bool:
    # bf16 on MPS needs macOS 14+ and a recent torch; probe rather than
    # parse versions, since either side can be the one missing it.
    try:
        x = torch.ones(2, dtype=torch.bfloat16, device="mps")
        return bool((x + x).sum().item() == 4)
    except (RuntimeError, TypeError):
        return False


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    # The config's dtype if the device runs it, else the closest one that does.
    if name not in DTYPES:
        raise ValueError(f"unknown dtype {name!r}; valid are {sorted(DTYPES)}")
    want = DTYPES[name]

    if device.type == "mps" and want == torch.bfloat16 and not _mps_supports_bf16():
        logger.warning("bfloat16 unsupported on this MPS build; using float16")
        return torch.float16
    if device.type == "cpu" and want != torch.float32:
        # Half-precision matmuls on CPU are slow or unimplemented for some ops.
        logger.warning("%s on CPU is slow or unsupported; using float32", name)
        return torch.float32
    return want


def loader_workers(requested: int, device: torch.device) -> int:
    # macOS DataLoader workers spawn fresh interpreters (re-importing torch
    # per worker) for tiny per-example .npy reads: slower than none at all.
    return 0 if device.type == "mps" else requested
