"""Pinned-host allocation with graceful degradation (torch-dependent leaf module).

cuMemHostAlloc returning 2 (CUDA_ERROR_OUT_OF_MEMORY) does not mean the device is full:
Windows WDDM charges pinned memory to "shared GPU memory" (the mappable part of system
RAM), so when another process fills that segment the pinned allocation fails before
video memory does. Pageable memory makes H2D/D2H slower, but training no longer dies in
the placement or streaming-copy phase.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["empty_safe", "pin_safe", "zeros_safe"]


def _is_oom(exc: RuntimeError) -> bool:
    return "out of memory" in str(exc).lower()


def pin_safe(h: Tensor) -> Tensor:
    """`h.pin_memory()`, degrading to pageable memory when the pinned budget is gone
    (OOM); every other error propagates."""
    try:
        return h.pin_memory()
    except RuntimeError as exc:
        if not _is_oom(exc):
            raise
    return h


def empty_safe(shape, dtype: torch.dtype, pin: bool = False) -> Tensor:
    """A host tensor like `torch.empty`; pinned when asked, pageable if pinning OOMs."""
    if pin:
        try:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
    return torch.empty(shape, dtype=dtype)


def zeros_safe(shape, dtype: torch.dtype, pin: bool = False) -> Tensor:
    """A host tensor like `torch.zeros`; pinned when asked, pageable if pinning OOMs."""
    if pin:
        try:
            return torch.zeros(shape, dtype=dtype, pin_memory=True)
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
    return torch.zeros(shape, dtype=dtype)
