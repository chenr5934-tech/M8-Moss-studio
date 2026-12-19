"""Pinned-host allocation with graceful degradation (torch-dependent leaf module).

cuMemHostAlloc returning 2 (CUDA_ERROR_OUT_OF_MEMORY) does not mean the device is full:
Windows WDDM charges pinned memory to "shared GPU memory" (the mappable part of system
RAM), so when another process fills that segment the pinned allocation fails before
video memory does. Pageable memory makes H2D/D2H slower, but training no longer dies in
the placement or streaming-copy phase.
"""

from __future__ import annotations

from torch import Tensor

__all__ = ["pin_safe"]


def pin_safe(h: Tensor) -> Tensor:
    """`h.pin_memory()`, degrading to pageable memory when the pinned budget is gone
    (OOM); every other error propagates."""
    try:
        return h.pin_memory()
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
    return h
