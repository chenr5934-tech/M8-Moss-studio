"""Load the frozen MOSS-Image backbone / VAE / text encoder for slider training.

A quantized INT8 DiT fits in a smaller GPU. A local pipeline directory is BF16
(about 10 GiB), so `auto` quantizes the frozen MossLinear bases to int8 on the
host and moves the compact model to the GPU; a card with enough VRAM can ask for
plain bf16 instead.
"""

from __future__ import annotations

import gc
from pathlib import Path

import torch

from kohakumoss.encoders.text.factory import text_encoder
from kohakumoss.encoders.vae import FluxVae
from kohakumoss.model.build import DEFAULT_KEEP_FP32
from kohakumoss.model.io.load import load_backbone
from kohakumoss.model.linear import MossLinear
from kohakumoss.model.opset import OpSet
from kohakumoss.quant.convert import default_filter, quantize_model

__all__ = [
    "free_cuda",
    "load_dit",
    "load_text_encoder",
    "load_vae",
    "vram_info",
]

_UNQUANTIZED = ("text_embedder.proj", "final_linear_video")
_BF16_MIN_VRAM_GB = 14.0


def free_cuda(device: torch.device | str | None = None) -> None:
    """Drop cached device memory and collect host garbage."""
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - best-effort release
            pass
    gc.collect()


def vram_info(device: torch.device | str | None = None) -> dict:
    """Total / free GPU memory in GiB; zeros when CUDA is unavailable."""
    if not torch.cuda.is_available():
        return {"total_gb": 0.0, "free_gb": 0.0}
    dev = torch.device(device or "cuda")
    try:
        free, total = torch.cuda.mem_get_info(dev)
    except Exception:  # noqa: BLE001
        total = torch.cuda.get_device_properties(dev).total_memory
        free = total
    return {"total_gb": total / 1024**3, "free_gb": free / 1024**3}


def _slider_filter(keep_fp32: tuple[str, ...]):
    base = default_filter(keep_fp32, min_features=256)

    def accept(name: str, lin: MossLinear) -> bool:
        if name in _UNQUANTIZED or name.startswith("text_embedder.proj."):
            return False
        return base(name, lin)

    return accept


def _bind_quantized(model: torch.nn.Module, device: torch.device) -> None:
    for module in model.modules():
        if isinstance(module, MossLinear) and module.base is not None:
            bind = getattr(module.base, "bind", None)
            if callable(bind):
                try:
                    bind(torch.bfloat16, device)
                except Exception:  # noqa: BLE001 - eager dequant fallback is valid
                    pass


def load_dit(
    weights: str | Path,
    device: torch.device | str = "cuda",
    precision: str = "auto",
    log=print,
) -> torch.nn.Module:
    """Frozen DiT (eval, no grads): bf16 on GPU or int8-quantized on the host first."""
    device = torch.device(device)
    weights = Path(weights)
    keep_fp32 = tuple(DEFAULT_KEEP_FP32)
    mode = str(precision or "auto").lower()
    if mode == "auto":
        total = vram_info(device)["total_gb"]
        mode = "bf16" if total >= _BF16_MIN_VRAM_GB else "int8"
    if mode == "bf16":
        log(f"[slider] loading DiT bf16 on {device}: {weights}")
        model, report = load_backbone(
            weights, device=device, dtype=torch.bfloat16, keep_fp32=keep_fp32
        )
        if not report.ok:
            raise RuntimeError(f"DiT load mismatch: missing={report.missing[:4]} unexpected={report.unexpected[:4]}")
    else:
        log(f"[slider] loading DiT bf16 on cpu then int8-quantizing: {weights}")
        model, report = load_backbone(
            weights, device="cpu", dtype=torch.bfloat16, keep_fp32=keep_fp32
        )
        if not report.ok:
            raise RuntimeError(f"DiT load mismatch: missing={report.missing[:4]} unexpected={report.unexpected[:4]}")
        stats = quantize_model(
            model,
            "int8",
            _slider_filter(keep_fp32),
            compute_dtype=torch.bfloat16,
            work_device="cpu",
        )
        log(
            f"[slider] quantized {stats['layers']} linears: "
            f"{stats['dense_bytes'] / 1024**3:.2f} -> {stats['quant_bytes'] / 1024**3:.2f} GiB"
        )
        model.to(device)
        model.rope.to(device)
        _bind_quantized(model, device)
        model.bind_ops(OpSet.resolve(device, torch.bfloat16, None))
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.empty_cache()
    model.eval()
    model.requires_grad_(False)
    log(f"[slider] DiT ready ({mode})")
    return model


def load_vae(weights: str | Path, device: torch.device | str = "cuda") -> FluxVae:
    """Flux.2 VAE in bf16 over the pipeline root's vae/ directory."""
    return FluxVae.from_pretrained(Path(weights), device, torch.bfloat16)


def load_text_encoder(weights: str | Path, device: torch.device | str = "cuda"):
    """Qwen3.5 text encoder; outputs stay on the host."""
    plan = {"batch": 8, "max_tokens": 2048, "memory": "auto"}
    return text_encoder(Path(weights), device=device, dtype="bf16", plan=plan)
