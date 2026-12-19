"""A single-file (Comfy-style) text encoder: one `.safetensors` holding only weights.

Comfy's qwen3.5 text-encoder export keeps every weight in one file under a `model.`
prefix (`model.language_model.layers.0...`) plus two heads training never uses
(`mtp.*`, `lm_head.*`). Loading through diffusers / transformers needs three things:
weights, `config.json` and a tokenizer vocabulary. The other two are small and can be
copied next to the single file from the same official release, so this module finds
them beside it and assembles a loadable model.

Key alignment (measured on the MOSS-Image qwen3.5 encoder: 759 tensors, none extra,
none missing):

    model.language_model.x  ->  language_model.x
    model.mtp.*             ->  dropped (multi-token-prediction head)
    model.lm_head.*         ->  dropped (tied to embed_tokens)
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open

PREFIX = "model."
DROPPED = ("mtp.", "lm_head.")


def _hint(path: Path) -> str:
    return (
        f"the text-encoder single file {path} has no config or tokenizer beside it. Put "
        f"these next to it (copy them from text_encoder/ of the official "
        f"MOSS-Image-Base release, about 20 MB in total):\n"
        f"  config.json           model shape (hidden 4096 / 32 layers / vocab 248320)\n"
        f"  tokenizer.json        vocabulary and merge rules\n"
        f"  tokenizer_config.json tokenizer settings\n"
        f"  chat_template.jinja   training chat template (without it the first encode "
        f"fails with chat_template not set)\n"
        f"A tokenizer/ subdirectory holding the last three works too."
    )


def find_config(path: Path) -> Path:
    """The config.json beside the single file, or in text_encoder/ of its pipeline root."""
    for cand in (path.parent / "config.json", path.parent / "text_encoder" / "config.json"):
        if cand.is_file():
            return cand
    raise RuntimeError(_hint(path))


def find_tokenizer(path: Path):
    """The tokenizer beside the single file: same dir, a `tokenizer/` below it, or the
    parent's `tokenizer/`."""
    from kohakumoss.encoders.text.tokens import TOKENIZER_FILES, tokenizer_dir

    cand = tokenizer_dir(path.parent)
    if any((cand / name).is_file() for name in TOKENIZER_FILES):
        return cand
    raise RuntimeError(_hint(path))


def load_text_checkpoint(path: Path, cfg_path: Path, dtype: torch.dtype):
    """Build an empty model from `cfg_path` and pour the single-file weights in
    (strict: one missing tensor raises)."""
    from transformers import AutoConfig, AutoModel

    cfg = AutoConfig.from_pretrained(str(cfg_path))
    model = AutoModel.from_config(cfg)
    model = model.to(dtype)

    want = dict(model.state_dict())
    got: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    bad: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    with safe_open(str(path), framework="pt") as f:
        for name in f.keys():
            key = name[len(PREFIX):] if name.startswith(PREFIX) else name
            if key.startswith(DROPPED):
                continue
            if key not in want:
                unexpected.append(name)
                continue
            tensor = f.get_tensor(name)
            shape = tuple(tensor.shape)
            if shape != tuple(want[key].shape):
                bad.append((key, shape, tuple(want[key].shape)))
                continue
            got[key] = tensor.to(dtype)

    missing = [k for k in want if k not in got]
    if bad:
        detail = "; ".join(f"{k} file {a} vs model {b}" for k, a, b in bad[:4])
        raise RuntimeError(
            f"the text-encoder single file does not match the config: {detail}"
        )
    if missing:
        raise RuntimeError(
            f"the text-encoder single file is missing {len(missing)} tensors "
            f"(first 6: {missing[:6]}) - not the same build as {cfg_path}."
        )

    model.load_state_dict(got, strict=False)
    return model, len(got), len(unexpected)

def load_stored_single(path: Path, cfg_path: Path, dtype: torch.dtype):
    """A pre-quantized single file: the config is read as usual, the weights are hung
    straight off the file's q/scale storage, no dense weight is read.

    Files written by `scripts/export/text_quant.py` carry `kohakumoss_text_quant`
    metadata (precision / recipe / layer list); loading builds QuantLinear from it, so
    host memory holds only the int8 copy instead of first staging 15.6 GiB of bf16.
    """
    from kohakumoss.quant.stored_text import load_stored_text

    return load_stored_text(str(cfg_path.parent), str(path), dtype)
