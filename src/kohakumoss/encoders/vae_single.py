"""Turn a Comfy-style single-file VAE into a diffusers AutoencoderKLFlux2.

Why: the trainer reads a VAE through `AutoencoderKLFlux2.from_pretrained(dir)`, which
wants a diffusers directory (config.json + weights). ComfyUI ships a single file with
LDM key names (`encoder.down.0.block.0.conv1`, `mid.attn_1.q`, `encoder.quant_conv`),
so a direct load mismatches every key.

Three steps, each checked (one missing key raises instead of loading silently):
  1. `convert_ldm_vae_checkpoint` rewrites the LDM names into diffusers names;
  2. restore the three sets it does not handle: the VAE's own `bn.*` statistics
     (MOSS's latent normalization depends on them);
  3. rename `encoder.quant_conv.*` / `decoder.post_quant_conv.*` to the top-level
     `quant_conv.*` / `post_quant_conv.*` (Flux2 keeps them on the outer class).

Verified on `models/moss-heal/vae/flux2-vae.safetensors`: 251 tensors, all 251 load
strictly, encode gives (1,32,H/8,W/8) and decode returns finite values at full size.
"""

from __future__ import annotations

from pathlib import Path

from diffusers import AutoencoderKLFlux2
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from safetensors.torch import load_file

QUANT_PAIRS = {
    "encoder.quant_conv.weight": "quant_conv.weight",
    "encoder.quant_conv.bias": "quant_conv.bias",
    "decoder.post_quant_conv.weight": "post_quant_conv.weight",
    "decoder.post_quant_conv.bias": "post_quant_conv.bias",
}
BN_KEYS = ("bn.running_mean", "bn.running_var", "bn.num_batches_tracked")


def _looks_ldm(raw: dict) -> bool:
    return any(k.startswith("encoder.down.0.block.") for k in raw) or "mid.attn_1.q.weight" in raw


def load_vae_checkpoint(path: str | Path) -> AutoencoderKLFlux2:
    """A single-file VAE (Comfy / LDM key names, or diffusers names already) ->
    AutoencoderKLFlux2."""
    path = Path(path)
    raw = load_file(str(path), device="cpu")
    vae = AutoencoderKLFlux2()
    want = set(vae.state_dict())

    if _looks_ldm(raw):
        state = dict(convert_ldm_vae_checkpoint(raw, dict(vae.config)))
        for key in BN_KEYS:
            if key in raw:
                state[key] = raw[key]
        for src, dst in QUANT_PAIRS.items():
            if src in raw:
                state[dst] = raw[src]
    else:
        state = dict(raw)

    missing = sorted(want - set(state))
    if missing:
        raise RuntimeError(
            f"the single-file VAE {path.name} is missing {len(missing)} tensors and "
            f"cannot convert into a FLUX.2 VAE: {missing[:6]}. Use the official "
            f"directory (vae/config.json + diffusion_pytorch_model.safetensors) or a "
            f"Comfy-exported flux2 VAE single file."
        )
    extra = sorted(set(state) - want)
    if extra:
        state = {k: v for k, v in state.items() if k in want}
    vae.load_state_dict(state, strict=True)
    return vae
