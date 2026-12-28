"""Multi-strength preview images for an exported slider LoRA.

A preview group fixes one prompt + one seed and samples the base model with the
exported LoRA applied through the panel's hook path at several model strengths
(e.g. -4, -2, 0, +2, +4). Strength 0 is the untouched base model. Singly named
PNGs and one labelled group strip are written under the run's `samples/` folder
(the monitor page reads `samples/step_*`) and the group strips are copied next
to the exported LoRA under `preview/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file

from kohakumoss.inference import MossPipeline
from kohakumoss.model.runner import PlainRunner

from . import loader
from .config import SliderConfig

__all__ = [
    "generate_preview",
    "lora_module_for_key",
]

_TEXT_KEY = "diffusion_model.text_embedder.proj"
_HEAD_KEY = "diffusion_model.video_head_modulation"
_LAST_KEY = "diffusion_model.final_linear_video"


def lora_module_for_key(model: torch.nn.Module, base: str):
    """Map an exported ComfyUI LoRA key stem to its MossBackbone module."""
    if base == _TEXT_KEY:
        return model.text_embedder.proj
    if base == _HEAD_KEY:
        return model.video_head_modulation
    if base == _LAST_KEY:
        return model.final_linear_video
    parts = base.split(".")
    if len(parts) == 5 and parts[0] == "diffusion_model" and parts[1] == "layers" and parts[3] == "proj":
        try:
            idx = int(parts[2])
        except ValueError:
            return None
        proj = parts[4]
        if 0 <= idx < len(model.layers) and proj in model.layers[idx].proj:
            return model.layers[idx].proj[proj]
    return None


def _register_lora_hooks(model: torch.nn.Module, state_path: Path, device: torch.device):
    """Attach forward hooks for one exported ComfyUI LoRA.

    Returns (handles, scale box, matched base keys, unmatched base keys).
    """
    tensors = load_file(str(state_path))
    handles = []
    scale = [0.0]
    matched: list[str] = []
    unmatched: list[str] = []
    for key in sorted(tensors):
        if not key.endswith(".lora_down.weight"):
            continue
        base = key[: -len(".lora_down.weight")]
        up_key = base + ".lora_up.weight"
        if up_key not in tensors:
            unmatched.append(base)
            continue
        module = lora_module_for_key(model, base)
        if module is None:
            unmatched.append(base)
            continue
        down = tensors[key].detach().to(device=device, dtype=torch.bfloat16)
        up = tensors[up_key].detach().to(device=device, dtype=torch.bfloat16)
        alpha_key = base + ".alpha"
        alpha = (
            float(tensors[alpha_key].float().item())
            if alpha_key in tensors
            else float(down.shape[0])
        )
        factor = alpha / max(1, int(down.shape[0]))

        def fn(mod, inputs, out, down=down, up=up, factor=factor):
            value = scale[0]
            if value == 0.0 or not inputs or not torch.is_tensor(inputs[0]):
                return out
            x = inputs[0]
            dt = down.dtype
            h = F.linear(x.to(dt), down)
            delta = F.linear(h, up)
            return (out.float() + (value * factor) * delta.float()).to(out.dtype)

        handles.append(module.register_forward_hook(fn))
        matched.append(base)
    return handles, scale, matched, unmatched


def _no_match_message(unmatched: list[str]) -> str:
    """Readable error text listing exported LoRA keys that matched no module."""
    shown = ", ".join(str(k) for k in unmatched[:8])
    more = f" (+{len(unmatched) - 8} more)" if len(unmatched) > 8 else ""
    if shown:
        return (
            "preview skipped: no exported LoRA key matched the model modules; "
            f"unmatched: {shown}{more}"
        )
    return (
        "preview skipped: no exported LoRA key matched the model modules "
        "(no lora_down.weight keys found)"
    )


def _fmt_strength(value: float) -> str:
    if value == 0:
        return "0"
    return f"{value:+g}"


def _file_strength(value: float) -> str:
    return _fmt_strength(value).replace("+", "p").replace("-", "m").replace(".", "_")


def _group_strip(images: list[Image.Image], labels: list[str]) -> Image.Image:
    """One labelled row: each strength is one tile under a small caption bar."""
    tile_h = 448
    tiles = []
    for image, label in zip(images, labels):
        ratio = tile_h / max(1, image.height)
        tile_w = max(32, int(round(image.width * ratio)))
        tile = image.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        tiles.append((tile, label))
    gap = 8
    label_h = 26
    width = sum(t.width for t, _ in tiles) + gap * max(0, len(tiles) - 1)
    canvas = Image.new("RGB", (width, tile_h + label_h), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for tile, label in tiles:
        canvas.paste(tile, (x, label_h))
        draw.text((x + 6, 6), label, fill=(235, 235, 235))
        x += tile.width + gap
    return canvas


def _stack_groups(groups: list[Image.Image]) -> Image.Image:
    if not groups:
        raise ValueError("no preview groups")
    width = max(g.width for g in groups)
    gap = 10
    height = sum(g.height for g in groups) + gap * (len(groups) - 1)
    canvas = Image.new("RGB", (width, height), (18, 18, 20))
    y = 0
    for group in groups:
        canvas.paste(group, (0, y))
        y += group.height + gap
    return canvas


def generate_preview(
    cfg: SliderConfig,
    model: torch.nn.Module,
    weights: str | Path,
    device: torch.device | str,
    lora_path: str | Path,
    run_dir: str | Path,
    step: int = 0,
    log=print,
) -> dict:
    """Render prompt x seed x strength preview groups for the exported LoRA."""
    if not cfg.preview:
        return {}
    device = torch.device(device)
    lora_path = Path(lora_path)
    if not lora_path.is_file():
        log(f"[slider] preview skipped: missing LoRA {lora_path}")
        return {}
    if model is None:
        raise ValueError("preview needs the loaded DiT")
    model.eval()
    model.set_runner(PlainRunner())
    handles, scale, matched, unmatched = _register_lora_hooks(model, lora_path, device)
    if not matched:
        for handle in handles:
            handle.remove()
        message = _no_match_message(unmatched)
        log(f"[slider] {message}")
        return {
            "ok": False,
            "skipped": True,
            "error": message,
            "matched": 0,
            "unmatched": unmatched,
        }
    if unmatched:
        log(
            f"[slider] preview warning: {len(unmatched)} LoRA key(s) matched no module: "
            + ", ".join(unmatched[:4])
            + (" ..." if len(unmatched) > 4 else "")
        )
    log(f"[slider] preview: {len(matched)} LoRA modules, {len(cfg.preview_prompts)} prompt(s) x "
        f"{len(cfg.preview_seeds)} seed(s) x {len(cfg.preview_strengths)} strength(s)")
    vae = None
    enc = None
    try:
        enc = loader.load_text_encoder(weights, device)
        prompt_embeds = []
        for prompt in cfg.preview_prompts:
            pos = enc([prompt])
            prompt_embeds.append((pos[0].detach().cpu(), enc.empty().detach().cpu()))
        del enc
        enc = None
        loader.free_cuda(device)

        vae = loader.load_vae(weights, device)
        pipeline = MossPipeline.from_components(model, text_encoder=None, vae=vae, device=device)
        run_samples = Path(run_dir) / "samples" / f"step_{int(step):08d}"
        run_samples.mkdir(parents=True, exist_ok=True)
        export_preview = lora_path.parent / "preview"
        export_preview.mkdir(parents=True, exist_ok=True)
        w, h = int(cfg.preview_size[0]), int(cfg.preview_size[1])
        labels = [f"w={_fmt_strength(s)}" for s in cfg.preview_strengths]
        groups = []
        files = []
        made = 0
        for pi, (prompt, (pos, neg)) in enumerate(zip(cfg.preview_prompts, prompt_embeds)):
            for seed in cfg.preview_seeds:
                tiles = []
                for si, strength in enumerate(cfg.preview_strengths):
                    scale[0] = float(strength)
                    result = pipeline.generate(
                        prompt_embeds=[pos],
                        negative_embeds=[neg],
                        sizes=(h, w),
                        steps=int(cfg.preview_steps),
                        cfg=float(cfg.preview_cfg),
                        seeds=[int(seed)],
                        batch=1,
                        output="pil",
                        progress=False,
                    )
                    image = result.images[0].convert("RGB")
                    name = (
                        f"p{pi:02d}_seed{int(seed)}_w{_file_strength(float(strength))}.png"
                    )
                    image.save(run_samples / name)
                    files.append(name)
                    tiles.append(image)
                    made += 1
                    log(f"[slider] preview p{pi + 1}/{len(cfg.preview_prompts)} seed={seed} "
                        f"{labels[si]} -> {name}")
                strip = _group_strip(tiles, labels)
                group_name = f"group_p{pi:02d}_seed{int(seed)}.png"
                strip.save(run_samples / group_name)
                strip.save(export_preview / group_name)
                groups.append(strip)
                files.append(group_name)
        if groups:
            overview = _stack_groups(groups)
            overview.save(Path(run_dir) / "samples" / "grid.png")
        (run_samples / "preview.json").write_text(
            json.dumps(
                {
                    "lora": lora_path.as_posix(),
                    "step": int(step),
                    "prompts": list(cfg.preview_prompts),
                    "seeds": list(cfg.preview_seeds),
                    "strengths": list(cfg.preview_strengths),
                    "size": [w, h],
                    "sample_steps": int(cfg.preview_steps),
                    "cfg": float(cfg.preview_cfg),
                    "files": files,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        log(f"[slider] preview done: {made} image(s) -> {run_samples}")
        return {
            "ok": True,
            "matched": len(matched),
            "dir": run_samples.as_posix(),
            "preview_dir": export_preview.as_posix(),
            "images": made,
            "groups": len(groups),
        }
    finally:
        for handle in handles:
            handle.remove()
        if enc is not None:
            del enc
        if vae is not None:
            del vae
        loader.free_cuda(device)
