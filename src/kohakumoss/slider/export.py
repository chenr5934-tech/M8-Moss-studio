"""Export a signed slider checkpoint as a standard ComfyUI MOSS LoRA.

The export folds the training factors into ComfyUI keys
(`diffusion_model.*.lora_down/up.weight` + fp32 alpha), adds the calibrated empty
caption directions and (optionally) fits the output-head modulation from the
paired latents. The concept axis and endpoint labels come from the config, so the
same exporter serves any slider concept. Calibration math stays in fp32.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from kohakumoss.model.components.embed import timestep_embedding

from .config import SliderConfig, clean_name, export_subdir_name, resolve_path
from .lora import TEXT_KEY

__all__ = [
    "collect",
    "export_lora",
    "factors",
    "fit_time",
    "templates",
]

HEAD_KEY = "diffusion_model.video_head_modulation"
LAST_KEY = "diffusion_model.final_linear_video"
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def factors(state: dict, name: str, a: torch.Tensor, b: torch.Tensor, dtype=torch.float16) -> None:
    """Write one low-rank pair as lora_down / lora_up / alpha (balanced norms)."""
    a = a.float()
    b = b.float()
    rank = a.shape[0]
    if b.shape[1] != rank or a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"{name}: factor shapes {tuple(a.shape)} / {tuple(b.shape)} do not match")
    sc = (
        b.norm(dim=0).clamp_min(1e-9) / a.norm(dim=1).clamp_min(1e-9)
    ).sqrt()
    state[name + ".lora_down.weight"] = (a * sc[:, None]).to(dtype).contiguous()
    state[name + ".lora_up.weight"] = (b / sc[None, :]).to(dtype).contiguous()
    state[name + ".alpha"] = torch.tensor(float(rank), dtype=torch.float32)


def collect(
    trained: dict[str, torch.Tensor],
    tgain: float = 1.0,
    jgain: float = 1.0,
    qk: float = 1.0,
    early: float = 1.0,
    dtype=torch.float16,
) -> dict[str, torch.Tensor]:
    """Fold training A/B pairs into a ComfyUI LoRA state with per-branch gains."""
    state: dict[str, torch.Tensor] = {}
    for key, a in trained.items():
        if not key.endswith(".A"):
            continue
        name = key[:-2]
        gain = float(tgain) if name == TEXT_KEY else 0.4 * float(jgain)
        if name.endswith((".q", ".k")):
            gain *= float(qk)
        if name != TEXT_KEY:
            parts = name.split(".")
            if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) <= 8:
                gain *= float(early)
        if gain != 0.0:
            factors(state, name, a, trained[name + ".B"] * (gain / 4.0), dtype)
    return state


def calibrate_empty(
    xs: dict[str, torch.Tensor],
    ids: list[int],
    proj_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit the 7 empty-caption directions and their positive/negative shift."""
    b_list, x_list = [], []
    for slot in ids:
        base, day, night = (xs[f"{k}{slot}"].float() for k in ("base", "day", "night"))
        x_list.append(base)
        b_list.append((day[-7:] - night[-7:]) * 0.5)
    x = torch.cat(x_list)
    w = proj_weight.detach().float().cpu()
    if "empty" in xs:
        nc = xs["empty"].float()
    else:
        raise ValueError("text cache has no empty caption embedding")
    if len(nc) < 10:
        raise ValueError(f"empty caption embedding has {len(nc)} tokens, expected at least 10")
    gram = x.T @ x
    gram.diagonal().add_(0.08 * x.square().sum() / len(x))
    d = torch.linalg.solve(gram, nc.T)
    a = torch.linalg.solve(nc @ d, d.T)[3:]
    b = w @ torch.stack(b_list).mean(0).T
    return a.contiguous(), b.contiguous()


def templates(states: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concept axis (latent difference) + mean step template from the paired caches."""
    d_terms = []
    u_rows = []
    sigma_ref = None
    sigma_any = None
    for state in states:
        clean = state["clean"].float()
        d_terms.append((clean[1].mean(0) - clean[0].mean(0)) * 0.5)
        sigma = state.get("sigma")
        if sigma is not None and sigma_any is None:
            sigma_any = sigma.float().cpu()
        if sigma_ref is not None:
            continue
        if sigma is None or "cond0" not in state or "uncond0" not in state:
            continue
        rows = []
        for j in range(len(sigma)):
            cond = state.get(f"cond{j}")
            uncond = state.get(f"uncond{j}")
            if cond is None or uncond is None:
                break
            v = cond.float() - uncond.float()
            rows.append((v[0] - v[1]).mean(0) * 0.5)
        if rows:
            u_rows.append(torch.stack(rows))
            sigma_ref = sigma.float().cpu()
    m = torch.stack(d_terms).mean(0)
    axis = F.normalize(m, dim=0)
    if sigma_ref is None:
        sigma_ref = sigma_any
    if sigma_ref is None:
        raise ValueError("no pair state carries sigma to build the time template")
    if u_rows:
        width = min(len(r) for r in u_rows)
        u = torch.stack([r[:width] for r in u_rows]).mean(0)
        sigma_ref = sigma_ref[:width]
    else:
        u = torch.zeros(len(sigma_ref), 128)
    non_zero = float(u.abs().sum()) > 0
    if non_zero:
        proj = float(u[0] @ axis)
        if proj < 0:
            u = -u
    return m, axis, u, sigma_ref


def _linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.linear(x, w, b)


def fit_time(
    state: dict,
    weights: dict[str, torch.Tensor],
    m: torch.Tensor,
    axis: torch.Tensor,
    u: torch.Tensor,
    sigma: torch.Tensor,
    *,
    gain: float,
    bend: float,
    late: float,
    color: float,
    delay: float = 0.0,
    start: float = 0.0,
    dtype=torch.float16,
) -> None:
    """Fit the output-head modulation LoRA to the step-wise modulation template."""
    t = torch.linspace(0.0, 1.0, 1001)
    freq = int(weights["freq_dim"])
    x = timestep_embedding(t * 1000.0, freq)
    x = _linear(F.silu(_linear(x, weights["te0_w"], weights["te0_b"])), weights["te2_w"], weights["te2_b"])
    w = weights["final_w"]
    ab = _linear(x, weights["head_w"], weights["head_b"])
    norm = weights["final_norm"]

    u = color * u + (1.0 - color) * (u @ axis)[:, None] * axis
    knots = torch.cat([t[:1], sigma.flip(0)])
    j = torch.searchsorted(knots, t).clamp(1, len(knots) - 1)
    u = torch.cat([u[:1] * 0.0, u.flip(0)])
    dt = (t - knots[j - 1]) / (knots[j] - knots[j - 1]).clamp_min(1e-8)
    y = u[j - 1] + dt[:, None] * (u[j] - u[j - 1])
    envelope = gain
    if delay > 0:
        fade = torch.sigmoid((delay - t) * 360)[:, None]
        envelope = fade * gain + (1.0 - fade) * start
    target = envelope * y + late * (4.0 * t * (1.0 - t))[:, None] * m
    wt = (1.0 + 9.0 * t.pow(14)).sqrt()[:, None]
    features = x * wt
    k_mat = features @ features.T
    k_mat.diagonal().add_(k_mat.diagonal().median() * 1e-4)
    joint = torch.cat([target, bend * (y @ axis)[:, None]], 1)
    u_svd, s_svd, v_svd = torch.linalg.svd(joint, full_matrices=False)
    rank = min(10, int((s_svd > s_svd[0] * 1e-6).sum()))
    if rank == 0:
        return
    a_mat = (
        features.T @ torch.linalg.solve(k_mat, u_svd[:, :rank] * s_svd[:rank] * wt)
    ).T
    b_mat = w.T @ torch.linalg.solve(
        w @ w.T + torch.eye(len(w)) * 1e-6, v_svd[:rank, :-1].T
    )
    if bend:
        shift, scale = ab.chunk(2, dim=-1)
        sd = ((1.0 + scale) * norm).square().mean(0).sqrt()
        basis = torch.cat([w, shift[::5]], 0)
        raw = F.one_hot(sd.argmin(), num_classes=len(sd)).to(basis.dtype)
        wb = basis / (sd**2 + 1e-4)[None, :]
        null = raw - wb.T @ torch.linalg.solve(
            wb @ basis.T + torch.eye(len(wb)) * 1e-6, basis @ raw
        )
        n_vec = F.normalize(null, dim=0)
        amp = 18.0
        b_mat = b_mat + amp * n_vec[:, None] * v_svd[:rank, -1]
        factors(state, LAST_KEY, n_vec[None, :], axis[:, None] / (amp * 4.0), dtype)
    factors(state, HEAD_KEY, a_mat, torch.cat([b_mat, torch.zeros_like(b_mat)], 0) / 4.0, dtype)


def _model_weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The frozen tensors the output-head fit reads (kept dense by the loader)."""
    sd = model.state_dict()
    need = {
        "time_embedding.0.weight",
        "time_embedding.0.bias",
        "time_embedding.2.weight",
        "time_embedding.2.bias",
        "video_head_modulation.weight",
        "video_head_modulation.bias",
        "final_norm_video.weight",
        "final_linear_video.weight",
    }
    missing = sorted(k for k in need if k not in sd)
    if missing:
        raise RuntimeError(f"model lacks export tensors: {missing}")
    get = lambda name: sd[name].detach().float().cpu()  # noqa: E731
    return {
        "freq_dim": int(model.cfg.freq_dim),
        "te0_w": get("time_embedding.0.weight"),
        "te0_b": get("time_embedding.0.bias"),
        "te2_w": get("time_embedding.2.weight"),
        "te2_b": get("time_embedding.2.bias"),
        "head_w": get("video_head_modulation.weight"),
        "head_b": get("video_head_modulation.bias"),
        "final_norm": get("final_norm_video.weight"),
        "final_w": get("final_linear_video.weight"),
    }


def export_lora(
    cfg: SliderConfig,
    checkpoint: str | Path,
    model: torch.nn.Module | None,
    xs: dict[str, torch.Tensor] | None,
    states: list[dict] | None,
    log=print,
    step_hint: int = 0,
) -> dict:
    """Write the final ComfyUI LoRA and return its path + metadata summary."""
    checkpoint = Path(checkpoint)
    trained = load_file(str(checkpoint))
    dtype = _DTYPES.get(cfg.export_dtype, torch.float16)
    state = collect(trained, cfg.text_gain, cfg.joint_gain, cfg.qk, cfg.early, dtype)
    calibrate = bool(cfg.calibrate)
    meta_tail = {}
    if calibrate:
        if xs is None or states is None or model is None:
            raise ValueError("calibration needs the text cache, pair states and the loaded model")
        ids = [int(s["slot"]) for s in states]
        proj_w = model.text_embedder.proj.weight.detach().float().cpu()
        empty_a, empty_b = calibrate_empty(xs, ids, proj_w)
        a_txt = trained[TEXT_KEY + ".A"].float()
        b_txt = trained[TEXT_KEY + ".B"].float() * float(cfg.text_gain)
        b_txt[:, 1:] += float(cfg.tail) * empty_b
        if float(cfg.blank):
            a_txt = torch.cat([a_txt, empty_a], 0)
            b_txt = torch.cat([b_txt, empty_b * float(cfg.blank)], 1)
        factors(state, TEXT_KEY, a_txt, b_txt / 4.0, dtype)
        m, axis, u, sigma = templates(states)
        weights = _model_weights(model)
        fit_time(
            state,
            weights,
            m,
            axis,
            u,
            sigma,
            gain=float(cfg.ambient_gain),
            bend=float(cfg.bend),
            late=float(cfg.late),
            color=float(cfg.color),
            delay=float(cfg.delay),
            start=float(cfg.start),
            dtype=dtype,
        )
        meta_tail = {
            "blank": cfg.blank,
            "tail": cfg.tail,
            "gain": cfg.ambient_gain,
            "bend": cfg.bend,
            "late": cfg.late,
            "color": cfg.color,
            "delay": cfg.delay,
            "start": cfg.start,
        }
    for name, tensor in state.items():
        if not tensor.isfinite().all() or (tensor.ndim >= 2 and float(tensor.float().norm()) == 0.0):
            raise RuntimeError(f"export tensor is invalid: {name}")

    export_dir = resolve_path(cfg.export_dir)
    name = export_subdir_name(cfg.export_dir, cfg.export_name)
    out_dir = export_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    count = 0
    try:
        with safe_open(str(checkpoint), framework="pt") as doc:
            md = doc.metadata() or {}
        step = int(md.get("step") or 0)
        count = int(md.get("count") or 0)
    except Exception:  # noqa: BLE001 - metadata is optional
        pass
    if step <= 0:
        step = max(0, int(step_hint))
    path = out_dir / f"{name}--step{step:08d}-comfy.safetensors"
    n = 2
    while path.exists():
        stem = clean_name(f"{name}_{n}")
        path = out_dir / f"{stem}--step{step:08d}-comfy.safetensors"
        n += 1
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    axis = str(cfg.axis_name or "").strip() or "Custom"
    pos = str(cfg.pos_label or "").strip() or "positive"
    neg = str(cfg.neg_label or "").strip() or "negative"
    meta = {
        "modelspec.title": f"MOSS Image Base | {axis} Slider",
        "modelspec.description": (
            f"Slider LoRA ({axis}). Positive = {pos}; negative = {neg}. "
            "MODEL only. No trigger. Test at -4 / 0 / +4."
        ),
        "ss_sd_model_name": Path(cfg.weights).name,
        "ss_base_model_version": "MOSS-Image-Base",
        "ss_network_module": "networks.lora",
        "trigger_words": "",
        "ss_steps": str(step),
        "training_pairs": str(count),
        "training_method": "Signed flow matching on paired MOSS image latents plus trajectory distillation"
        + (" and fitted output-head modulation" if calibrate else ""),
        "source_sha256": digest,
        "slider_axis": axis,
        "positive_label": pos,
        "negative_label": neg,
        "semantic_gain": str(cfg.text_gain),
        "joint_gain": str(cfg.joint_gain),
        "qk_multiplier": str(cfg.qk),
        "early_multiplier": str(cfg.early),
    }
    for key, value in meta_tail.items():
        meta[key] = str(value)
    tensors = {k: v.contiguous().cpu() for k, v in state.items()}
    save_file(tensors, str(path), metadata=meta)
    log(f"[slider] exported {len(tensors) // 3} modules to {path} ({path.stat().st_size} bytes)")
    return {
        "path": str(path),
        "modules": len(tensors) // 3,
        "tensors": len(tensors),
        "bytes": path.stat().st_size,
        "step": step,
        "count": count,
    }
