"""Signed LoRA training for a concept slider (paired flow matching + distillation).

Attention projections on the selected blocks carry one signed low-rank increment
(positive end = +s, negative end = -s); the diffusion model's text projection
carries the fitted 8-direction semantic delta. The optimizer only updates the new
factors; the backbone stays frozen. The same routine serves any paired concept.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from kohakumoss.memory.runners import CheckpointRunner

from .config import SliderConfig, resolve_path
from .pairs import pack

__all__ = [
    "TEXT_KEY",
    "fit",
    "seminit",
]

TEXT_KEY = "diffusion_model.text_embedder.proj"
_TEACHER_NORMS = (0.05, 0.043, 0.028, 0.018, 0.012, 0.007, 0.004, 0.002, 0.001)
_IMAGE_SIGMAS = (0.967, 0.93, 0.89, 0.845, 0.76, 0.66, 0.5)
_TEACHER_K = (0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8)


def _layer_key(idx: int, proj: str) -> str:
    return f"diffusion_model.layers.{idx}.proj.{proj}"


def seminit(
    xs: dict[str, torch.Tensor],
    ids: list[int],
    proj_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit the 8 text-role readouts and the positive-minus-negative direction."""
    w = proj_weight.detach().float().cpu()
    x_parts = []
    y_parts = []
    shifts = []
    for i in ids:
        base, day, night = (xs[f"{k}{i}"].float() for k in ("base", "day", "night"))
        n = len(base) - 10
        for z in (base, day, night):
            yy = torch.zeros(len(z), 8)
            yy[3:-7, 0] = 1.0
            yy[-7:, 1:] = torch.eye(7)
            x_parts.append(z)
            y_parts.append(yy)
        if i % 3 != 1 and n > 0:
            prefix = (day[-7 - n : -7] - night[-7 - n : -7]).mean(0)
        else:
            prefix = torch.zeros(day.shape[-1], dtype=day.dtype)
        shifts.append(torch.cat([prefix[None, :], day[-7:] - night[-7:]], 0))
    x = torch.cat(x_parts)
    y = torch.cat(y_parts)
    if "empty" in xs:
        null = torch.linalg.qr(xs["empty"].float().T)[0]
    else:
        null = torch.zeros(x.shape[-1], 0)
    x = x - x @ null @ null.T
    gram = x.T @ x
    gram.diagonal().add_(0.35 * x.square().sum() / len(x))
    a = torch.linalg.solve(gram, x.T @ y).T
    a = a - a @ null @ null.T
    b = 0.5 * w @ torch.stack(shifts).mean(0).T
    b[:, 0] *= 1.3
    print(
        "role rms",
        float((x @ a.T - y).square().mean().sqrt()),
        "direction std",
        tuple(round(float(v), 4) for v in b.std(0)[:4]),
        flush=True,
    )
    return a.contiguous(), b.contiguous()


def _load_parent(path: str | Path) -> dict[str, torch.Tensor]:
    parent_path = Path(path)
    if parent_path.is_dir():
        found = sorted(parent_path.glob("*.safetensors"))
        if not found:
            raise SystemExit(f"parent checkpoint directory holds no safetensors: {parent_path}")
        parent_path = found[-1]
    if not parent_path.is_file():
        raise SystemExit(f"parent checkpoint not found: {parent_path}")
    return load_file(str(parent_path))


def _build_positions(ids: list[int], cfg: SliderConfig, expand: bool, rng: random.Random):
    """(slot, polarity, task kind, trajectory step) for every training step."""
    out = []
    for ep in range(cfg.epochs):
        group = []
        for n, i in enumerate(ids):
            pol = (n + ep) % 2
            if expand:
                use_image = (n // 2 + ep) % 2 == 0
                kind = 5 if use_image and n % 5 == 0 else 1 if use_image else 2
            else:
                kind = (ep // 2 + n + ep % 2) % 6
            group.append((i, pol, kind, rng.choice(_TEACHER_K)))
        rng.shuffle(group)
        out.extend(group)
    return out


def fit(
    model: torch.nn.Module,
    xs: dict[str, torch.Tensor],
    states: list[dict],
    cfg: SliderConfig,
    out_dir: Path,
    device: torch.device | str = "cuda",
    log=print,
    metrics_path: Path | None = None,
) -> dict:
    """Train the signed slider factors; returns final checkpoint info."""
    torch.set_num_threads(4)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed + 197)
    device = torch.device(device)
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(metrics_path) if metrics_path else out_dir / "metrics.jsonl"
    steps_path = out_dir / "steps.jsonl"

    ids = [int(s["slot"]) for s in states]
    state_by_id = {int(s["slot"]): s for s in states}
    parent = None
    expand = False
    parent_path = cfg.parent or cfg.resume
    if parent_path:
        parent = _load_parent(resolve_path(parent_path))
        expand = True
        a_cpu, b_cpu = parent[TEXT_KEY + ".A"], parent[TEXT_KEY + ".B"]
        log(f"[slider] continuing from parent: {parent_path}")
    else:
        proj_weight = model.text_embedder.proj.weight.detach().float().cpu()
        a_cpu, b_cpu = seminit(xs, ids, proj_weight)

    dc = torch.stack(
        [z["clean"][1].float().mean(0) - z["clean"][0].float().mean(0) for z in states]
    )
    axis = F.normalize(dc.mean(0), dim=0).to(device)
    log(f"[slider] pairs={len(ids)} mean pair projection={float(dc.mean(0).norm()):.4f}")

    a = a_cpu.to(device)
    b = b_cpu.to(device)
    bscale = b.std(0).clamp_min(0.1)
    p = torch.nn.Parameter(b / bscale * float(cfg.init))
    current_strength = [1.0]
    handles = []

    def hook_text(mod, inputs, out):
        coeff = F.linear(inputs[0].float(), a)
        return (out.float() + current_strength[0] * F.linear(coeff, p * bscale)).to(out.dtype)

    handles.append(model.text_embedder.proj.register_forward_hook(hook_text))
    params: dict[str, torch.nn.Parameter] = {}

    def hook(mod, key: str):
        in_f, out_f = int(mod.in_features), int(mod.out_features)
        A = torch.nn.Parameter(torch.randn(cfg.rank, in_f, device=device) / math.sqrt(in_f))
        B = torch.nn.Parameter(torch.zeros(out_f, cfg.rank, device=device))
        if parent is not None and (key + ".A") in parent and (key + ".B") in parent:
            A.data.copy_(parent[key + ".A"].to(device=device))
            B.data.copy_(parent[key + ".B"].to(device=device))
        params[key + ".A"] = A
        params[key + ".B"] = B

        def fn(mod, inputs, out):
            v = F.linear(inputs[0].to(torch.bfloat16), A.to(torch.bfloat16)).float()
            return (out.float() + current_strength[0] * 0.4 * F.linear(v, B)).to(out.dtype)

        handles.append(mod.register_forward_hook(fn))

    depth = int(model.cfg.depth)
    for idx in cfg.layers:
        if idx >= depth:
            raise SystemExit(f"SLIDER_LAYERS holds block {idx}, model has {depth} blocks")
        for pr in "qkvo":
            mod = model.layers[idx].proj[pr]
            hook(mod, _layer_key(idx, pr))
    model.bind_ops()
    model.set_runner(
        CheckpointRunner(blocks=frozenset(i for i in range(depth) if i % 4 != 3)).bind(
            model.layers
        )
    )
    params[TEXT_KEY + ".B"] = p
    avg = {k: v.clone().detach() for k, v in params.items()}
    lr_groups = [cfg.lr, cfg.text_lr]
    opt = torch.optim.AdamW(
        [
            dict(
                params=[v for k, v in params.items() if not k.startswith(TEXT_KEY)],
                lr=cfg.lr,
            ),
            dict(params=[p], lr=cfg.text_lr),
        ],
        betas=(0.9, 0.98),
        weight_decay=float(cfg.weight_decay),
        fused=device.type == "cuda",
    )
    pos = _build_positions(ids, cfg, expand, rng)
    log(f"[slider] training {len(pos)} steps ({cfg.epochs} epochs x {len(ids)} pairs), expand={expand}")
    metrics_f = metrics_path.open("w", encoding="utf-8")
    steps_f = steps_path.open("w", encoding="utf-8")
    hist: list[dict] = []
    start = time.monotonic()
    final_path = None
    try:
        for j, (i, pol, kind, k) in enumerate(pos, 1):
            d = state_by_id[i]
            h, w = [int(v) for v in d["hw"].tolist()]
            empty = kind == 5
            image = kind in (0, 1, 5)
            strength = 1.0 if pol == 0 else -1.0
            if len(cfg.strengths) > 1 or cfg.strengths[0] != 1.0:
                strength *= rng.choice(cfg.strengths)
            current_strength[0] = strength
            tx, seq = pack([xs["empty"] if empty else xs[f"base{i}"]], h, w, device)
            if image:
                clean = d["clean"][pol].to(device).float()
                noise = torch.randn_like(clean)
                sigma = rng.choice(_IMAGE_SIGMAS)
                s = torch.tensor([sigma], device=device)
                z = (1.0 - sigma) * clean + sigma * noise
                target = noise - clean
            else:
                k_eff = min(k, len(d["sigma"]) - 1)
                s = d["sigma"][k_eff : k_eff + 1].to(device).float()
                z = d[f"x{k_eff}"][pol].to(device).float()
                target = d[f"cond{k_eff}"][pol].to(device).float()
            opt.zero_grad(set_to_none=True)
            pred = model(z, tx, s, seq).float()
            err = pred - target
            pool = F.avg_pool2d(err.T.reshape(1, 128, h, w), 4, 4)
            mask = d["mask"].to(device).float()
            raw = (err.square() * mask).mean()
            local = ((err @ axis).square() * mask.flatten()).mean() / 128
            glob = err.mean(0).square().mean()
            if image:
                loss = (0.15 * raw + 0.34 * pool.square().mean() + 0.29 * local + 0.22 * glob) / 0.026
            else:
                loss = (0.6 * raw + 0.23 * pool.square().mean() + 0.1 * local + 0.07 * glob) / _TEACHER_NORMS[k]
            if not empty:
                scale = 0.018 if expand else 0.004
                loss = loss + scale * (p - (b / bscale * float(cfg.init))).square().mean()
            loss.backward()
            if j == 1:
                bad = [
                    name
                    for name, v in params.items()
                    if name.endswith(".B")
                    and not name.startswith(TEXT_KEY)
                    and (v.grad is None or v.grad.norm() == 0)
                ]
                if bad:
                    raise RuntimeError(f"no gradient on attention LoRA modules: {bad[:4]}")
                log(f"[slider] verified gradient on all {sum(1 for n in params if n.endswith('.B')) - 1} attention modules")
            gn = torch.nn.utils.clip_grad_norm_(list(params.values()), float(cfg.grad_clip), error_if_nonfinite=True)
            lr_scale = min(j / 12.0, 1.0) * (0.12 + 0.88 * math.cos(j / len(pos) * math.pi / 2.0) ** 2)
            for group, base_lr in zip(opt.param_groups, lr_groups):
                group["lr"] = lr_scale * base_lr
            opt.step()
            with torch.no_grad():
                for key, v in params.items():
                    avg[key].lerp_(v, max(0.065, 1.0 / j))
            rec = {
                "step": j,
                "loss": float(loss),
                "lr": float(opt.param_groups[0]["lr"]),
                "grad_norm": float(gn),
                "pair": i,
                "phase": "flow" if image else "teacher",
                "blank": empty,
                "sign": strength,
                "sigma": float(s),
                "err": float(raw),
                "elapsed": round(time.monotonic() - start, 1),
            }
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()
            part = dict(rec)
            part["time"] = rec["elapsed"]
            part["gn"] = rec["grad_norm"]
            steps_f.write(json.dumps(part) + "\n")
            steps_f.flush()
            hist.append(rec)
            if j % 16 == 0 or j <= 3 or j == len(pos):
                teacher = [r["loss"] for r in hist[-32:] if r["phase"] == "teacher"]
                flow = [r["loss"] for r in hist[-32:] if r["phase"] == "flow"]
                log(
                    f"[slider] step {j}/{len(pos)} loss={float(loss):.4f} "
                    f"gn={float(gn):.3f} flow={sum(flow)/len(flow) if flow else 0:.3f} "
                    f"teacher={sum(teacher)/len(teacher) if teacher else 0:.3f} "
                    f"{rec['elapsed']:.1f}s"
                )
            if cfg.save_every > 0 and (j % cfg.save_every == 0 or j == len(pos)):
                final_path = ckpt_dir / f"step{j:06d}.safetensors"
                state = {
                    **avg,
                    TEXT_KEY + ".A": a.cpu(),
                    TEXT_KEY + ".B": (avg[TEXT_KEY + ".B"] * bscale).cpu(),
                    "axis": axis.cpu(),
                }
                save_file(
                    {k: v.contiguous().cpu() for k, v in state.items()},
                    str(final_path),
                    metadata={
                        "step": str(j),
                        "count": str(len(ids)),
                        "pairs": str(len(ids)),
                        "rank": str(cfg.rank),
                    },
                )
                log(f"[slider] saved checkpoint {final_path}")
            del loss, pred, err, pool, raw, local, glob
    finally:
        metrics_f.close()
        steps_f.close()
        for handle in handles:
            handle.remove()
    if final_path is None:
        # save_every=0: still write one final checkpoint for export
        final_path = ckpt_dir / f"step{len(pos):06d}.safetensors"
        state = {
            **avg,
            TEXT_KEY + ".A": a.cpu(),
            TEXT_KEY + ".B": (avg[TEXT_KEY + ".B"] * bscale).cpu(),
            "axis": axis.cpu(),
        }
        save_file(
            {k: v.contiguous().cpu() for k, v in state.items()},
            str(final_path),
            metadata={"step": str(len(pos)), "count": str(len(ids)), "rank": str(cfg.rank)},
        )
    return {
        "checkpoint": str(final_path),
        "steps": len(pos),
        "pairs": len(ids),
        "axis": axis.cpu(),
        "scale": bscale.cpu(),
    }
