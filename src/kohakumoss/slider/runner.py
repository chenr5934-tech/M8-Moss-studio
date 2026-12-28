"""Orchestrate one slider run: paired data -> signed LoRA -> ComfyUI export.

The panel launches `scripts/train/slider.py`, which calls `run_slider(globals())`.
A run writes the same artefacts the monitor expects (`config.json`, `metrics.jsonl`,
`log.txt`) plus its checkpoints under `<run>/checkpoints/`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from . import loader
from .config import (
    SliderConfig,
    clean_name,
    resolve_path,
    total_steps,
    validate,
)
from .export import export_lora
from .lora import fit
from .pairs import ensure_dataset, load_work_dataset
from .preview import generate_preview
from .scenes import build_scenes

__all__ = ["run_slider"]


def _pair_estimate(cfg: SliderConfig) -> int:
    """Pair count before loading any weights (for the run snapshot's STEPS)."""
    try:
        if cfg.data_mode == "custom":
            return len(build_scenes(cfg.data_mode, cfg.scene_file, cfg.scene_limit))
        if cfg.data_mode == "pairs" and cfg.pairs_dir:
            root = resolve_path(cfg.pairs_dir)
            if root.is_dir():
                return len([p for p in root.glob("*.safetensors") if p.stem.isdigit()])
    except Exception:  # noqa: BLE001 - best effort for progress metadata
        pass
    return 0


def _json_safe(value):
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    return value


def _write_snapshot(run_dir: Path, tag: str, cfg: SliderConfig, weights: str, device, pairs: int) -> None:
    data = cfg.as_dict()
    steps = total_steps(cfg, pairs) or max(1, cfg.epochs)
    snap = {
        "RUN_NAME": tag,
        "ALGO": "slider",
        "PRECISION": "bf16",
        "DEVICE": str(device),
        "DIM": cfg.rank,
        "ALPHA": cfg.rank,
        "STEPS": steps,
        "WEIGHTS": weights,
        "LR": cfg.lr,
        "OPTIMIZER": "adamw",
        "BATCH_SIZE": 1,
        "GRAD_ACC": 1,
        "SAVE_EVERY": cfg.save_every,
        "EXPORT_FORMATS": ["comfy"],
        "EXPORT_DIR": cfg.export_dir,
        "EXPORT_NAME": cfg.export_name,
        "TRAIN_MODE": "slider",
        "SLIDER_PAIRS": pairs,
        "SLIDER_DATA_MODE": cfg.data_mode,
        "SLIDER_STAGE": cfg.stage,
        "SLIDER_CONFIG": {k: _json_safe(v) for k, v in data.items()},
    }
    (run_dir / "config.json").write_text(
        json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _latest_checkpoint(run_dir: Path, work_dir: Path) -> Path | None:
    for root in (run_dir / "checkpoints", work_dir / "checkpoints"):
        if not root.is_dir():
            continue
        files = sorted(root.glob("*.safetensors"))
        if files:
            return files[-1]
    return None


def run_slider(g: dict, log=print) -> int:
    """Run one slider stage from the train-script globals; returns an exit code."""
    cfg = SliderConfig.from_globals(g)
    problems = validate(cfg)
    if problems:
        raise SystemExit("slider config problems:\n- " + "\n- ".join(problems))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("slider training needs a CUDA device with bf16 support.")
    weights = str(resolve_path(cfg.weights))
    tag = clean_name(cfg.run_name) or time.strftime("%Y%m%d-%H%M%S") + "-slider"
    out_root = resolve_path(cfg.out_dir)
    run_dir = out_root / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = (run_dir / "log.txt").open("a", encoding="utf-8")

    def emit(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            print(line.encode("ascii", "replace").decode("ascii"), flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    work_dir = resolve_path(cfg.work_dir)
    pairs = _pair_estimate(cfg)
    _write_snapshot(run_dir, tag, cfg, weights, device, pairs)
    emit(
        f"slider run={tag} stage={cfg.stage} data={cfg.data_mode} pairs={pairs} "
        f"rank={cfg.rank} epochs={cfg.epochs}"
    )
    model = None
    try:
        if cfg.stage in ("all", "data", "train"):
            xs, states, _rows = ensure_dataset(cfg, weights, device, emit)
        elif cfg.calibrate:
            if not (work_dir / "text.safetensors").is_file():
                raise SystemExit(
                    "SLIDER_STAGE='export' with calibration needs a prepared "
                    f"SLIDER_WORK_DIR: {work_dir}"
                )
            xs, states, _rows = load_work_dataset(work_dir)
        else:
            xs = states = None
        if states is not None:
            pairs = len(states)
            _write_snapshot(run_dir, tag, cfg, weights, device, pairs)
        if cfg.stage == "data":
            emit(f"slider data ready: {work_dir} ({len(states) if states else 0} pairs)")
            return 0

        if cfg.stage == "export":
            ckpt = resolve_path(cfg.resume) if cfg.resume else _latest_checkpoint(run_dir, work_dir)
            if ckpt is None or not Path(ckpt).is_file():
                raise SystemExit(
                    "no checkpoint to export: set SLIDER_RESUME or keep checkpoints under the run"
                )
            need_model = cfg.calibrate or cfg.preview
            model = loader.load_dit(weights, device, cfg.base_precision, emit) if need_model else None
            res = export_lora(cfg, ckpt, model, xs, states, emit, step_hint=pairs * cfg.epochs)
            emit(f"slider export done: {res['path']}")
            if cfg.preview:
                step = int(res.get("step") or (pairs * cfg.epochs) or 0)
                res["preview"] = generate_preview(
                    cfg, model, weights, device, res["path"], run_dir, step, emit
                )
            return 0

        model = loader.load_dit(weights, device, cfg.base_precision, emit)
        fit_res = fit(
            model,
            xs,
            states,
            cfg,
            run_dir,
            device=device,
            log=emit,
            metrics_path=run_dir / "metrics.jsonl",
        )
        emit(
            f"slider training done: {fit_res['steps']} steps, checkpoint={fit_res['checkpoint']}"
        )
        if cfg.stage == "train":
            return 0
        res = export_lora(
            cfg,
            fit_res["checkpoint"],
            model,
            xs,
            states,
            emit,
            step_hint=fit_res["steps"],
        )
        emit(f"slider export done: {res['path']}")
        if cfg.preview:
            step = int(res.get("step") or fit_res["steps"] or 0)
            res["preview"] = generate_preview(
                cfg, model, weights, device, res["path"], run_dir, step, emit
            )
        return 0
    finally:
        log_file.close()
        if model is not None:
            del model
        loader.free_cuda(device)
