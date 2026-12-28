"""Slider-training configuration: typed view over the script globals and validation.

A slider learns one concept axis from paired positive/negative samples (age, texture,
expression, light, ...). The panel writes SLIDER_* globals to config.py;
scripts/train/slider.py passes its merged globals here. All paths resolve against
the repository root so the same config works from the panel and a terminal.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_PREVIEW_PROMPT = (
    "An adult traveler in a dark coat holding a brass lantern, standing beside a "
    "stone bridge, detailed illustration"
)

__all__ = [
    "DATA_MODES",
    "DEFAULT_PREVIEW_PROMPT",
    "PRECISIONS",
    "STAGES",
    "SliderConfig",
    "clean_name",
    "export_subdir_name",
    "repo_root",
    "resolve_path",
    "total_steps",
]

STAGES = ("all", "data", "train", "export")
DATA_MODES = ("custom", "pairs")
PRECISIONS = ("auto", "bf16", "int8")
_EXPORT_NAME_MAX = 64
_BAD_NAME = re.compile(r'[\\/:*?"<>|]+')


def repo_root() -> Path:
    """Repository root (the checkout holding scripts/ and configs/)."""
    return Path(__file__).resolve().parents[3]


def resolve_path(raw: str | Path) -> Path:
    """Relative paths resolve against the repository root."""
    path = Path(str(raw or "").strip())
    if not str(path):
        return path
    return path if path.is_absolute() else repo_root() / path


def clean_name(raw: str) -> str:
    """Export / run name with Windows-illegal characters removed, capped at 64."""
    text = _BAD_NAME.sub("-", str(raw or "").strip())
    return text.strip(" .-")[:_EXPORT_NAME_MAX]


def export_subdir_name(export_dir: str, raw_name: str) -> str:
    """The export folder under export_dir; `_2`, `_3` ... when already taken."""
    root = resolve_path(export_dir)
    name = clean_name(raw_name) or "slider"
    if not export_dir:
        return name

    def taken(candidate: str) -> bool:
        target = root / candidate
        try:
            if not target.exists():
                return False
            return True if not target.is_dir() else any(target.iterdir())
        except OSError:
            return True

    if not taken(name):
        return name
    n = 2
    while True:
        suffix = f"_{n}"
        base = name[: max(1, _EXPORT_NAME_MAX - len(suffix))].rstrip(" .-")
        candidate = f"{base}{suffix}"
        if not taken(candidate):
            return candidate
        n += 1


def _as_int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


def _as_pair(value, default: tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return int(value[0]), int(value[1])
        except (TypeError, ValueError):
            return default
    text = str(value or "").replace("x", ",").replace("\u00d7", ",")
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) == 2:
        try:
            return int(float(parts[0])), int(float(parts[1]))
        except (TypeError, ValueError):
            return default
    return default


def _as_float_list(value, default: tuple[float, ...]) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [p for p in str(value or "").replace(";", ",").split(",") if p.strip()]
    out: list[float] = []
    for item in items:
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append(number)
    return tuple(out) or default


def _as_int_list(value, default: tuple[int, ...]) -> tuple[int, ...]:
    out = []
    for number in _as_float_list(value, ()):
        out.append(int(round(number)))
    return tuple(out) or default


def _as_prompts(value, default: tuple[str, ...]) -> tuple[str, ...]:
    """Prompts from a list or blank-line separated text; single newlines collapse."""
    if isinstance(value, (list, tuple)):
        items = [" ".join(str(v).split()) for v in value]
        return tuple(x for x in items if x) or default
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    out = []
    for block in text.split("\n\n"):
        one = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if one:
            out.append(one)
    return tuple(out) or default


@dataclass
class SliderConfig:
    """Typed slider run knobs (script globals `SLIDER_*` + WEIGHTS)."""

    weights: str = ""
    stage: str = "all"
    data_mode: str = "custom"
    scene_file: str = ""
    pairs_dir: str = ""
    scene_limit: int = 0
    work_dir: str = "datasets/slider"
    gen_size: tuple[int, int] = (448, 576)
    gen_steps: int = 13
    gen_cfg: float = 3.0
    gen_seed: int = 19622
    lr: float = 1.8e-4
    text_lr: float = 0.029
    epochs: int = 12
    rank: int = 16
    init: float = 0.86
    strengths: tuple[float, ...] = (1.0,)
    layers: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38)
    grad_clip: float = 0.45
    weight_decay: float = 0.009
    seed: int = 740
    save_every: int = 180
    resume: str = ""
    base_precision: str = "auto"
    axis_name: str = "Custom"
    pos_label: str = "\u6b63\u7aef"
    neg_label: str = "\u8d1f\u7aef"
    preview: bool = True
    preview_prompts: tuple[str, ...] = (DEFAULT_PREVIEW_PROMPT,)
    preview_seeds: tuple[int, ...] = (0,)
    preview_strengths: tuple[float, ...] = (-4.0, -2.0, 0.0, 2.0, 4.0)
    preview_size: tuple[int, int] = (512, 768)
    preview_steps: int = 26
    preview_cfg: float = 3.0
    export_dir: str = "outputs/lora"
    export_name: str = "MOSS_Image_Base_Slider"
    calibrate: bool = True
    text_gain: float = 1.0
    joint_gain: float = 1.0
    qk: float = 1.0
    early: float = 1.0
    blank: float = 3.25
    tail: float = 0.5
    ambient_gain: float = 2.47
    bend: float = -0.41
    late: float = 0.036
    color: float = 0.8
    delay: float = 0.0
    start: float = 0.0
    export_dtype: str = "fp16"
    out_dir: str = "runs/slider"
    run_name: str = ""
    parent: str = ""

    @classmethod
    def from_globals(cls, g: dict) -> "SliderConfig":
        """Pick WEIGHTS / SLIDER_* out of a train-script globals dict."""
        get = g.get
        prompts = (
            _as_prompts(get("SLIDER_PREVIEW_PROMPTS"), ())
            if "SLIDER_PREVIEW_PROMPTS" in g
            else (DEFAULT_PREVIEW_PROMPT,)
        )
        data_mode = str(get("SLIDER_DATA_MODE", "custom") or "custom").strip().lower()
        work_dir = str(get("SLIDER_WORK_DIR", "datasets/slider") or "").strip()
        scene_file = str(get("SLIDER_SCENE_FILE", "") or "").strip()
        if data_mode == "custom" and not scene_file and work_dir:
            scene_file = work_dir.replace("\\", "/").rstrip("/") + "/sample_pairs.json"
        return cls(
            weights=str(get("WEIGHTS", "") or "").strip(),
            stage=str(get("SLIDER_STAGE", "all") or "all").strip().lower(),
            data_mode=data_mode,
            scene_file=scene_file,
            pairs_dir=str(get("SLIDER_PAIRS_DIR", "") or "").strip(),
            scene_limit=max(0, _as_int(get("SLIDER_SCENE_LIMIT", 0), 0)),
            work_dir=work_dir,
            gen_size=_as_pair(get("SLIDER_GEN_SIZE", (448, 576)), (448, 576)),
            gen_steps=_as_int(get("SLIDER_GEN_STEPS", 13), 13),
            gen_cfg=_as_float(get("SLIDER_GEN_CFG", 3.0), 3.0),
            gen_seed=_as_int(get("SLIDER_GEN_SEED", 19622), 19622),
            lr=_as_float(get("SLIDER_LR", 1.8e-4), 1.8e-4),
            text_lr=_as_float(get("SLIDER_TEXT_LR", 0.029), 0.029),
            epochs=_as_int(get("SLIDER_EPOCHS", 12), 12),
            rank=_as_int(get("SLIDER_RANK", 16), 16),
            init=_as_float(get("SLIDER_INIT", 0.86), 0.86),
            strengths=_as_float_list(get("SLIDER_STRENGTHS", "1"), ()),
            layers=_as_int_list(
                get("SLIDER_LAYERS", "2,5,8,11,14,17,20,23,26,29,32,35,38"), ()
            ),
            grad_clip=_as_float(get("SLIDER_GRAD_CLIP", 0.45), 0.45),
            weight_decay=_as_float(get("SLIDER_WEIGHT_DECAY", 0.009), 0.009),
            seed=_as_int(get("SLIDER_SEED", 740), 740),
            save_every=_as_int(get("SLIDER_SAVE_EVERY", 180), 180),
            resume=str(get("SLIDER_RESUME", "") or "").strip(),
            parent=str(get("SLIDER_PARENT", "") or "").strip(),
            base_precision=str(get("SLIDER_BASE_PRECISION", "auto") or "auto").strip().lower(),
            axis_name=str(get("SLIDER_AXIS_NAME", "Custom") or "Custom").strip() or "Custom",
            pos_label=str(get("SLIDER_POS_LABEL", "\u6b63\u7aef") or "\u6b63\u7aef").strip()
            or "\u6b63\u7aef",
            neg_label=str(get("SLIDER_NEG_LABEL", "\u8d1f\u7aef") or "\u8d1f\u7aef").strip()
            or "\u8d1f\u7aef",
            preview=_as_bool(get("SLIDER_PREVIEW", True), True),
            preview_prompts=prompts,
            preview_seeds=_as_int_list(get("SLIDER_PREVIEW_SEEDS", "0"), ()),
            preview_strengths=_as_float_list(
                get("SLIDER_PREVIEW_STRENGTHS", "-4,-2,0,2,4"), ()
            ),
            preview_size=_as_pair(get("SLIDER_PREVIEW_SIZE", "512,768"), (512, 768)),
            preview_steps=_as_int(get("SLIDER_PREVIEW_STEPS", 26), 26),
            preview_cfg=_as_float(get("SLIDER_PREVIEW_CFG", 3.0), 3.0),
            export_dir=str(get("SLIDER_EXPORT_DIR", "outputs/lora") or "").strip(),
            export_name=str(get("SLIDER_EXPORT_NAME", "MOSS_Image_Base_Slider") or "").strip(),
            calibrate=_as_bool(get("SLIDER_CALIBRATE", True), True),
            text_gain=_as_float(get("SLIDER_TEXT_GAIN", 1.0), 1.0),
            joint_gain=_as_float(get("SLIDER_JOINT_GAIN", 1.0), 1.0),
            qk=_as_float(get("SLIDER_QK", 1.0), 1.0),
            early=_as_float(get("SLIDER_EARLY", 1.0), 1.0),
            blank=_as_float(get("SLIDER_BLANK", 3.25), 3.25),
            tail=_as_float(get("SLIDER_TAIL", 0.5), 0.5),
            ambient_gain=_as_float(get("SLIDER_AMBIENT_GAIN", 2.47), 2.47),
            bend=_as_float(get("SLIDER_BEND", -0.41), -0.41),
            late=_as_float(get("SLIDER_LATE", 0.036), 0.036),
            color=_as_float(get("SLIDER_COLOR", 0.8), 0.8),
            delay=_as_float(get("SLIDER_DELAY", 0.0), 0.0),
            start=_as_float(get("SLIDER_START", 0.0), 0.0),
            export_dtype=str(get("SLIDER_EXPORT_DTYPE", "fp16") or "fp16").strip().lower(),
            out_dir=str(get("SLIDER_OUT_DIR", "runs/slider") or "").strip(),
            run_name=str(get("SLIDER_RUN_NAME", "") or "").strip(),
        )

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def total_steps(cfg: SliderConfig, pair_count: int) -> int:
    """Training steps = epochs x pairs (one step per pair per epoch)."""
    return max(0, int(cfg.epochs) * int(pair_count))


def validate(cfg: SliderConfig) -> list[str]:
    """Human-readable problems that block a slider run (empty list = ok)."""
    out: list[str] = []
    if cfg.stage not in STAGES:
        out.append(f"SLIDER_STAGE={cfg.stage!r} not in {STAGES}")
    weights = resolve_path(cfg.weights)
    if not cfg.weights:
        out.append("WEIGHTS is empty: set the MOSS pipeline directory.")
    elif not weights.is_dir():
        out.append(f"WEIGHTS is not a directory: {weights}")
    else:
        for part in ("transformer", "text_encoder", "vae"):
            if not (weights / part).is_dir():
                out.append(f"WEIGHTS lacks the {part}/ directory: {weights}")
    if cfg.data_mode not in DATA_MODES:
        out.append(f"SLIDER_DATA_MODE={cfg.data_mode!r} not in {DATA_MODES}")
    if cfg.data_mode == "custom":
        if not cfg.scene_file:
            out.append("SLIDER_SCENE_FILE is empty for SLIDER_DATA_MODE='custom'.")
        elif not resolve_path(cfg.scene_file).is_file():
            out.append(f"SLIDER_SCENE_FILE not found: {resolve_path(cfg.scene_file)}")
    if cfg.data_mode == "pairs":
        if not cfg.pairs_dir:
            out.append("SLIDER_PAIRS_DIR is empty for SLIDER_DATA_MODE='pairs'.")
        elif not resolve_path(cfg.pairs_dir).is_dir():
            out.append(f"SLIDER_PAIRS_DIR not found: {resolve_path(cfg.pairs_dir)}")
    if not cfg.work_dir:
        out.append("SLIDER_WORK_DIR is empty.")
    w, h = cfg.gen_size
    for label, value in (("width", w), ("height", h)):
        if value < 128 or value > 2048 or value % 16:
            out.append(f"SLIDER_GEN_SIZE {label}={value}: must be 128..2048 and a multiple of 16.")
    if not 1 <= cfg.gen_steps <= 50:
        out.append("SLIDER_GEN_STEPS must be 1..50.")
    if not 0.0 <= cfg.gen_cfg <= 20.0:
        out.append("SLIDER_GEN_CFG must be 0..20.")
    if cfg.rank < 1 or cfg.rank > 128:
        out.append("SLIDER_RANK must be 1..128.")
    if cfg.epochs < 1 or cfg.epochs > 100:
        out.append("SLIDER_EPOCHS must be 1..100.")
    if cfg.lr <= 0 or cfg.text_lr <= 0:
        out.append("SLIDER_LR and SLIDER_TEXT_LR must be positive.")
    if cfg.init <= 0:
        out.append("SLIDER_INIT must be positive.")
    if not cfg.strengths or any(s <= 0 for s in cfg.strengths):
        out.append("SLIDER_STRENGTHS must list positive comma-separated strengths.")
    if not cfg.layers:
        out.append("SLIDER_LAYERS is empty: give at least one block index.")
    if any(idx < 0 or idx > 63 for idx in cfg.layers):
        out.append("SLIDER_LAYERS must hold block indices in 0..63.")
    if cfg.save_every < 0:
        out.append("SLIDER_SAVE_EVERY must be 0 (final only) or a positive step count.")
    if cfg.base_precision not in PRECISIONS:
        out.append(f"SLIDER_BASE_PRECISION={cfg.base_precision!r} not in {PRECISIONS}")
    if not clean_name(cfg.export_name):
        out.append("SLIDER_EXPORT_NAME is empty.")
    if not cfg.export_dir:
        out.append("SLIDER_EXPORT_DIR is empty.")
    if not cfg.out_dir:
        out.append("SLIDER_OUT_DIR is empty.")
    if cfg.export_dtype not in ("fp16", "bf16", "fp32"):
        out.append(f"SLIDER_EXPORT_DTYPE={cfg.export_dtype!r} not in ('fp16', 'bf16', 'fp32')")
    if cfg.preview:
        if not cfg.preview_prompts:
            out.append("SLIDER_PREVIEW_PROMPTS is empty.")
        if not cfg.preview_seeds:
            out.append("SLIDER_PREVIEW_SEEDS must list at least one integer seed.")
        if not cfg.preview_strengths:
            out.append("SLIDER_PREVIEW_STRENGTHS must list at least one model strength.")
        if any(not math.isfinite(s) or abs(s) > 64 for s in cfg.preview_strengths):
            out.append("SLIDER_PREVIEW_STRENGTHS values must be finite and within -64..64.")
        pw, ph = cfg.preview_size
        for label, value in (("width", pw), ("height", ph)):
            if value < 128 or value > 2048 or value % 16:
                out.append(f"SLIDER_PREVIEW_SIZE {label}={value}: must be 128..2048 and a multiple of 16.")
        if not 1 <= cfg.preview_steps <= 100:
            out.append("SLIDER_PREVIEW_STEPS must be 1..100.")
        if not 0.0 <= cfg.preview_cfg <= 20.0:
            out.append("SLIDER_PREVIEW_CFG must be 0..20.")
    return out
