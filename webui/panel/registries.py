"""下拉选项的唯一来源：kohakumoss 注册表 -> 磁盘缓存 -> 静态清单。

三级来历（响应里随 `origin` 告诉前端，页面据此标注「选项来自缓存/内置清单」）：

1. `registry`：导入训练器自己的注册表（`OPTIMIZERS`/`LOSSES`/…）。这是唯一真相，
   但导入会拉起 torch，冷启约 9 秒，所以只在后台线程里做，绝不阻塞首个请求。
2. `cache`：上次成功导出的结果，落在 `webui/.schema_cache.json`。
3. `static`：内置清单（= 本文件 STATIC，导不进来时用它，至少面板能开）。

面板自己不再手写第二份下拉（AUDIT A9/A14）。
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

__all__ = ["CACHE_FILE", "origin", "options", "table", "warm", "warm_async"]

HERE = Path(__file__).resolve().parent
WEBUI = HERE.parent
CACHE_FILE = WEBUI / ".schema_cache.json"
CACHE_VERSION = 1

# 注册表导不进来时的兜底：与 src/kohakumoss/** 里的注册表逐项对齐。
STATIC: dict[str, tuple[str, ...]] = {
    "algo": (
        "lora", "locon", "loha", "lokr", "oft", "boft",
        "glora", "ia3", "dylora", "tlora", "full",
    ),
    "optimizer": (
        "adamw", "adamw16", "adamw8bit", "adamw8bit_kernel", "muon", "prodigy",
        "schedule_free",
    ),
    # masked_mse 需要逐 token 的 loss mask，训练器必拒，面板不提供。
    "loss": ("mse", "huber", "l1"),
    "weighting": ("none", "eps", "x0"),
    "timestep": ("moss", "logit_normal", "uniform"),
    "variant": ("base", "sft"),
    "export": ("comfy", "lycoris", "merged", "diffusers"),
    "source": ("folder", "kohya", "jsonl", "parquet", "webdataset", "moss_shard"),
    "resolution": ("resize", "bucket", "shifted_square", "square_crop"),
    "batching": ("tokens", "tokens_ffd", "count"),
    "overlong": ("drop", "drop_tokens", "truncate_text"),
    "crop": ("center", "random"),
    "background": ("white", "black", "gray"),
    "resample": ("lanczos", "bicubic", "bilinear", "box"),
    "caption": ("tags", "nl", "mix", "json"),
    "parallel": ("none", "ddp", "fsdp", "pipeline", "threaded"),
    "logger": ("console", "board", "wandb"),
    "tune": ("table", "off"),
    "schedule": ("constant", "cosine", "polynomial", "power", "step"),
    "fp8_recipe": ("tensor", "row", "block"),
    "base_precision": ("compute", "int8", "fp8", "fp8_compute", "mxfp8", "quant"),
    "precision": ("bf16", "fp16", "auto"),
    "memory": (
        # 只列文档里那几个「人手选」的档位。memory/profiles.py 的 PROFILES 有两百多项
        # （plan 字段的组合展开），全铺进下拉没法用；`manual` 打开细旋钮自己排。
        "auto", "speed", "balanced", "low", "minimal",
        "ckpt-resident", "ckpt-stream2-actoff-optcpu-gradoff",
        "ckpt-stream4-actoff-optstream-gradoff", "manual",
    ),
    "optim_state": ("auto", "gpu", "stream", "cpu"),
    "rounding": ("nearest", "stochastic", "kahan"),
    "dtype": ("auto", "bf16", "fp16", "fp32"),
    "quant": ("compute", "int8", "fp8", "fp8_compute", "mxfp8"),
    "adapter_mode": ("bypass", "merge"),
    "wd_rules": ("moss", "none", "all"),
    "compile": ("off", "block", "model"),
    "fp16_fix": ("none", "online", "fp32_residual"),
    "token_budget": ("estimate", "render", "exact"),
    "upscale": ("never", "to_area"),
    "te_memory": ("auto", "resident", "offload", "stream", "cpu"),
    "vae_memory": ("resident", "offload", "stream", "auto", "cpu"),
    "data_rescan": ("auto", "all", "never"),
    "stream_lora": ("off", "on"),
    "sl_speed": ("fast", "mid", "slow"),
    "sl_rms": ("off", "watch", "on"),
    "sl_skip": ("block0", "all", "ffn"),
    "sl_qmc": ("on", "off"),
    # 内部用（不进 /api/schema.registries）：`fused_step=True` 的显存档位
    "_memory_fused": ("low", "minimal"),
}

_LOCK = threading.Lock()
_STATE: dict = {"values": {}, "origin": "static", "tried": False, "at": 0.0}


def _names(registry) -> tuple[str, ...]:
    """注册表 -> 名字元组；`names()` / dict / 序列三种形状都认。"""
    getter = getattr(registry, "names", None)
    if callable(getter):
        return tuple(str(x) for x in getter())
    if isinstance(registry, dict):
        return tuple(str(x) for x in registry)
    return tuple(str(x) for x in registry)


def _collect() -> dict:
    """真去导入训练器的注册表；任何一个导不进来就整批回落静态清单。"""
    from kohakumoss.diffusion.objective import LOSSES, WEIGHTINGS
    from kohakumoss.diffusion.timestep import TIMESTEPS
    from kohakumoss.logging import LOGGERS
    from kohakumoss.memory.profiles import PROFILES
    from kohakumoss.training.checks.outputs import EXPORTS
    from kohakumoss.training.knobs import ALGOS, CHOICES
    from kohakumoss.training.layouts import LAYOUTS
    from kohakumoss.training.optim.optimizers.factory import INTERNAL, OPTIMIZERS
    from kohakumoss.types.arch import PRESETS
    from kohakumoss_data.loader.decode import BACKGROUNDS, RESAMPLE
    from kohakumoss_data.registry import CAPTIONS
    from kohakumoss_data.resolution import BATCHINGS, OVERLONG, PLANNERS
    from kohakumoss_data.sources import SOURCES
    from kohakumoss_kernels import optim as kernel_optim
    from kohakumoss_kernels.tuning.tuner import MODES as TUNE_MODES

    values = {
        "algo": tuple(ALGOS),
        "optimizer": tuple(n for n in _names(OPTIMIZERS) if n not in INTERNAL),
        "loss": tuple(x for x in _names(LOSSES) if x != "masked_mse"),
        "weighting": _names(WEIGHTINGS),
        "timestep": _names(TIMESTEPS),
        "variant": tuple(PRESETS),
        "export": _names(EXPORTS),
        "source": _names(SOURCES),
        "resolution": _names(PLANNERS),
        "batching": tuple(BATCHINGS),
        "overlong": tuple(OVERLONG),
        "crop": ("center", "random"),
        "background": tuple(BACKGROUNDS),
        "resample": tuple(RESAMPLE),
        "caption": _names(CAPTIONS),
        "parallel": _names(LAYOUTS),
        "logger": _names(LOGGERS),
        "tune": tuple(TUNE_MODES),
        "schedule": _schedules(),
        "fp8_recipe": _fp8_recipes(),
        "base_precision": STATIC["base_precision"],
        "precision": STATIC["precision"],
        # 只留真实存在的档位（auto / manual 是面板侧的名字，不在 PROFILES 里）
        "memory": tuple(n for n in STATIC["memory"] if n in PROFILES or n in ("auto", "manual")),
        "optim_state": STATIC["optim_state"],
        "rounding": tuple(kernel_optim.MODES),
        "dtype": STATIC["dtype"],
        "quant": STATIC["quant"],
        "adapter_mode": tuple(CHOICES["ADAPTER_MODE"]),
        "wd_rules": tuple(CHOICES["WD_RULES"]),
        "compile": tuple(CHOICES["COMPILE"]),
        "fp16_fix": tuple(CHOICES["FP16_FIX"]),
        "token_budget": STATIC["token_budget"],
        "upscale": STATIC["upscale"],
        "te_memory": STATIC["te_memory"],
        "vae_memory": STATIC["vae_memory"],
        "data_rescan": STATIC["data_rescan"],
        "stream_lora": tuple(CHOICES["STREAM_LORA"]),
        "sl_speed": tuple(CHOICES["SL_SPEED"]),
        "sl_rms": tuple(CHOICES["SL_RMS"]),
        "sl_skip": tuple(CHOICES["SL_SKIP"]),
        "sl_qmc": tuple(CHOICES["SL_QMC"]),
        # 显存档位里 fused_step=True 的那些（muon 不能配；checks.py 用）
        "_memory_fused": tuple(
            name for name, plan in PROFILES.items() if plan.get("fused_step")
        ),
    }
    return {k: tuple(dict.fromkeys(v)) for k, v in values.items() if v}


def _schedules() -> tuple[str, ...]:
    from anyschedule.base import registered_schedulers

    return tuple(registered_schedulers)


def _fp8_recipes() -> tuple[str, ...]:
    from kohakumoss.memory.profiles import FP8_RECIPES

    return _names(FP8_RECIPES)


_HIDDEN_OPTIMIZERS = frozenset(("cpu_adamw", "host_state_adamw", "master_adamw"))


def _load_cache() -> dict:
    try:
        raw = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("version") != CACHE_VERSION:
        return {}
    values = raw.get("values")
    if not isinstance(values, dict):
        return {}
    out = {k: tuple(str(x) for x in v) for k, v in values.items() if isinstance(v, list) and v}
    if "optimizer" in out:
        out["optimizer"] = tuple(x for x in out["optimizer"] if x not in _HIDDEN_OPTIMIZERS)
    return out


def _save_cache(values: dict) -> None:
    payload = {
        "version": CACHE_VERSION,
        "savedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "values": {k: list(v) for k, v in values.items()},
    }
    try:
        CACHE_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass  # 缓存写不下不影响功能，下次再试


def warm(force: bool = False) -> dict:
    """同步把选项备好（只在真的要 registry 的路径上调，别放请求热路径）。"""
    with _LOCK:
        if _STATE["values"] and not force:
            return _STATE["values"]
        if _STATE["tried"] and not force:
            return _STATE["values"]
        _STATE["tried"] = True
        try:
            values = _collect()
        except Exception:  # noqa: BLE001 - 训练器导入失败要用清单顶上，不能抛给页面
            cached = _load_cache()
            values = cached or {}
            _STATE["origin"] = "cache" if cached else "static"
        else:
            _STATE["origin"] = "registry"
            _save_cache(values)
        _STATE["values"] = values
        _STATE["at"] = time.time()
        return values


def warm_async() -> None:
    """后台预热：首个请求立刻有静态清单可用，几秒后换成注册表。"""
    threading.Thread(target=warm, name="panel-registry-warm", daemon=True).start()


def origin() -> str:
    """`registry` / `cache` / `static`，随 /api/schema 返回给前端标注。"""
    return str(_STATE["origin"])


def table() -> dict:
    """全部选项；注册表没到位时用静态清单补齐缺的键。下划线开头的键是内部表，不外发。"""
    values = _STATE["values"]
    out = {}
    for name, fallback in STATIC.items():
        if name.startswith("_"):
            continue
        got = values.get(name)
        out[name] = list(got) if got else list(fallback)
    for name, got in values.items():
        if name not in out and got and not name.startswith("_"):
            out[name] = list(got)
    return out


def options(name: str) -> list[str]:
    """单个注册表的选项；名字不认识时给空列表（schema 自检会把它当错）。"""
    got = _STATE["values"].get(name)
    if got:
        return list(got)
    return list(STATIC.get(name, ()))
