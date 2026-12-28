"""schema 驱动的 `config.py` 生成 + 差异清单 + 生效值。

不变式（DESIGN I2/I3，AUDIT A2/A4/A7/A8）：

- **没改就不写**：字段值等于当前层栈的生效默认值就一个字都不写，让 `use_config` 的层
  生效（默认值只有一份，在 `configs/moss/**`）。
- **写了就生效**：返回的 `diff` 每一条都对应配置里真出现的一行。
- **字典旋钮整份写**：`use_config` 在模块执行完之后才合并，配置里读不到 `TEXT_ENCODE`
  这些名字（写 `{**TEXT_ENCODE, ...}` 会 NameError），所以必须先取层基线再叠用户改动，
  整份写出。这也正是 A2/A7/A8 的修法。
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

from . import fields as field_table
from . import layers, pylit, schema, weights

__all__ = ["build", "diff_lines", "header_lines", "hidden_fields"]

_MISSING = object()
_EPS = 1e-12
_FIELD_CACHE: dict = {}

# 残差流压制插件的搜索路径：先看环境变量，再看本仓库根的 stream_lora/。
SL_HOME = os.environ.get("DANLU_STREAM_LORA", "")


def all_fields() -> dict:
    """`key -> schema.Field`（进程内缓存，字段表是静态的）。"""
    if not _FIELD_CACHE:
        _FIELD_CACHE.update(
            {str(spec["key"]): schema.Field(spec) for spec in field_table.FIELDS}
        )
    return _FIELD_CACHE


# ------------------------------------------------------------------ 小工具


def _present(params: dict, key: str) -> bool:
    """表单里有没有「填过」这一项（空串按没填处理；False / 0 算填过）。"""
    if key not in params:
        return False
    value = params[key]
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def _lookup(field: schema.Field, params: dict, ctx: layers.Ctx):
    """字段当前值：用户填了就用用户的，否则用层栈默认。"""
    if _present(params, field.key):
        return params[field.key]
    if field.key in ("dataset", "source"):
        return _dataset_default(field.key, ctx)
    return schema.field_default(field, ctx)


def _dataset_default(key: str, ctx: layers.Ctx):
    """DATASETS 是个列表，字段只暴露第一条的 source / path。"""
    rows = ctx.get("DATASETS")
    if isinstance(rows, (list, tuple)) and rows and isinstance(rows[0], dict):
        name = "path" if key == "dataset" else "source"
        return rows[0].get(name, "" if key == "dataset" else "folder")
    return "" if key == "dataset" else "folder"


def _field_mode(field: schema.Field) -> str:
    mode = getattr(field, "mode", "") or ""
    if mode in ("lora", "slider", "both"):
        return mode
    return "slider" if field.group in field_table.SLIDER_GROUP_KEYS else "lora"


def _shown(field: schema.Field, params: dict, ctx: layers.Ctx) -> bool:
    """`show_if` 求值 + 炼制模式过滤；缺键/求值失败一律当隐藏（宁可少写一行）。"""
    mode = _field_mode(field)
    if mode != "both":
        want = "slider" if _slider_mode(params) else "lora"
        if mode != want:
            return False
    expr = field.show_if
    by_key = all_fields()
    return _eval(expr, params, ctx, by_key)


def _eval(expr, params: dict, ctx: layers.Ctx, by_key: dict) -> bool:
    if not expr:
        return True
    if not isinstance(expr, dict):
        return False
    if "all" in expr:
        return all(_eval(sub, params, ctx, by_key) for sub in expr["all"] or [])
    if "any" in expr:
        return any(_eval(sub, params, ctx, by_key) for sub in expr["any"] or [])
    key = str(expr.get("key") or "")
    field = by_key.get(key)
    if field is None:
        return False
    other = _lookup(field, params, ctx)
    op = str(expr.get("op") or "eq")
    want = expr.get("value")
    if op == "eq":
        return _text(other) == _text(want)
    if op == "ne":
        return _text(other) != _text(want)
    if op == "in":
        return _text(other) in [_text(x) for x in (want or [])]
    if op == "truthy":
        return pylit.truthy(other)
    if op == "empty":
        return not _text(other)
    return False


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def _norm(field: schema.Field, raw):
    """把表单值归一成「写进配置的形状」；比较与写出都用它。"""
    kind = field.type
    if kind == "int":
        return pylit.as_int(raw, 0)
    if kind == "float":
        return pylit.as_float(raw, 0.0)
    if kind == "bool":
        return pylit.as_bool(raw, False)
    if kind == "csv_int":
        return pylit.as_int_list(raw)
    if kind in ("pair", "betas"):
        return _float_pair(raw, field.fallback or (0.0, 0.0))
    if kind == "size":
        return _size_pair(raw)
    if kind in ("multienum", "tags"):
        return pylit.as_text_list(raw)
    if kind in ("dict", "kv"):
        return pylit.as_dict(raw)
    if kind == "path":
        return pylit.as_text(raw, "")
    return pylit.as_text(raw, "")


def _size_pair(raw, default=(1024, 1024)) -> tuple:
    """"1024,1024" / "1024x1024" / (w, h) -> (w, h)，夹在 64..4096。"""
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        parts = [str(x) for x in raw]
    else:
        text = str(raw or "").strip().lower().replace("x", ",")
        parts = [x.strip() for x in text.split(",") if x.strip()]
    if len(parts) != 2:
        return default
    try:
        w, h = int(float(parts[0])), int(float(parts[1]))
    except (TypeError, ValueError):
        return default
    return (max(64, min(4096, w)), max(64, min(4096, h)))


def _area_of(raw, default=(1024, 1024)) -> tuple:
    """面板目标尺寸（面积数字 / "w,h" / [w, h]）-> (面积, 宽, 高)。"""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        area = int(raw)
        if area <= 0:
            w, h = default
            return w * h, w, h
        area = max(64 * 64, min(4096 * 4096, area))
        for w in range(min(4096, int(area ** 0.5)), 63, -1):
            if area % w == 0 and area // w <= 4096:
                return area, w, area // w
        w = max(64, min(4096, int(round(area ** 0.5))))
        h = max(64, min(4096, int(round(area / w))))
        return area, w, h
    w, h = _size_pair(raw, default)
    return w * h, w, h


def _float_pair(raw, default=(0.0, 0.0)) -> tuple:
    """`"0.9,0.95"` / `[0.9, 0.95]` -> (0.9, 0.95)。"""
    if isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        parts = [x for x in str(raw or "").replace("，", ",").split(",") if x.strip()]
    try:
        values = tuple(float(x) for x in parts[:2])
    except (TypeError, ValueError):
        return tuple(default)
    return values if len(values) == 2 else tuple(default)


def _same(a, b) -> bool:
    """松散相等：数字容差、序列按元组比、字典按键比；None 与 bool 严格区分。"""
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= max(_EPS, abs(float(b)) * 1e-9)
    if isinstance(a, dict) or isinstance(b, dict):
        left = pylit.as_dict(a)
        right = pylit.as_dict(b)
        if set(left) != set(right):
            return False
        return all(_same(left[k], right[k]) for k in left)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        left, right = list(a or []), list(b or [])
        return len(left) == len(right) and all(_same(x, y) for x, y in zip(left, right))
    return _text(a) == _text(b)


def _mapped(field: schema.Field, value):
    """`value_map`：表单值 -> 写出值；映射到 None 表示「这一项不写」。"""
    if not field.value_map:
        return value
    key = _text(value)
    if key in field.value_map:
        return field.value_map[key]
    return value


# ------------------------------------------------------------------ 生成


class _Builder:
    """一次 `build()` 的状态：层栈、已写出的旋钮、差异条目。"""

    def __init__(self, params: dict, tag: str, out_root: Path, explicit=None):
        self.params = dict(params or {})
        self.tag = str(tag or "")
        self.out_root = Path(out_root)
        self.by_key = all_fields()
        # explicit=None：按键存在与否判「用户改过」（脚本/测试用）；
        # explicit=set(...)：只认这些键是显式改动，其余一律按层默认处理（/api/train
        # 传完整表单时必须带，否则 schema 默认会盖掉层默认，如 fp16Fix='none'）。
        self.explicit_keys = explicit
        memo = self.params.get("memory")
        self.algo = pylit.as_text(self.params.get("algo"), "lora")
        self.precision = pylit.as_text(self.params.get("precision"), "bf16")
        self.variant = pylit.as_text(self.params.get("variant"), "base")
        self.memory = pylit.as_text(memo, "")
        self.stack = layers.stack_for(self.algo, self.memory, self.precision, self.variant)
        self.ctx = layers.fold(self.stack)
        self.lines: list[str] = []
        self.diff: list[dict] = []
        self.written: dict = {}
        self.emitted: set[str] = set()

    # -- 取值 -----------------------------------------------------------

    def value(self, key: str):
        field = self.by_key.get(key)
        if field is None:
            return None
        return _lookup(field, self.params, self.ctx)

    def shown(self, field: schema.Field) -> bool:
        return _shown(field, self.params, self.ctx)

    def base_of(self, field: schema.Field):
        """层栈里的生效默认值（比较基准）。"""
        return schema.field_default(field, self.ctx)

    def explicit(self, field: schema.Field) -> bool:
        return self.touched(field.key)

    def touched(self, key: str) -> bool:
        """这个键是不是用户显式改过的。"""
        if self.explicit_keys is None:
            return _present(self.params, key)
        return key in self.explicit_keys

    def untouched(self, field: schema.Field, value) -> bool:
        """这个值是不是「用户没动、层/schema 自己会管」——是就不写。

        always 白名单不受影响；explicit=None（脚本/队列旧条目）时，等于
        schema 默认的值也算没动，防止 schema 默认盖掉层默认（fp16Fix 等）。
        """
        if field.always:
            return False
        if self.explicit_keys is not None:
            return field.key not in self.explicit_keys
        if not _present(self.params, field.key):
            return True
        raw_default = field.spec.get("default", field.spec.get("fallback"))
        return _same(value, _mapped(field, _norm(field, raw_default)))

    # -- 记录 -----------------------------------------------------------

    def note(self, field, knob: str, value, origin: str, line_idx: int | None = None) -> None:
        self.diff.append({
            "field": field.key if field is not None else "",
            "label": field.label if field is not None else knob,
            "knob": knob,
            "value": pylit.native(value),
            "source": self.ctx.source(knob) if knob else "panel",
            "origin": origin,
            "line_idx": line_idx,
        })

    def emit(self, line: str, field, knob: str, value, origin: str) -> None:
        self.lines.append(line)
        self.written[knob] = value
        self.note(field, knob, value, origin, line_idx=len(self.lines) - 1)


def _resolve_comfy_bundle(params: dict) -> dict:
    """comfy 形态：三个文件都从底模那个文件夹解析（表单不再单独填 clip / VAE）。"""
    if pylit.as_text(params.get("weightMode"), "pipeline") != "comfy":
        return params
    root = pylit.as_text(params.get("weights"), "")
    if not root:
        return params
    parts = weights.comfy_parts(root)
    if not parts["transformer"]:
        return params
    out = dict(params)
    out["weights"] = parts["transformer"]
    out["textEncoder"] = parts["text_encoder"]
    out["vaeFile"] = parts["vae"]
    return out


def _slider_mode(params: dict) -> bool:
    return _text(params.get("trainMode")) == "slider"


def _slider_render(field: schema.Field, value) -> str:
    kind = field.type
    if kind == "int":
        return pylit.py_int(value)
    if kind == "float":
        return pylit.py_num(value)
    if kind == "bool":
        return pylit.py_bool(value)
    if kind == "path":
        return pylit.py_path(value)
    if kind == "csv_int":
        return pylit.py_tuple(value)
    return pylit.py_str(value)


def _build_slider(params: dict, tag: str, out_root: Path, explicit=None) -> dict:
    """滑块炼制的 config.py：自包含的 WEIGHTS + SLIDER_* 赋值，不叠 LoRA 层栈。"""
    b = _Builder(params, tag, out_root, explicit)
    lines = [
        '"""丹炉面板 · 滑块炼制 · 由 scripts/train/slider.py 驱动，勿手改。"""',
        "",
    ]
    diff: list[dict] = []
    effective: dict = {"trainMode": "slider"}
    weights_field = b.by_key["weights"]
    weights_val = _text(b.value("weights"))
    lines.append(f"WEIGHTS = {pylit.py_str(weights_val)}")
    effective["WEIGHTS"] = weights_val
    diff.append({
        "field": "weights", "label": weights_field.label, "knob": "WEIGHTS",
        "value": weights_val, "source": "slider", "origin": "always", "line": len(lines),
    })

    export_dir_val = _text(b.value("sliderExportDir")).strip()
    given = _clean_export_name(_text(b.value("sliderExportName")))
    base_name = given or "MOSS_Image_Base_Slider"
    unique = _unique_export_name(_export_dir_path(export_dir_val), base_name) if export_dir_val else base_name
    if unique != given:
        b.params["sliderExportName"] = unique

    work_dir_val = _text(b.value("sliderWorkDir")).strip().replace("\\", "/").rstrip("/") or "datasets/slider"
    data_mode_val = _text(b.value("sliderDataMode")).strip() or "custom"
    for spec in field_table.SLIDER_FIELDS:
        field = b.by_key[spec["key"]]
        if not field.knob:
            continue
        if field.knob == "SLIDER_PREVIEW_PROMPTS" and field.key in b.params:
            raw = b.params.get(field.key)
        else:
            raw = b.value(field.key)
        if field.knob == "SLIDER_SCENE_FILE" and data_mode_val == "custom" and not _text(raw).strip():
            raw = f"{work_dir_val}/sample_pairs.json"
        value = _mapped(field, _norm(field, raw))
        origin = "explicit"
        if field.knob == "SLIDER_OUT_DIR":
            value = Path(out_root).as_posix()
            origin = "always"
        elif field.knob == "SLIDER_RUN_NAME":
            value = str(tag or "")
            origin = "always"
        elif field.knob == "SLIDER_EXPORT_NAME":
            value = _clean_export_name(unique)
            origin = "explicit" if value == given else "auto"
        elif explicit is not None and field.key not in explicit:
            origin = "always"
        elif explicit is None and not _present(b.params, field.key):
            origin = "always"
        line = f"{field.knob} = {_slider_render(field, value)}"
        lines.append(line)
        effective[field.knob] = value
        diff.append({
            "field": field.key,
            "label": field.label,
            "knob": field.knob,
            "value": pylit.native(value),
            "source": "slider",
            "origin": origin,
            "line": len(lines),
        })
    unknown = sorted(
        k for k in b.params
        if k not in b.by_key and not str(k).startswith("_")
        and k not in ("deep", "gpu", "params")
    )
    return {
        "text": "\n".join(lines),
        "diff": diff,
        "effective": effective,
        "stack": [],
        "unknown": unknown,
    }


def build(params: dict, tag: str, out_root: Path, explicit=None) -> dict:
    """生成 `config.py` 文本 + 差异清单 + 生效值。

    `explicit`：用户显式改动的 key 集合。None 时按「键存在」判（脚本/测试）；
    HTTP 入口必须传（/api/train 收完整表单，不传会把 schema 默认当成用户改动）。
    """
    if _slider_mode(params):
        return _build_slider(params, tag, out_root, explicit)
    params = _resolve_comfy_bundle(params)
    b = _Builder(params, tag, out_root, explicit)
    if _avoid_export_collision(b) and b.explicit_keys is not None:
        b.explicit_keys = set(b.explicit_keys) | {"exportName"}
    for field in [schema.Field(spec) for spec in field_table.FIELDS]:
        writer = field.writer()
        if writer == "tail":
            continue  # OUTPUT_DIR / RUN_NAME 统一在文件末尾写
        slot = _slot(field)
        if slot in b.emitted:
            continue
        if not b.shown(field) and writer not in ("sample_every", "validate_every"):
            continue
        b.emitted.add(slot)
        _EMIT[writer](b, field)

    _schedule_clamp(b)
    _tail(b)
    header = header_lines(b.stack)
    text = "\n".join(header + b.lines)
    # 行号两段式：diff 只存 b.lines 下标，渲染时加 header 偏移（换栈头行数会变）。
    # line_idx 为空的条目（特例模板）按 knob 名回查行，保证每条 diff 都能对到行。
    offset = len(header)
    for item in b.diff:
        idx = item.pop("line_idx", None)
        if idx is None:
            idx = _line_of(b, item.get("knob") or "")
        item["line"] = offset + idx + 1 if idx is not None else None
    unknown = sorted(
        k for k in b.params
        if k not in b.by_key and not str(k).startswith("_")
        and k not in ("deep", "gpu", "params")
    )
    return {
        "text": text,
        "diff": b.diff,
        "effective": {k: pylit.native(v) for k, v in b.ctx.merged(b.written).items()},
        "stack": list(b.stack),
        "unknown": unknown,
    }


def _line_of(b: _Builder, knob: str) -> int | None:
    """按旋钮名回查行下标（特例模板没走 emit 时的兜底）。"""
    prefix = f"{knob} = "
    for idx, line in enumerate(b.lines):
        if line.startswith(prefix):
            return idx
    return None


def _slot(field: schema.Field) -> str:
    """同一次生成的合并单位；多键控件各自独占一个 slot。"""
    kind = field.type
    if field.writer() in ("multi", "manual", "sl") or kind == "kv" and not field.knob:
        return f"field:{field.key}"
    return field.slot()


def header_lines(stack: list[str]) -> list[str]:
    """配置头：`use_config` 层栈（绝对路径，不受调用方 cwd 影响）。"""
    out = [
        '"""丹炉面板生成：由 scripts/train/moss.py 驱动，勿手改。"""',
        "",
        "from kohakuengine import use_config",
        "",
    ]
    for entry in stack:
        out.append(f"use_config({pylit.py_path(layers.layer_path(entry))})")
    out.append("")
    return out


# ------------------------------------------------------------- 各生成模板


def _emit_panel(b: _Builder, field: schema.Field) -> None:
    """纯面板字段不写配置。"""
    return


def _emit_knob(b: _Builder, field: schema.Field) -> None:
    raw = b.value(field.key)
    if raw is None:
        return  # None = 没设（如 METRICS_EVERY 留空 = 跟随 LOG_EVERY），不写
    value = _mapped(field, _norm(field, raw))
    if value is None:
        return
    if isinstance(value, str) and not value.strip() and not field.always:
        return
    if field.knob == "EXPORT_FORMATS" and b.algo == "full":
        # 全量微调只能导 merged / diffusers；用户没动就落层默认，动了就过滤
        items = list(value) if isinstance(value, (list, tuple)) else []
        value = tuple(x for x in items if x in ("merged", "diffusers")) or ("merged",)
    base = b.base_of(field)
    changed = not _same(value, base)
    # 用户没碰过的键一律落层默认（I2）。explicit=None（脚本/队列旧条目）时，
    # 「值等于 schema 默认」也算没碰 —— 队列条目存的是完整表单，分不出显式与否，
    # 而 schema 默认盖掉层默认（fp16Fix='none' 盖掉 precision_fp16 的 online）是回归。
    if b.untouched(field, value):
        return
    if not (changed or field.always):
        return
    line = f"{field.knob} = {_render(field, value)}"
    b.emit(line, field, field.knob, value, "explicit" if changed else "always")


def _render(field: schema.Field, value) -> str:
    """按字段类型渲染成 Python 字面量。"""
    kind = field.type
    if kind == "path":
        return pylit.py_path(value)
    if kind == "int":
        return pylit.py_int(value)
    if kind == "float":
        return pylit.py_num(value)
    if kind == "bool":
        return pylit.py_bool(value)
    if kind == "csv_int":
        return pylit.py_tuple(value)
    if kind in ("pair", "betas"):
        return pylit.py_tuple(value)
    if kind == "multienum":
        return pylit.py_tuple(value)  # 配置里是 tuple（('comfy', 'lycoris')）
    if kind in ("dict", "kv"):
        return pylit.py_dict(pylit.as_dict(value))
    return pylit.py_str(value)


def _emit_dict(b: _Builder, field: schema.Field) -> None:
    """字典旋钮：层基线 + 用户改动键，整份写（A2/A7/A8）。"""
    siblings = [
        f for f in (schema.Field(spec) for spec in field_table.FIELDS)
        if f.knob == field.knob and f.dict_key and _slot(f) == _slot(field)
    ]
    base = b.ctx.dict_for(field.knob)
    delta: dict = {}
    anchor = None
    for sib in siblings:
        if not b.shown(sib) or not b.explicit(sib):
            continue
        value = _mapped(sib, _norm(sib, b.value(sib.key)))
        if value is None:
            continue
        if field.knob == "SCHEDULE" and sib.dict_key == "warmup":
            value = _clamp_warmup(b, value)
        # 层基线里有这个键：等于基线就不写（让层生效）。
        # 基线里没有：默认值来自 schema（如 MEMORY_OVERRIDES.optim_state='auto'），
        # 等于字段默认也不写 —— 写出去可能根本不是训练器认的值（auto 不是合法档位）。
        dflt = sib.spec.get("default", sib.spec.get("fallback"))
        if str(sib.dict_key) in base:
            if _same(value, base.get(sib.dict_key)):
                continue
        elif _same(value, _mapped(sib, _norm(sib, dflt))):
            continue
        delta[str(sib.dict_key)] = value
        if anchor is None:
            anchor = sib
    if not delta:
        return
    merged = dict(base)
    merged.update(delta)
    b.emit(f"{field.knob} = {pylit.py_dict(merged)}", anchor or field,
           field.knob, merged, "explicit")


def _clamp_warmup(b: _Builder, warmup) -> int:
    steps = max(1, pylit.as_int(b.value("steps"), 1))
    return max(0, min(pylit.as_int(warmup, 0), steps - 1))


def _schedule_clamp(b: _Builder) -> None:
    """日程预热必须小于 STEPS，否则训练器判「日程永远出不了预热」。

    层基线（base_lora 的 warmup=100）配上小 STEPS 就会撞上；这里显式写一份夹住的值，
    差异视图标 `clamp` 让人知道面板动过手。
    """
    sched = b.written.get("SCHEDULE")
    if sched is None:
        sched = b.ctx.dict_for("SCHEDULE")
    if not isinstance(sched, dict) or "warmup" not in sched:
        return
    steps = max(1, pylit.as_int(b.value("steps"), 1))
    warmup = pylit.as_int(sched.get("warmup"), 0)
    if warmup < steps:
        return
    fixed = dict(sched)
    fixed["warmup"] = max(0, steps - 1)
    if "SCHEDULE" in b.written:
        # 已经写过一行：替换那一行，保持 diff 与实际行一致
        for idx, line in enumerate(b.lines):
            if line.startswith("SCHEDULE = "):
                b.lines[idx] = f"SCHEDULE = {pylit.py_dict(fixed)}"
                break
    else:
        b.lines.append(f"SCHEDULE = {pylit.py_dict(fixed)}")
    b.written["SCHEDULE"] = fixed
    b.note(None, "SCHEDULE", fixed, "clamp")


def _emit_datasets(b: _Builder, field: schema.Field) -> None:
    """DATASETS 是必写项：一条 `{source, path}`，其余键用数据源自己的默认。"""
    source = pylit.as_text(b.value("source"), "folder")
    path = pylit.as_text(b.value("dataset"), "")
    value = [{"source": source, "path": Path(path).as_posix() if path else ""}]
    line = f"DATASETS = [{pylit.py_dict(value[0])}]"
    b.lines.append(line)
    b.written["DATASETS"] = value
    b.note(b.by_key["dataset"], "DATASETS", value, "always")


def _emit_area(b: _Builder, field: schema.Field) -> None:
    """TARGET_AREA 只收面积；把宽高记进注释，历史回填时按注释还原。"""
    area, w, h = _area_of(b.value("targetSize"))
    base = pylit.as_int(b.ctx.get("TARGET_AREA"), 1024 * 1024)
    changed = area != base
    if not (changed or field.always):
        return
    comment = f"  # panel {w}x{h}" if (w, h) != (1024, 1024) else ""
    b.lines.append(f"TARGET_AREA = {area}{comment}")
    b.written["TARGET_AREA"] = area
    b.note(field, "TARGET_AREA", area, "explicit" if changed else "always")


def _emit_sample_size(b: _Builder, field: schema.Field) -> None:
    """SAMPLE_SIZE 是 (高, 宽)：面板按宽×高填，这里翻一次（竖横图才不会整个对调）。"""
    w = pylit.as_int(b.value("sampleW"), 1024)
    h = pylit.as_int(b.value("sampleH"), 1024)
    w = max(64, min(2048, w))
    h = max(64, min(2048, h))
    b.lines.append(f"SAMPLE_SIZE = ({h}, {w})")
    b.written["SAMPLE_SIZE"] = (h, w)
    b.note(field, "SAMPLE_SIZE", (h, w), "always")


def _emit_sample_every(b: _Builder, field: schema.Field) -> None:
    """填 0 就是关掉采样；开关关掉时强制写 0（不能把 0 提成 1，那会变成每步出图）。"""
    on = pylit.as_bool(b.value("sampleOn"), True)
    raw = pylit.as_int(b.value("sampleEvery"), 0)
    value = max(0, raw) if on else 0
    base = pylit.as_int(b.base_of(field), 0)
    explicit_off = _present(b.params, "sampleOn") and not on
    if not (explicit_off or value != base):
        return
    b.emit(f"SAMPLE_EVERY = {value}", field, "SAMPLE_EVERY", value, "explicit")


def _emit_step_release(b: _Builder, field: schema.Field) -> None:
    """STEP_RELEASE: none / empty_cache, or a positive integer step period."""
    if b.explicit_keys is not None and not b.explicit(field):
        return
    text = _text(b.value(field.key)).lower()
    value = int(text) if text.isdigit() else (text or "none")
    base = b.ctx.get("STEP_RELEASE", "none")
    if _same(value, base):
        return
    b.emit(
        f"STEP_RELEASE = {pylit.py_scalar(value)}",
        field, "STEP_RELEASE", value, "explicit",
    )


def _emit_model_path(b: _Builder, field: schema.Field) -> None:
    """`TEXT_ENCODER` / `VAE`：只有 comfy 形态才写（A1/B2）。

    两种形态的规矩：

    - `pipeline`：**不写**。留空时训练器走 `<WEIGHTS>/text_encoder`、`<WEIGHTS>/vae`，
      那两个目录就在完整目录里，写出来反而是多余的一行（还挡住自动下钻 base/sft）。
    - `comfy`：**必写**。`WEIGHTS` 指到单个文件，相对路径
      不存在；用户没填时用探测到的同级目录顶上（差异里标 `auto`，让人一眼看出是面板
      推断的），推断不出就宁可留空 —— 由 `checks` 报 error 拦住点火。comfy 形态下
      三个文件都由 `_resolve_comfy_bundle` 从底模文件夹解析出来。
    """
    mode = pylit.as_text(b.value("weightMode"), "pipeline")
    if mode != "comfy":
        return
    raw = pylit.as_text(b.value(field.key), "")
    origin = "explicit"
    if not raw:
        raw = _suggest_component(b, field)
        origin = "auto"
    if not raw:
        return
    value = Path(raw).as_posix()
    b.emit(f"{field.knob} = {pylit.py_path(value)}", field, field.knob, value, origin)


def _suggest_component(b: _Builder, field: schema.Field) -> str:
    """按权重路径推断同级组件目录（与前端「探测」按钮同一实现）。"""
    root = pylit.as_text(b.value("weights"), "")
    if not root:
        return ""
    name = "text_encoder" if field.knob == "TEXT_ENCODER" else "vae"
    got = weights.sibling_parts(Path(root))
    return str(got.get(name) or "")


def _emit_metrics_every(b: _Builder, field: schema.Field) -> None:
    """`METRICS_EVERY`：0 / 空 = 跟随 `LOG_EVERY`，**不写这一行**（B3）。

    训练器只接受 `None`（= 用 LOG_EVERY）或 `int > 0`；面板上「留空」表达的是前者，
    把它渲染成 `METRICS_EVERY = 0` 会让 `knobs.validate` 直接拒绝整份配置。
    """
    if not _present(b.params, field.key):
        return
    value = pylit.as_int(b.value(field.key), 0)
    if value <= 0:
        return
    base = b.base_of(field)
    changed = not _same(value, base)
    if not changed:
        return
    b.emit(f"{field.knob} = {value}", field, field.knob, value, "explicit")


def _emit_validate_every(b: _Builder, field: schema.Field) -> None:
    """VALIDATE_EVERY 必写：0 就是关（层默认也是 0，写出来才能回填）。"""
    on = pylit.as_bool(b.value("valOn"), False)
    raw = pylit.as_int(b.value("validateEvery"), 0)
    value = max(0, raw) if on else 0
    b.lines.append(f"VALIDATE_EVERY = {value}")
    b.written["VALIDATE_EVERY"] = value
    b.note(field, "VALIDATE_EVERY", value, "explicit" if value else "always")


def _emit_validation(b: _Builder, field: schema.Field) -> None:
    """VALIDATION：验证集走和训练集同一套数据集格式（AUDIT A6：结构要能选）。"""
    on = pylit.as_bool(b.value("valOn"), False)
    every = pylit.as_int(b.value("validateEvery"), 0)
    path = pylit.as_text(b.value("valDataset"), "")
    if not (on and every > 0 and path):
        return
    source = pylit.as_text(b.value("valSource"), "folder")
    value = {
        "datasets": [{"source": source, "path": Path(path).as_posix()}],
        "batches": max(1, pylit.as_int(b.value("valBatches"), 4)),
        "sigmas": (0.25, 0.5, 0.75),
        "seed": pylit.as_int(b.value("valSeed"), 0),
    }
    b.lines.append(f"VALIDATION = {pylit.py_dict(value)}")
    b.written["VALIDATION"] = value
    b.note(field, "VALIDATION", value, "explicit")


def _emit_prompts(b: _Builder, field: schema.Field) -> None:
    """空行分隔多张图；单个换行属于同一条描述，压成空格。"""
    raw = _lookup(b.by_key["samplePrompt"], b.params, b.ctx)
    if isinstance(raw, (list, tuple)):
        prompts = [str(x).strip() for x in raw if str(x).strip()]
    else:
        prompts = _split_prompts(raw)
    base = b.ctx.get("SAMPLE_PROMPTS")
    base_list = [str(x) for x in base] if isinstance(base, (list, tuple)) else []
    if not prompts:
        prompts = base_list
    if not prompts:
        return
    if _same(prompts, base_list) and not _present(b.params, "samplePrompt"):
        return
    line = "SAMPLE_PROMPTS = " + pylit.py_list(prompts)
    b.emit(line, field, "SAMPLE_PROMPTS", prompts, "explicit")


def _split_prompts(raw) -> list[str]:
    text = str(raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    out = []
    for block in text.split("\n\n"):
        one = " ".join(line.strip() for line in block.split("\n") if line.strip())
        if one:
            out.append(one)
    return out


def _emit_multi(b: _Builder, field: schema.Field) -> None:
    """一个 KV 控件承载 2-3 个旋钮：逐键比较、逐键写出。"""
    allowed = field_table.MULTI_FIELDS.get(field.key, ())
    raw = pylit.as_dict(_lookup(field, b.params, b.ctx))
    for knob in allowed:
        if knob not in raw:
            continue
        value = _coerce(knob, raw[knob])
        if value is None:
            continue
        base = b.ctx.get(knob)
        if _same(value, base):
            continue
        b.lines.append(f"{knob} = {pylit.py_scalar(value)}")
        b.written[knob] = value
        b.note(field, knob, value, "explicit")


_EMIT_MANUAL = _emit_multi


def _emit_sl(b: _Builder, field: schema.Field) -> None:
    """残差流压制：开关打开时整块写出（关掉时连 import 都不出现）。"""
    mode = pylit.as_text(b.value("streamLora"), "off")
    if mode not in ("on", "off"):
        mode = "off"
    if mode != "on":
        return
    raw = pylit.as_dict(_lookup(field, b.params, b.ctx))
    values = {}
    for knob in field_table.SL_KEYS:
        # 脚本不声明这 10 个旋钮，默认值取自 fields.SL_DEFAULTS（插件档位）
        fallback = b.ctx.get(knob, field_table.SL_DEFAULTS.get(knob))
        if knob in raw:
            values[knob] = _coerce(knob, raw[knob])
        elif fallback is not None:
            values[knob] = fallback
    b.lines.append("")
    b.lines.append("# ---- 残差流压制（write 项）：面板「运行与工程 · 残差流压制」那一栏 ----")
    if "STREAM_LORA" not in b.written:
        b.lines.append(f"STREAM_LORA = {pylit.py_str(mode)}")
        b.written["STREAM_LORA"] = mode
    for knob in field_table.SL_KEYS:
        if knob in values and values[knob] is not None:
            b.lines.append(f"{knob} = {pylit.py_scalar(values[knob])}")
            b.written[knob] = values[knob]
            b.note(field, knob, values[knob], "explicit")
    b.note(field, "STREAM_LORA", mode, "explicit")
    steps = max(1, pylit.as_int(b.value("steps"), 1))
    b.lines += [
        "",
        "def _danlu_stream_lora():",
        "    import sys",
        f"    for _p in ({pylit.py_str(SL_HOME)}, {pylit.py_path(layers.REPO)}):",
        "        if _p and _p not in sys.path:",
        "            sys.path.insert(0, _p)",
        "    import stream_lora",
        "    stream_lora.install_panel(",
        "        mode=STREAM_LORA, weight=SL_WEIGHT, target=SL_TARGET,",
        "        speed=SL_SPEED, stride=SL_STRIDE, probe=SL_PROBE,",
        "        rms=SL_RMS, rms_target=SL_RMS_TARGET, skip=SL_SKIP,",
        f"        qmc=SL_QMC, ema=SL_EMA, total_steps={steps},",
        "    )",
        "",
        "",
        "_danlu_stream_lora()",
        "del _danlu_stream_lora",
    ]


def _coerce(knob: str, value):
    """KV 里的松散值 -> 旋钮声明的类型；空串按「不设置」处理。"""
    kind = field_table.KV_KNOBS.get(knob, "str")
    if kind == "dict":
        return pylit.as_dict(value) or None
    if kind == "int":
        return pylit.as_int(value, 0)
    if kind == "float":
        return pylit.as_float(value, 0.0)
    if kind == "path":
        text = pylit.as_text(value, "")
        return Path(text).as_posix() if text else None
    if kind == "bool_or_text":
        text = _text(value).lower()
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
        return pylit.as_text(value, "") or None
    if kind == "int_or_none":
        return None if not _text(value) or _text(value).lower() in ("none", "auto") \
            else pylit.as_int(value, 0)
    if kind == "bool_or_none":
        text = _text(value).lower()
        if text in ("", "none", "auto", "null"):
            return None
        return text in ("true", "1", "yes", "on")
    if kind == "str_or_none":
        text = pylit.as_text(value, "")
        return None if not text or text.lower() in ("none", "auto", "null") else text
    return pylit.as_text(value, "") or None


_EMIT = {
    "panel": _emit_panel,
    "knob": _emit_knob,
    "dict": _emit_dict,
    "datasets": _emit_datasets,
    "area": _emit_area,
    "sample_size": _emit_sample_size,
    "sample_every": _emit_sample_every,
    "step_release": _emit_step_release,
    "validate_every": _emit_validate_every,
    "validation": _emit_validation,
    "prompts": _emit_prompts,
    "multi": _emit_multi,
    "manual": _emit_multi,
    "sl": _emit_sl,
    "tail": _emit_panel,
    "model_path": _emit_model_path,
    "metrics_every": _emit_metrics_every,
}


# ------------------------------------------------------------------ 文件尾


def _tail(b: _Builder) -> None:
    """尾巴：输出目录 + run 名 + 导出名（必写，回填才读得回来）。

    与正文共用 emit 通道（同一行集合），行号才对得上。
    """
    b.lines.append("")
    out_dir = Path(b.out_root).as_posix()
    b.emit(f"OUTPUT_DIR = {pylit.py_str(out_dir)}", b.by_key["outDir"], "OUTPUT_DIR", out_dir, "always")

    name = b.tag or _default_tag(b)
    b.emit(f"RUN_NAME = {pylit.py_str(name)}", b.by_key["runName"], "RUN_NAME", name, "always")

    # A knob already written by its own field (value differs from the layer stack)
    # must not be written twice: two assignments mean the later one silently wins.
    export_dir = pylit.as_text(b.value("exportDir"), "").strip()
    if export_dir and "EXPORT_DIR" not in b.written:
        export_dir = Path(export_dir).as_posix()
        b.emit(f"EXPORT_DIR = {pylit.py_str(export_dir)}", b.by_key["exportDir"], "EXPORT_DIR", export_dir, "explicit")
    export_name = _clean_export_name(pylit.as_text(b.value("exportName"), ""))
    if export_name and "EXPORT_NAME" not in b.written:
        b.emit(f"EXPORT_NAME = {pylit.py_str(export_name)}", b.by_key["exportName"], "EXPORT_NAME", export_name, "explicit")


def _default_tag(b: _Builder) -> str:
    return time.strftime("%Y%m%d-%H%M%S") + f"-{b.algo}-web"


_EXPORT_NAME_MAX = 64


def _clean_export_name(raw) -> str:
    """导出文件名：挡掉 Windows 非法字符与结尾空格/点，限长 64。"""
    text = re.sub(r'[\\/:*?"<>|]+', "-", str(raw or "").strip())
    return text.strip(" .-")[:_EXPORT_NAME_MAX]


def _export_dir_path(raw: str) -> Path:
    root = Path(raw)
    return root if root.is_absolute() else Path(layers.REPO) / root


def _export_target_taken(root: Path, name: str) -> bool:
    target = root / name
    try:
        if not target.exists():
            return False
        if not target.is_dir():
            return True
        return any(target.iterdir())
    except OSError:
        return True


def _unique_export_name(root: Path, name: str) -> str:
    if not _export_target_taken(root, name):
        return name
    n = 2
    while True:
        suffix = f"_{n}"
        base = name[: max(1, _EXPORT_NAME_MAX - len(suffix))].rstrip(" .-")
        candidate = f"{base}{suffix}"
        if not _export_target_taken(root, candidate):
            return candidate
        n += 1


def _avoid_export_collision(b: _Builder) -> bool:
    """Reusing a taken export prefix gets _2, _3, ... instead of overwriting a folder."""
    export_dir = pylit.as_text(b.value("exportDir"), "").strip()
    if not export_dir:
        return False
    given = _clean_export_name(pylit.as_text(b.value("exportName"), ""))
    effective = given or b.tag or _default_tag(b)
    unique = _unique_export_name(_export_dir_path(export_dir), effective)
    if unique == effective:
        return False
    b.params["exportName"] = unique
    return True


def diff_lines(diff: list[dict]) -> list[str]:
    """差异清单 -> 人读的一行一条（预览的「仅差异」视图直接用）。"""
    out = []
    for item in diff or []:
        knob = item.get("knob") or item.get("field") or ""
        out.append(f"{item.get('field') or '-'}  {knob} = {item.get('value')!r}")
    return out


# ------------------------------------------------------- 隐藏字段（suppressed）


def hidden_fields(params: dict) -> list[dict]:
    """`changes` 里带着、但当前 `show_if` 不成立的字段。

    `checks` 只对可见字段报 error（DESIGN §5）：用户切了算法之后，上一个算法专用的
    字段还留在 `changes` 里，它的校验结果必须整条挪进 `suppressed`，否则会出现
    「前端一片绿、点火被拒」。
    """
    b = _Builder(params, "", Path("."))
    out: list[dict] = []
    for key in params or {}:
        name = str(key)
        if name.startswith("_"):
            continue
        field = b.by_key.get(name)
        if field is None or b.shown(field):
            continue
        out.append({
            "field": field.key,
            "label": field.label,
            "reason": _hidden_reason(field, b),
        })
    return out


def _hidden_reason(field: schema.Field, b: _Builder) -> str:
    return _expr_reason(field.show_if, b) or "当前选项下这一项不生效"


def _expr_reason(expr, b: _Builder) -> str:
    """`show_if` 不成立的原因，用中文说清「哪一项现在是什么值」。"""
    if not isinstance(expr, dict):
        return ""
    if "all" in expr or "any" in expr:
        subs = expr.get("all") or expr.get("any") or []
        parts = [p for p in (_expr_reason(sub, b) for sub in subs) if p]
        return ("，且" if "all" in expr else " 或 ").join(parts)
    field = b.by_key.get(str(expr.get("key") or ""))
    if field is None:
        return ""
    actual = _text(_lookup(field, b.params, b.ctx)) or "（空）"
    op = str(expr.get("op") or "eq")
    want = expr.get("value")
    if op == "in":
        wants = " / ".join(_text(x) for x in (want or []))
        return f"「{field.label}」现在是 {actual}，只有 {wants} 才生效"
    if op == "eq":
        return f"「{field.label}」现在是 {actual}，要等于 {_text(want)} 才生效"
    if op == "ne":
        return f"「{field.label}」现在是 {actual}，要不等于 {_text(want)} 才生效"
    if op == "truthy":
        return f"「{field.label}」现在是 {actual}，要打开才生效"
    if op == "empty":
        return f"「{field.label}」现在是 {actual}，要留空才生效"
    return ""
