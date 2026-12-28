"""训练快照 -> 表单参数（替掉 server.run_to_params）。

schema 驱动：字段声明里怎么写出去的，这里就怎么读回来。额外返回 `_explicit`
（该 run 的 config.py 里真出现过赋值的旋钮 -> 字段键），前端据此区分「这个 run 里
用户显式填过」与「跟随默认」，差异条才不会把整份配置都说成改动。
"""

from __future__ import annotations

import ast
import re

from . import fields as field_table
from . import pylit, schema, weights

__all__ = ["config_to_params", "explicit_keys"]

_ASSIGN = re.compile(r"^([A-Z_][A-Z0-9_]*)\s*=", re.M)
_AREA_NOTE = re.compile(r"TARGET_AREA = \d+\s+# panel (\d+)x(\d+)")


def explicit_keys(raw_py: str) -> list[str]:
    """config.py 里显式赋过值的旋钮 -> 对应的面板字段键。"""
    knobs = {m.group(1) for m in _ASSIGN.finditer(raw_py or "")}
    out: list[str] = []
    for spec in field_table.FIELDS:
        field = schema.Field(spec)
        if not field.knob or field.knob not in knobs:
            continue
        if field.writer() in ("tail", "multi"):
            continue
        out.append(field.key)
    for key, carried in field_table.MULTI_FIELDS.items():
        if any(knob in knobs for knob in carried):
            out.append(key)
    if "STREAM_LORA" in knobs:
        out.append("streamLora")
        out.append("slKnobs")
    return list(dict.fromkeys(out))


def _literal_assignments(raw_py: str) -> dict:
    """config.py 里的顶层字面量赋值（滑块配置是自包含的普通赋值）。"""
    out: dict = {}
    try:
        tree = ast.parse(raw_py or "")
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            try:
                out[target.id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
    return out


def _slider_params(cfg: dict, raw_py: str, assigned: dict) -> dict:
    """滑块 run 的快照/config.py -> 面板参数（带 trainMode='slider'）。"""
    values: dict = {}
    if isinstance(cfg.get("SLIDER_CONFIG"), dict):
        values.update(cfg["SLIDER_CONFIG"])
    values.update(assigned)
    params: dict = {"trainMode": "slider"}
    raw_weights = cfg.get("WEIGHTS", values.get("WEIGHTS"))
    if raw_weights:
        params["weights"] = pylit.as_text(raw_weights, "")
        params["weightMode"] = "pipeline"
    explicit: list[str] = []
    for spec in field_table.SLIDER_FIELDS:
        field = schema.Field(spec)
        if not field.knob or field.knob not in values:
            continue
        if field.knob == "SLIDER_RUN_NAME":
            continue
        params[field.key] = _format(field, values[field.knob])
        if field.knob in assigned:
            explicit.append(field.key)
    if "weights" in params:
        explicit.append("weights")
    params["_explicit"] = explicit
    return params


def config_to_params(cfg: dict, raw_py: str = "") -> dict:
    """把训练快照（大写旋钮）反推成面板参数。"""
    cfg = cfg if isinstance(cfg, dict) else {}
    assigned = _literal_assignments(raw_py)
    if (
        str(cfg.get("TRAIN_MODE") or "").strip() == "slider"
        or isinstance(cfg.get("SLIDER_CONFIG"), dict)
        or "SLIDER_DATA_MODE" in assigned
        or "scripts/train/slider.py" in (raw_py or "")
    ):
        return _slider_params(cfg, raw_py, assigned)
    params: dict = {}
    for spec in field_table.FIELDS:
        field = schema.Field(spec)
        value = _read(field, cfg, raw_py)
        if value is not None:
            params[field.key] = value
    # 形态由权重路径本身判定（面板上那个二选一不写进配置）
    raw_weights = pylit.as_text(cfg.get("WEIGHTS"), "")
    if raw_weights:
        mode = weights.probe(raw_weights)["mode"]
        if mode not in ("pipeline", "comfy"):
            mode = _infer_weight_mode(raw_weights)
        params["weightMode"] = mode
    params["_explicit"] = explicit_keys(raw_py)
    return params


def _infer_weight_mode(weights_path: str) -> str:
    """Missing weights path: a single .safetensors is comfy, anything else is pipeline."""
    if str(weights_path).lower().endswith(".safetensors"):
        return "comfy"
    return "pipeline"


def _read(field: schema.Field, cfg: dict, raw_py: str):
    """单个字段的反推；读不到返回 None（前端保留默认）。"""
    key = field.key
    if key == "weightMode":
        return None  # 由 WEIGHTS 判定
    if key == "dataset":
        return _first_dataset(cfg, "path")
    if key == "source":
        return _first_dataset(cfg, "source", "folder")
    if key == "targetSize":
        return _target_size(cfg, raw_py)
    if key in ("sampleW", "sampleH"):
        return _sample_size(cfg, key)
    if key == "sampleOn":
        return (pylit.as_int(cfg.get("SAMPLE_EVERY"), 0) > 0
                or bool(cfg.get("SAMPLE_AT_ZERO") or cfg.get("SAMPLE_AT_START")))
    if key == "sampleAtZero":
        return bool(cfg.get("SAMPLE_AT_ZERO") or cfg.get("SAMPLE_AT_START"))
    if key == "sampleEvery":
        return pylit.as_int(cfg.get("SAMPLE_EVERY"), 0)
    if key == "samplePrompt":
        prompts = cfg.get("SAMPLE_PROMPTS") or []
        if isinstance(prompts, str):
            return prompts
        return "\n\n".join(str(x) for x in prompts)
    if key == "valOn":
        return pylit.as_int(cfg.get("VALIDATE_EVERY"), 0) > 0
    if key == "validateEvery":
        return pylit.as_int(cfg.get("VALIDATE_EVERY"), 0)
    if key in ("valDataset", "valSource", "valBatches", "valSeed"):
        return _validation(cfg, key)
    if key in field_table.MULTI_FIELDS:
        carried = field_table.MULTI_FIELDS[key]
        got = {knob: cfg[knob] for knob in carried if knob in cfg and cfg[knob] is not None}
        return got or None
    if field.writer() == "sl":
        got = {knob: cfg[knob] for knob in field_table.SL_KEYS if knob in cfg}
        return got or None
    if not field.knob:
        return None
    if field.dict_key:
        holder = cfg.get(field.knob)
        if not isinstance(holder, dict) or field.dict_key not in holder:
            return None
        return _inverse(field, holder[field.dict_key])
    if field.knob not in cfg:
        return None
    value = cfg.get(field.knob)
    if value is None:
        return None
    return _format(field, value)


def _inverse(field: schema.Field, value):
    """`value_map` 反查：写出的值还原成表单选项（None 也算一个选项）。"""
    if field.value_map:
        for form, written in field.value_map.items():
            if written is None:
                if value is None:
                    return form
            elif isinstance(written, bool):
                if isinstance(value, bool) and value is written:
                    return form
            elif written == value:
                return form
    return _format(field, value)


def _format(field: schema.Field, value):
    """配置里的值 -> 表单里的形状（字符串/数字/列表）。"""
    kind = field.type
    if kind == "bool":
        return pylit.as_bool(value, False)
    if kind == "int":
        return pylit.as_int(value, 0)
    if kind == "float":
        return pylit.as_float(value, 0.0)
    if kind == "csv_int":
        return ",".join(str(x) for x in pylit.as_int_list(value))
    if kind in ("pair", "betas"):
        if isinstance(value, (list, tuple)):
            return ",".join(f"{float(x):g}" for x in value)
        return str(value)
    if kind == "size":
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return f"{int(value[0])},{int(value[1])}"
        return str(value)
    if kind in ("multienum", "tags"):
        return list(pylit.as_text_list(value))
    if kind in ("dict", "kv"):
        return pylit.native(value)
    return pylit.as_text(value, "")


def _first_dataset(cfg: dict, name: str, default=None):
    rows = cfg.get("DATASETS")
    if isinstance(rows, (list, tuple)) and rows and isinstance(rows[0], dict):
        got = rows[0].get(name)
        return got if got is not None else default
    return None


def _validation(cfg: dict, key: str):
    block = cfg.get("VALIDATION")
    if not isinstance(block, dict) or not block:
        return None
    if key == "valDataset":
        rows = block.get("datasets") or []
        if rows and isinstance(rows[0], dict):
            return str(rows[0].get("path", ""))
        return None
    if key == "valSource":
        rows = block.get("datasets") or []
        if rows and isinstance(rows[0], dict):
            return str(rows[0].get("source", "folder"))
        return None
    if key == "valBatches":
        return pylit.as_int(block.get("batches"), 4)
    return pylit.as_int(block.get("seed"), 0)


def _target_size(cfg: dict, raw_py: str):
    """面积 + 注释还原宽高；没注释时找精确因数对，找不到就返回原面积。"""
    match = _AREA_NOTE.search(raw_py or "")
    if match:
        return f"{match.group(1)},{match.group(2)}"
    area = pylit.as_int(cfg.get("TARGET_AREA"), 1024 * 1024)
    area = max(64 * 64, min(4096 * 4096, area))
    for w in range(min(4096, int(area ** 0.5)), 63, -1):
        if area % w == 0 and area // w <= 4096:
            return f"{w},{area // w}"
    return int(area)


def _sample_size(cfg: dict, key: str):
    """配置里是 (高, 宽)，面板按宽×高。"""
    value = cfg.get("SAMPLE_SIZE")
    try:
        h, w = int(value[0]), int(value[1])
    except (TypeError, ValueError, IndexError):
        return 1024
    return w if key == "sampleW" else h
