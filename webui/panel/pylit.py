"""config.py 的字面量渲染与反向归一化。

只负责「值 -> 源码文本」和「请求里的松散值 -> 干净的值」，不懂任何旋钮语义；
语义在 fields.py / config_builder.py 里。纯标准库。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

__all__ = [
    "as_bool",
    "as_dict",
    "as_float",
    "as_int",
    "as_int_list",
    "as_text",
    "as_text_list",
    "native",
    "py_bool",
    "py_dict",
    "py_int",
    "py_list",
    "py_num",
    "py_path",
    "py_scalar",
    "py_seq",
    "py_str",
    "py_tuple",
    "render",
    "truthy",
]

_TRUE = ("1", "true", "yes", "on", "是")
_FALSE = ("0", "false", "no", "off", "否", "")


def truthy(value) -> bool:
    """把表单里的松散真假值归一成 bool。空值按 default 处理，交给调用方。"""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in _TRUE


def as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in _FALSE:
        return False
    if text in _TRUE:
        return True
    return default


def as_int(value, default: int = 0) -> int:
    if value is None or value == "":
        return int(default)
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def as_float(value, default: float = 0.0) -> float:
    if value is None or value == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def as_text(value, default: str = "") -> str:
    if value is None:
        return default
    text = str(value)
    return text if text.strip() else default


def as_int_list(value, default: tuple = ()) -> tuple:
    """`"0, 1"` / `[0, 1]` / `(0, 1)` 都归一成 int 元组。"""
    if value is None or value == "":
        return tuple(default)
    if isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = str(value).replace("，", ",").replace(" ", ",").split(",")
    out = []
    for part in parts:
        text = str(part).strip()
        if not text:
            continue
        try:
            out.append(int(float(text)))
        except (TypeError, ValueError):
            continue
    return tuple(out)


def as_text_list(value, default: tuple = ()) -> tuple:
    """多值文本：列表原样，字符串按换行/逗号切。"""
    if value is None or value == "":
        return tuple(default)
    if isinstance(value, (list, tuple)):
        items = [str(x).strip() for x in value]
    else:
        items = [x.strip() for x in str(value).replace("，", ",").split(",")]
    return tuple(x for x in items if x)


def _dict_literal(text: str) -> dict | None:
    for parse in (json.loads, ast.literal_eval):
        try:
            value = parse(text)
        except (TypeError, ValueError, SyntaxError):
            continue
        if isinstance(value, dict):
            return value
    return None


def as_dict(value) -> dict:
    """KV 控件的值：dict 原样（去掉空键），JSON/Python 字典字面量与 `k=v` 文本也认。"""
    if isinstance(value, dict):
        return {str(k).strip(): v for k, v in value.items() if str(k).strip()}
    if isinstance(value, (list, tuple)):
        out = {}
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                out[str(item[0]).strip()] = item[1]
        return {k: v for k, v in out.items() if k}
    text = str(value or "").strip()
    if text.startswith("{") and text.endswith("}"):
        parsed = _dict_literal(text)
        if parsed is not None:
            return {str(k).strip(): v for k, v in parsed.items() if str(k).strip()}
    out = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, _, raw = line.partition("=")
        key = key.strip()
        if key:
            out[key] = raw.strip()
    return out


# ------------------------------------------------------------------ 值 -> 源码


def py_str(value) -> str:
    """Python 字符串字面量；repr 负责转义引号、反斜杠、换行。"""
    return repr(str(value))


def py_path(value) -> str:
    """配置里的路径一律正斜杠：反斜杠在字面量里要二次转义，写错看不出来。"""
    text = str(value or "").strip()
    if not text:
        return "''"
    return py_str(Path(text).as_posix())


def py_num(value) -> str:
    """浮点写成带小数点的形式，`1` 不会被写成 int（旋钮声明是 float）。"""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "0.0"
    if f != f or f in (float("inf"), float("-inf")):
        return "0.0"
    if f == int(f) and abs(f) < 1e16:
        return f"{int(f)}.0"
    return repr(f)


def py_int(value) -> str:
    return str(as_int(value, 0))


def py_bool(value) -> str:
    return "True" if truthy(value) else "False"


def py_scalar(value) -> str:
    """按 Python 类型挑渲染方式；bool 必须先判（它是 int 的子类）。"""
    if isinstance(value, bool):
        return py_bool(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return py_num(value)
    if isinstance(value, (list, tuple)):
        return py_seq(value)
    if isinstance(value, dict):
        return py_dict(value)
    return py_str(value)


def _py_key(key) -> str:
    """字典键一律渲染成字符串字面量（旋钮里的键都是 str）。"""
    return py_str(key)


def py_seq(values, braces: str = "()") -> str:
    items = list(values) if not isinstance(values, str) else [values]
    body = ", ".join(py_scalar(v) for v in items)
    if braces == "()" and len(items) == 1:
        body += ","
    return f"{braces[0]}{body}{braces[1]}"


def py_tuple(values) -> str:
    return py_seq(values, "()")


def py_list(values) -> str:
    return py_seq(values, "[]")


def py_dict(mapping) -> str:
    """字典字面量：保持插入顺序（层基线在前、用户改动在后，便于肉眼比对）。"""
    if not isinstance(mapping, dict) or not mapping:
        return "{}"
    body = ", ".join(f"{_py_key(k)}: {py_scalar(v)}" for k, v in mapping.items())
    return "{" + body + "}"


def render(kind: str, value) -> str:
    """按字段类型渲染；未知类型退回标量渲染。"""
    if kind == "path":
        return py_path(value)
    if kind == "str":
        return py_str("" if value is None else value)
    if kind == "int":
        return py_int(value)
    if kind == "float":
        return py_num(value)
    if kind == "bool":
        return py_bool(value)
    if kind == "tuple" or kind == "csv_int":
        return py_tuple(as_int_list(value))
    if kind == "list" or kind == "multienum":
        return py_list(as_text_list(value))
    if kind == "dict" or kind == "kv":
        return py_dict(as_dict(value))
    return py_scalar(value)


# ------------------------------------------------------- 值 -> JSON（响应里用）


def native(value):
    """把元组/集合/Path 转成 json.dumps 能直接吃的形状。"""
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [native(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
