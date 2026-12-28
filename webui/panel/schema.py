"""`/api/schema` 的构建：把 `fields.py` 的声明 + `layers.py` 的层默认值 + `registries.py`
的选项拼成前端唯一真相，并做一次字段自检。

`build_schema()` 结果缓存在进程内（`SCHEMA_HASH` 变了才会重算）；`defaults_for()` 按当前
层栈给每个字段的生效默认值，前端切 algo/memory/precision 时只重取它，不重取整份 schema。
"""

from __future__ import annotations

import ast
import hashlib
import json

from . import fields as field_table
from . import layers, pylit, registries, weights

__all__ = [
    "SCHEMA_VERSION",
    "build_schema",
    "defaults_for",
    "field_default",
    "recommended",
    "self_check",
]

SCHEMA_VERSION = "4.1.0"
_BASE_STACK = ["configs/moss/_base/base_lora.py", "configs/moss/precision/precision_bf16.py"]
_CACHE: dict = {"schema": None, "hash": ""}

# 显存小于这一档时给「本机推荐」。按实测：8 GB 卡用 auto 会被 planner 挑到 16 GB 档，
# 加载底模那一刻 OOM（AUDIT A3/A12 的现网症状）。
_RECOMMEND_BELOW_GB = 10.0
_RECOMMEND_SIX_GB = 7.0


class Field:
    """一条字段声明 + 由层表算出来的默认值 / 选项（只读视图）。"""

    __slots__ = (
        "key", "knob", "group", "label", "type", "dict_key", "fallback", "show_if",
        "always", "advanced", "ui_hidden", "required", "choices", "reg", "value_map", "write",
        "help", "tip", "min", "max", "step", "unit", "pick", "spec", "mode",
        "choice_labels",
    )

    def __init__(self, spec: dict):
        self.spec = spec
        self.key = str(spec["key"])
        self.knob = str(spec.get("knob") or "")
        self.group = str(spec["group"])
        self.label = str(spec["label"])
        self.type = str(spec.get("type") or "text")
        self.dict_key = spec.get("dict_key")
        self.fallback = spec.get("fallback")
        self.show_if = spec.get("show_if")
        self.always = bool(spec.get("always"))
        self.advanced = bool(spec.get("advanced"))
        self.ui_hidden = bool(spec.get("ui_hidden"))
        self.required = bool(spec.get("required"))
        self.choices = list(spec.get("choices") or [])
        self.reg = spec.get("reg")
        self.value_map = dict(spec.get("value_map") or {})
        self.write = str(spec.get("write") or "")
        self.help = str(spec.get("help") or "")
        self.tip = str(spec.get("tip") or "")
        self.min = spec.get("min")
        self.max = spec.get("max")
        self.step = spec.get("step")
        self.unit = str(spec.get("unit") or "")
        # 多个字段共享一个序列旋钮时（SAMPLE_SIZE = (高, 宽)），这个字段取第几位
        self.pick = spec.get("pick")
        self.mode = str(
            spec.get("mode")
            or ("slider" if self.group in field_table.SLIDER_GROUP_KEYS else "lora")
        )
        self.choice_labels = dict(spec.get("choice_labels") or {})

    # -- 值访问 ---------------------------------------------------------

    def slot(self) -> str:
        """同一次生成的合并单位：同一个字典旋钮的所有键共用一个 slot。"""
        return f"dict:{self.knob}" if self.dict_key else f"knob:{self.knob}"

    def writer(self) -> str:
        """生成模板名；缺省按「有没有 knob / type」推断。"""
        if self.write:
            return self.write
        if self.dict_key:
            return "dict"
        if not self.knob:
            return "panel"
        return "knob"

    def value_key(self) -> str:
        """在某个 knob 的字典里读写时用的键名。"""
        return str(self.dict_key) if self.dict_key else self.knob

    def options(self) -> list[str]:
        """下拉选项：静态 choices 优先，否则从注册表取。"""
        if self.choices:
            return list(self.choices)
        if self.reg:
            return registries.options(str(self.reg))
        return []

    def to_json(self, ctx: layers.Ctx) -> dict:
        out = {
            "key": self.key,
            "knob": self.knob,
            "group": self.group,
            "label": self.label,
            "type": self.type,
            "always": self.always,
            "advanced": self.advanced,
            "required": self.required,
            "writer": self.writer(),
            "default": field_default(self, ctx),
            "layer_defaults": layer_defaults(self),
            "source": ctx.source(self.knob) if self.knob else "panel",
            "help": self.help,
        }
        if self.dict_key:
            out["dict_key"] = self.dict_key
            out["dict_base"] = _dict_base(self)
        options = self.options()
        if options:
            out["choices"] = options
            out["origin"] = registries.origin()
        if self.ui_hidden:
            out["ui_hidden"] = True
        if self.choice_labels:
            out["choice_labels"] = dict(self.choice_labels)
        if self.reg:
            out["reg"] = self.reg
        if self.show_if:
            out["show_if"] = self.show_if
        if self.value_map:
            out["value_map"] = self.value_map
        if self.tip:
            out["tip"] = self.tip
        for name in ("min", "max", "step", "unit"):
            value = getattr(self, name)
            if value is not None and value != "":
                out[name] = value
        return out


def layer_defaults(field: Field) -> dict:
    """这个字段被哪些层改写过（`{层: 值}`），前端据此显示「默认 1e-4（algo_lora）」。"""
    if not field.knob:
        return {}
    out = {}
    for entry, values in layers.LAYER_VALUES.items():
        if field.knob not in values:
            continue
        value = values[field.knob]
        if field.dict_key:
            if not isinstance(value, dict) or field.dict_key not in value:
                continue
            out[entry] = pylit.native(value[field.dict_key])
        else:
            out[entry] = pylit.native(value)
    if not out:
        knob_default = layers.SCRIPT_DEFAULTS.get(field.knob)
        if field.dict_key:
            if isinstance(knob_default, dict) and field.dict_key in knob_default:
                out["script"] = pylit.native(knob_default[field.dict_key])
        elif knob_default is not None:
            out["script"] = pylit.native(knob_default)
    return out


def _dict_base(field: Field) -> dict:
    """字典旋钮在各层的整份基线（A2/A7/A8：写的时候是 `{**基线, **改动}`）。"""
    out = {}
    for entry, values in layers.LAYER_VALUES.items():
        value = values.get(field.knob)
        if isinstance(value, dict):
            out[entry] = pylit.native(value)
    return out


def field_default(field: Field, ctx: layers.Ctx):
    """字段在 `ctx` 这个层栈下的生效默认值。

    复合字段（DATASETS / VALIDATION / TARGET_AREA / SAMPLE_SIZE / SAMPLE_PROMPTS）
    的旋钮值不是标量，得按各自的形状摊开，否则前端会拿到一整个 list/dict 当默认值。
    """
    if not field.knob:
        return pylit.native(field.fallback if field.fallback is not None else _panel_fallback(field))
    if field.dict_key:
        base = ctx.dict_for(field.knob)
        if field.dict_key in base:
            return pylit.native(base[field.dict_key])
        return pylit.native(field.fallback)
    if field.pick is not None:
        value = ctx.get(field.knob)
        if isinstance(value, (list, tuple)):
            try:
                return pylit.native(value[int(field.pick)])
            except IndexError:
                pass
        return pylit.native(field.fallback)
    writer = field.writer()
    if writer == "datasets":
        row = _first_row(ctx.get("DATASETS"))
        return pylit.native(row.get("path" if field.key == "dataset" else "source")
                            or field.fallback)
    if writer == "validation":
        return pylit.native(field.fallback)
    if writer == "area":
        area = pylit.as_int(ctx.get("TARGET_AREA"), pylit.as_int(field.fallback, 1024 * 1024))
        side = int(round(max(64 * 64, area) ** 0.5))
        return f"{side},{side}"
    if writer == "prompts":
        rows = ctx.get("SAMPLE_PROMPTS")
        return "\n\n".join(str(x) for x in rows) if isinstance(rows, (list, tuple)) else ""
    if writer in ("multi", "sl"):
        return {}
    if ctx.has(field.knob):
        return pylit.native(ctx.get(field.knob))
    return pylit.native(field.fallback)


def _first_row(rows) -> dict:
    if isinstance(rows, (list, tuple)) and rows and isinstance(rows[0], dict):
        return rows[0]
    return {}


def _panel_fallback(field: Field):
    """纯面板字段（没有 knob）的默认值：多数是 bool 开关。"""
    if field.type == "bool":
        return True
    return field.fallback


def _fields() -> list[Field]:
    return [Field(spec) for spec in field_table.FIELDS]


def _schema_hash(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]


def build_schema(
    force: bool = False,
    env: dict | None = None,
    algo: str = "lora",
    memory: str = "",
    precision: str = "bf16",
    variant: str = "base",
) -> dict:
    """整份 schema（字段默认值按当前层栈解析）。

    缓存只存**纯函数部分**（版本 + 字段声明 + 选项 + `schema_hash`）；层栈相关的默认值
    与 `recommended` 每次请求现算 —— 后者依赖实测显存，冻在缓存里会让「开机时没拿到显卡」
    变成永久的 `recommended: null`（DESIGN §2）。

    `env` 从 server 传进来：`{"vram_mb": …, "ram_gb": …}`（也认 `vram_gb`）。
    """
    payload = _structural(force)
    rec = recommended(env)
    # 显存档没人指定时，用本机推荐值去叠层栈：否则默认按 base 的 balanced 走，
    # 8 GB 卡上面的 TARGET_AREA / MAX_TOKENS / TEXT_ENCODE 全是 24 GB 档的值。
    pick = memory
    if not pick and rec and rec.get("only_if_untouched"):
        pick = str(rec.get("memory") or "")
    ctx = _ctx_for(algo, pick, precision, variant)
    fields = [_field_json(field, ctx) for field in _fields()]
    digest = payload["schema_hash"]
    out = dict(payload)
    out["fields"] = fields
    out["schema_hash"] = digest
    out["stack"] = list(ctx.stack)
    out["algo"] = algo
    out["memory"] = pick
    out["precision"] = precision
    out["variant"] = variant
    out["recommended"] = rec
    out["comfy_root"] = weights.COMFY_ROOT.as_posix()
    return out


def _ctx_for(algo: str, memory: str, precision: str, variant: str) -> layers.Ctx:
    """四个选择 -> 层栈 -> 生效值；非法枚举抛 `ValueError`（server 回 400）。"""
    algos = registries.options("algo")
    if algos and algo not in algos:
        raise ValueError(f"algo={algo!r} 不在 {algos}")
    if precision not in ("bf16", "fp16", "auto"):
        raise ValueError(f"precision={precision!r} 只能是 bf16 / fp16 / auto")
    if variant not in ("base", "sft"):
        raise ValueError(f"variant={variant!r} 只能是 base / sft")
    return layers.fold(layers.stack_for(algo, memory, precision, variant))


def _field_json(field: Field, ctx: layers.Ctx) -> dict:
    """单字段的响应形状：默认值按 `ctx`（当前层栈）解析。"""
    item = field.to_json(ctx)
    is_slider = field.mode == "slider"
    item["mode"] = field.mode
    base_if = item.get("show_if")
    if field.mode == "slider":
        gate = {"key": "trainMode", "op": "eq", "value": "slider"}
    elif field.mode == "lora":
        gate = {"key": "trainMode", "op": "ne", "value": "slider"}
    else:
        gate = None
    if gate is not None:
        item["show_if"] = {"all": [base_if, gate]} if isinstance(base_if, dict) else gate
    if field.knob:
        item["default_from"] = "slider" if is_slider else ctx.source(field.knob)
        item["overridden_by"] = [] if is_slider else _overridden_by(field, ctx)
        if is_slider:
            item["source"] = "slider"
    else:
        item["default_from"] = "schema"
        item["overridden_by"] = []
    if field.dict_key:
        # 字典旋钮：给出**栈上最终基线**（写的时候就是 `{**base, **delta}`，A2/A7/A8）
        item["dict_base"] = pylit.native(ctx.dict_for(field.knob))
        item["dict_base_from"] = ctx.source(field.knob)
    return item


def _overridden_by(field: Field, ctx: layers.Ctx) -> list[str]:
    """当前栈里先设置过、又被后面的层盖掉的层（只用于展示，不参与生成）。"""
    if not field.knob:
        return []
    seen = [
        entry for entry in ctx.stack
        if field.knob in layers.LAYER_VALUES.get(layers.layer_key(entry), {})
    ]
    return seen[:-1]


def recommended(env: dict | None) -> dict | None:
    """本机显存不够时给的显存档推荐；拿不到读数就不给（宁可不推，不乱推）。

    两档：< 7 GB 用官方 6 GB 档，< 10 GB 用 8 GB 档（minimal）。两档都自带
    VAE / 文本编码器的放置方式和 token 上限，不是只改 MEMORY_PROFILE —— 只改
    一个键会让 8 GB 卡挂着 24 GB 档的 TARGET_AREA / MAX_TOKENS / TEXT_ENCODE。
    """
    env = env or {}
    gb = 0.0
    try:
        gb = float(env.get("vram_gb") or 0) or float(env.get("vram_mb") or 0) / 1024
    except (TypeError, ValueError):
        gb = 0.0
    if gb <= 0 or gb >= _RECOMMEND_BELOW_GB:
        return None
    if gb < _RECOMMEND_SIX_GB:
        return {
            "memory": "ckpt-stream2-actoff-optcpu-gradoff",
            "applies_to": "memory",
            "only_if_untouched": True,
            "reason": (
                f"本机显存 {gb:.1f} GB：6 GB 档（vram_6g）——两块常驻流式块、激活与"
                "梯度 offload、AdamW 状态放主机，MAX_TOKENS 4352，latent/text 全走离线缓存"
                "（训练时 VAE 与文本编码器都不上卡）。"
            ),
        }
    return {
        "memory": "minimal",
        "applies_to": "memory",
        "only_if_untouched": True,
        "reason": (
            f"本机显存 {gb:.1f} GB：8 GB 档（minimal = vram_8g）——768² / 4608 tokens、"
            "VAE offload + tile、文本编码器放主机、每 30 分钟存盘。"
            "auto 会让 planner 按它测到的显存挑成 16 GB 那档，加载底模就 OOM。"
        ),
    }


def _structural(force: bool = False) -> dict:
    """与层栈无关的那部分（缓存）。`schema_hash` 只由它决定。"""
    base_ctx = layers.fold(_BASE_STACK)
    items = [f.to_json(base_ctx) for f in _fields()]
    groups = [
        {**g, "mode": "lora"}
        for g in sorted(field_table.GROUPS, key=lambda g: g.get("order", 99))
    ]
    groups += [
        {**g, "mode": "slider"}
        for g in sorted(field_table.SLIDER_GROUPS, key=lambda g: g.get("order", 99))
    ]
    payload = {
        "version": SCHEMA_VERSION,
        "groups": groups,
        "fields": items,
        "types": ["str", "text", "int", "float", "bool", "enum", "multienum", "path",
                  "size", "pair", "csv_int", "betas", "kv", "tags", "panel"],
        "registries": registries.table(),
        "origin": registries.origin(),
        "base_stack": list(_BASE_STACK),
        "always": sorted(field_table.ALWAYS),
        "simple": field_table.simple_spec(),
    }
    digest = _schema_hash({k: payload[k] for k in ("version", "fields", "registries", "simple")})
    if not force and _CACHE["schema"] and _CACHE["hash"] == digest:
        return _CACHE["schema"]
    payload["schema_hash"] = digest
    _CACHE["schema"] = payload
    _CACHE["hash"] = digest
    return payload


def defaults_for(
    algo: str = "lora",
    memory: str = "",
    precision: str = "bf16",
    variant: str = "base",
) -> dict:
    """当前层栈下每个旋钮 / 每个字段的生效默认值。"""
    ctx = _ctx_for(algo, memory, precision, variant)
    stack = ctx.stack
    knobs, dicts = {}, {}
    for knob, value in ctx.values.items():
        if isinstance(value, dict):
            dicts[knob] = pylit.native(value)
        else:
            knobs[knob] = pylit.native(value)
    item_fields = {f.key: field_default(f, ctx) for f in _fields()}
    return {
        "stack": list(stack),
        "knobs": knobs,
        "dicts": dicts,
        "sources": {k: ctx.source(k) for k in ctx.values},
        "fields": item_fields,
        "variant": variant,
        "algo": algo,
        "memory": memory,
        "precision": precision,
    }


# ---------------------------------------------------------------- 字段自检


def _slider_knobs() -> set[str]:
    """scripts/train/slider.py 顶层声明的大写旋钮（AST，不执行脚本）。"""
    try:
        tree = ast.parse(
            (layers.REPO / "scripts" / "train" / "slider.py").read_text(encoding="utf-8")
        )
    except (OSError, SyntaxError):
        return set()
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id.isupper() and not target.id.startswith("_"):
                out.add(target.id)
    return out


def _known_knobs() -> set[str] | None:
    """训练器 + 滑块脚本认识的旋钮；导不进来（没有 torch / 环境不全）就返回 None。"""
    try:
        from kohakumoss.training.knobs import KNOWN
    except Exception:  # noqa: BLE001 - 自检降级，不能拖垮启动
        return None
    return set(KNOWN) | _slider_knobs()


def self_check() -> list[str]:
    """字段表自洽检查：knob 存在、enum 值在选项里、dict_key 的父旋钮存在。

    启动时打一行日志；有问题的字段会被跳过生成（宁可少写一行，也不写一行坏配置）。
    """
    problems: list[str] = []
    items = _fields()
    by_key = {f.key: f for f in items}
    group_keys = {g["key"] for g in field_table.GROUPS} | set(field_table.SLIDER_GROUP_KEYS)
    known = _known_knobs()

    for field in items:
        if field.group not in group_keys:
            problems.append(f"{field.key}: 分组 {field.group!r} 不在 GROUPS 里")
        if field.dict_key and not field.knob:
            problems.append(f"{field.key}: dict_key={field.dict_key!r} 但没有 knob")
        if known is not None:
            if field.knob and field.knob not in known:
                problems.append(f"{field.key}: 旋钮 {field.knob} 不在 knobs.KNOWN")
            for knob in field_table.MULTI_FIELDS.get(field.key, ()):
                if knob not in known:
                    problems.append(f"{field.key}: 承载的旋钮 {knob} 不在 knobs.KNOWN")
        if field.choices and field.reg:
            problems.append(f"{field.key}: choices 与 reg 只能留一个")
        for name in field.choice_labels:
            if field.choices and name not in field.choices:
                problems.append(f"{field.key}: choice_labels 的键 {name!r} 不在 choices 里")
        if field.reg:
            if not registries.options(str(field.reg)):
                problems.append(f"{field.key}: 注册表 {field.reg} 是空的")
            elif field.fallback is not None and registries.origin() == "registry":
                if field.fallback not in registries.options(str(field.reg)):
                    problems.append(
                        f"{field.key}: fallback={field.fallback!r} 不在 {field.reg} 里"
                    )
        if field.type == "enum" and not (field.choices or field.reg):
            problems.append(f"{field.key}: enum 字段没有选项来源")
        for name in field.value_map:
            if field.choices and name not in field.choices:
                problems.append(f"{field.key}: value_map 的键 {name!r} 不在 choices 里")
        if field.show_if:
            for ref in _show_keys(field.show_if):
                if ref not in by_key:
                    problems.append(f"{field.key}: show_if 引用了不存在的字段 {ref!r}")
        if field.always and (not field.knob or field.knob not in field_table.ALWAYS):
            problems.append(f"{field.key}: always 只允许白名单里的旋钮")

    for key, knobs in field_table.MULTI_FIELDS.items():
        if key not in by_key:
            problems.append(f"MULTI_FIELDS 里的 {key!r} 没有对应字段")
    for knob in field_table.KV_KNOBS:
        if known is not None and knob not in known:
            problems.append(f"KV_KNOBS 里的 {knob} 不在 knobs.KNOWN")
    for knob in field_table.SL_KEYS:
        if knob not in field_table.KV_KNOBS:
            problems.append(f"SL_KEYS 里的 {knob} 没在 KV_KNOBS 声明类型")
    return problems + _simple_problems(by_key)


def _simple_problems(by_key: dict) -> list[str]:
    """简单档清单自洽：字段都存在、不重复，锁死值与收窄的选项都在字段自己的选项里。"""
    out: list[str] = []
    seen: set[str] = set()
    groups = list(field_table.SIMPLE_GROUPS) + list(getattr(field_table, "SLIDER_SIMPLE_GROUPS", []))
    for group in groups:
        for key in group.get("fields") or []:
            if key not in by_key:
                out.append(f"简单档分组 {group.get('key')!r} 里的 {key!r} 不在 FIELDS 里")
            elif key in seen:
                out.append(f"简单档里 {key!r} 出现了两次")
            seen.add(key)
    for name in ("SIMPLE_LOCKS", "SIMPLE_DEFAULTS", "SIMPLE_CHOICES", "SIMPLE_MIRROR",
                 "SIMPLE_LABELS", "SIMPLE_HELP"):
        for key in getattr(field_table, name):
            if key not in by_key:
                out.append(f"{name} 里的 {key!r} 不在 FIELDS 里")
    for key, want in field_table.SIMPLE_LOCKS.items():
        field = by_key.get(key)
        if field is None or field.type != "enum":
            continue
        options = field.options()
        if options and str(want) not in options:
            out.append(f"SIMPLE_LOCKS[{key!r}]={want!r} 不在 {options} 里")
    for key, want in field_table.SIMPLE_CHOICES.items():
        field = by_key.get(key)
        if field is None:
            continue
        options = field.options()
        missing = [x for x in want if options and str(x) not in options]
        if missing:
            out.append(f"SIMPLE_CHOICES[{key!r}] 里的 {missing} 不在 {options} 里")
    for src, dst in field_table.SIMPLE_MIRROR.items():
        if src in by_key and dst not in by_key:
            out.append(f"SIMPLE_MIRROR[{src!r}] 指向不存在的字段 {dst!r}")
    return out


def _show_keys(expr) -> list[str]:
    """`show_if` 里引用到的字段键（支持 {all:[…]} / {any:[…]}）。"""
    if not isinstance(expr, dict):
        return []
    out = []
    if "key" in expr:
        out.append(str(expr["key"]))
    for combinator in ("all", "any"):
        for sub in expr.get(combinator) or []:
            out.extend(_show_keys(sub))
    return out
