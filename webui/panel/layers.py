"""层栈与层默认值：`use_config` 的栈推导 + 折叠成一份生效值（面板的默认值来源）。

数据来源（都不手抄）：

- `layers_data.LAYER_VALUES`：由 `plans/danlu/layers.json` 机械导出（kohakuengine 把
  `configs/moss/**.py` 求值后的生效值）。重新导出：

      python - <<'PY'
      import ast, json, pathlib
      # 见 webui/panel/layers_data.py 顶部；读 plans/danlu/layers.json，
      # ast.literal_eval 每个值后按层写回 LAYER_VALUES
      PY

- `SCRIPT_DEFAULTS`：直接 AST 解析 `scripts/train/moss.py` 的顶层赋值。旋钮的最终
  兜底值在这里，所以没有 `configs/` 层覆盖的键（CAPTION / SAMPLE_SIZE / …）也能准确
  显示「跟随默认」。

折叠语义与 kohakuengine 一致：`use_config` 在模块执行完之后才合并，逐键 `update`，
后调用的层覆盖先调用的（**不做字典深合并**，整份替换）。所以 `TEXT_ENCODE` 这类字典
旋钮在写配置时必须整份写（AUDIT A2/A7/A8）。
"""

from __future__ import annotations

import ast
from pathlib import Path

from . import layers_data

__all__ = [
    "CFG_ROOT",
    "LAYER_VALUES",
    "PREVIEW_DIR",
    "REPO",
    "SCRIPT_DEFAULTS",
    "TRAIN_SCRIPT",
    "Ctx",
    "algo_layer",
    "fold",
    "layer_key",
    "layer_path",
    "precision_layer",
    "stack_for",
    "vram_layer",
]

HERE = Path(__file__).resolve().parent
WEBUI = HERE.parent
REPO = WEBUI.parent
CFG_ROOT = REPO / "configs" / "moss"
TRAIN_SCRIPT = REPO / "scripts" / "train" / "moss.py"
PREVIEW_DIR = WEBUI / ".preview"

LAYER_VALUES: dict[str, dict] = dict(layers_data.LAYER_VALUES)

# 算法 -> 模板层。没有模板的算法（glora/ia3/dylora/tlora）只叠 base_lora，
# 由面板显式写 ALGO 覆盖掉 base 里的 'lora'（AUDIT A7/A8 的反面：不硬编偏离值）。
ALGO_TEMPLATE = {
    "lora": "algo/algo_lora",
    "locon": "algo/algo_lora",
    "loha": "algo/algo_loha",
    "lokr": "algo/algo_lokr",
    "oft": "algo/algo_oft",
    "boft": "algo/algo_oft",
}

# 显存档 -> 官方 vram 层（档位自带 VAE/TE 放置方式与 token 上限，不能只写 MEMORY_PROFILE）。
VRAM_LAYER = {
    "auto": "vram/vram_auto",
    "minimal": "vram/vram_8g",
    "low": "vram/vram_16g",
    "balanced": "vram/vram_24g",
    "speed": "",
    "ckpt-stream2-actoff-optcpu-gradoff": "vram/vram_6g",
    "ckpt-stream4-actoff-optstream-gradoff": "vram/vram_12g",
    "ckpt-resident": "",
    "manual": "",
}

PRECISION_LAYER = {"bf16": "precision/precision_bf16", "fp16": "precision/precision_fp16"}


def _script_defaults() -> dict:
    """`scripts/train/moss.py` 顶层 `NAME = 字面量` 的默认值（AST，不执行脚本）。"""
    try:
        tree = ast.parse(TRAIN_SCRIPT.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return {}
    out: dict = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if not name.isupper() or name.startswith("_"):
            continue
        try:
            out[name] = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            continue  # 非字面量（Annotated / 表达式）交给字段声明里的 fallback
    return out


SCRIPT_DEFAULTS: dict = _script_defaults()


def layer_key(entry: str) -> str:
    """`configs/moss/vram/vram_8g.py` / `vram/vram_8g.py` / `vram/vram_8g` -> `vram/vram_8g`。"""
    text = str(entry or "").replace("\\", "/").strip()
    if text.startswith("configs/moss/"):
        text = text[len("configs/moss/"):]
    if text.endswith(".py"):
        text = text[:-3]
    return text


def layer_path(entry: str) -> Path:
    """层名 -> 绝对路径（`use_config` 用绝对路径，不受调用方目录影响）。"""
    return CFG_ROOT / f"{layer_key(entry)}.py"


def stack_rel(entry: str) -> str:
    """层名 -> 仓库相对路径（响应里给人看的形状）。"""
    return f"configs/moss/{layer_key(entry)}.py"


def algo_layer(algo: str) -> str:
    """算法对应的模板层；`full` 走 base_full 自带的全部值，不再叠 algo_full。"""
    if algo == "full":
        return ""
    return ALGO_TEMPLATE.get(algo, "")


def precision_layer(precision: str) -> str:
    """`auto` 先按 bf16 叠层，再由面板显式写 PRECISION='auto' 让训练器按卡决定。"""
    return PRECISION_LAYER.get(precision) or PRECISION_LAYER["bf16"]


def vram_layer(memory: str) -> str:
    return VRAM_LAYER.get(str(memory or ""), "")


def stack_for(
    algo: str = "lora",
    memory: str = "",
    precision: str = "bf16",
    variant: str = "base",
) -> list[str]:
    """这次训练要叠哪几层（顺序即 `use_config` 的调用顺序，后者覆盖前者）。

    `memory` 留空 = 不知道：此时按 base 层的 MEMORY_PROFILE 决定要不要叠 vram 层，
    这样 `full` 微调不会被强行换成 8 GB 档（AUDIT A12）。
    """
    algo = str(algo or "lora")
    base = "_base/base_full" if algo == "full" else "_base/base_lora"
    entries = [base]
    tmpl = algo_layer(algo)
    if tmpl:
        entries.append(tmpl)
    entries.append(precision_layer(precision))
    want = str(memory or "").strip()
    if not want:
        # 没指定就照 base 层自己的 MEMORY_PROFILE（base_full = ckpt-resident）。
        want = str(LAYER_VALUES.get(base, {}).get("MEMORY_PROFILE") or "")
    vr = vram_layer(want)
    if vr:
        entries.append(vr)
    return [stack_rel(e) for e in entries]


class Ctx:
    """折叠后的生效值：`get()` 取值，`dict_for()` 取字典旋钮的整份基线。"""

    def __init__(self, values: dict, sources: dict, stack: list[str]):
        self.values = values
        self.sources = sources
        self.stack = list(stack)

    def get(self, knob: str, default=None):
        return self.values.get(knob, default)

    def has(self, knob: str) -> bool:
        return knob in self.values

    def dict_for(self, knob: str) -> dict:
        """字典旋钮的层基线（整份替换语义下就是最后一层的值）。"""
        got = self.values.get(knob)
        return dict(got) if isinstance(got, dict) else {}

    def source(self, knob: str) -> str:
        """这个旋钮最终由哪一层定下来（`script` 表示训练脚本自己的默认）。"""
        return str(self.sources.get(knob) or "script")

    def merged(self, written: dict) -> dict:
        """生效值 = 层折叠 + 面板写出的那几项（预览的 `effective`）。"""
        out = dict(self.values)
        out.update(written or {})
        return out


def fold(stack: list[str]) -> Ctx:
    """把层栈折叠成一份生效值。"""
    values = dict(SCRIPT_DEFAULTS)
    sources = {k: "script" for k in values}
    for entry in stack:
        layer = LAYER_VALUES.get(layer_key(entry))
        if not layer:
            continue
        for knob, value in layer.items():
            values[knob] = _copy(value)
            sources[knob] = str(entry)
    return Ctx(values, sources, stack)


def _copy(value):
    """层表是模块级常量，折叠时给出副本，免得下游误改污染下一份配置。"""
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value
