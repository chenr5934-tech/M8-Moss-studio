"""三级校验：`error` 禁点火 / `warn` 可点火但需确认 / `info` 仅提示。

面板只做**提前拦截**，判据对齐 `kohakumoss-config check`，不替代它：
- 这里管「选了但填错 / 组合非法 / 路径不存在 / 组件不全」这些肉眼可判的事；
- 深校验（`deep_check`）把生成的配置交给训练器自己再跑一遍 `check`。

每条都带 `fix`（改哪里），不出现只有结论没有出路的提示。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

from . import fields as field_table
from . import layers, pylit, schema, weights

__all__ = ["deep_check", "local_checks", "set_vram_hint", "total_ram_gb"]

# 显存档位里 `fused_step=True` 的那些（`memory/profiles.py` 的 PROFILES，静态兜底；
# registries 拿到注册表后会用真值覆盖，见 `_fused_profiles()`）。
_FUSED_FALLBACK = ("low", "minimal")
_QUANT_PRECISIONS = ("fp8", "fp8_compute", "mxfp8", "quant")
_GPU_STATE_ONLY = ("adamw8bit", "adamw8bit_kernel", "adamw16", "muon", "prodigy", "schedule_free")
_QUANT_FIX = (
    "换成未量化的 diffusion model / clip，或用 scripts/export/fp8_quant.py、"
    "scripts/export/text_quant.py 从 bf16 权重导出训练器认的预量化文件。"
)

_VRAM_MB = 0
_BY_KEY = field_table.field_map()
_FIELDS = {key: schema.Field(spec) for key, spec in _BY_KEY.items()}


def set_vram_hint(mb) -> None:
    """服务端拿到显存读数后调一下；拿不到就跳过所有显存类判断（宁可不报，不乱报）。"""
    global _VRAM_MB
    try:
        _VRAM_MB = max(0, int(mb or 0))
    except (TypeError, ValueError):
        _VRAM_MB = 0


def total_ram_gb() -> float:
    """主机物理内存（GB）；拿不到返回 0。只用于「锁页内存该不该开」这类软提示。"""
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemStatus()
            status.dwLength = ctypes.sizeof(_MemStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return 0.0
            return float(status.ullTotalPhys) / 1024 ** 3
        except Exception:  # noqa: BLE001 - 资源读数失败不该拦住校验
            return 0.0
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("MemTotal:"):
                return float(line.split()[1]) / 1024 ** 2
    except Exception:  # noqa: BLE001
        pass
    return 0.0


# ------------------------------------------------------------------ 取值


def _val(key: str, params: dict, effective: dict):
    """字段的生效值：和前端拿默认值走同一条路（`schema.field_default`）。

    `effective` 是 `config_builder.build()` 的产物（层折叠 + 面板写出的那一份），
    所以「用户填的」「层默认的」「面板推断的」三者在这里已经合好了。
    """
    field = _FIELDS.get(key)
    if field is None:
        return params.get(key)
    if not field.knob:
        if key in params:
            return params[key]
        return field.fallback if field.fallback is not None else (
            True if field.type == "bool" else "")
    return schema.field_default(field, layers.Ctx(dict(effective or {}), {}, []))


def _text(value) -> str:
    return "" if value is None else str(value).strip()


def _int(value, default=0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _float(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fused_profiles() -> tuple[str, ...]:
    """`fused_step=True` 的显存档（muon / 自带状态的优化器不能配它们）。

    真值来自 `memory/profiles.py` 的 PROFILES，由 registries 机械导出并缓存；
    注册表还没到位时用静态兜底。
    """
    from . import registries

    got = registries.options("_memory_fused")
    return tuple(got) if got else _FUSED_FALLBACK


def _has_image(root: Path, limit: int = 1500) -> bool:
    """目录里有没有图（只看够用的深度，超大目录不整份走）。"""
    ext = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    if root.is_file():
        return root.suffix.lower() in ext
    if not root.is_dir():
        return False
    seen = 0
    try:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in ext:
                return True
            seen += 1
            if seen > limit:
                return False
    except OSError:
        return False
    return False


def _disk_free_gb(path: Path) -> float:
    for probe in (path, path.parent, layers.REPO):
        try:
            return shutil.disk_usage(str(probe)).free / 1024 ** 3
        except OSError:
            continue
    return -1.0


_SLIDER_STAGES = ("all", "data", "train", "export")
_SLIDER_DATA_MODES = ("custom", "pairs")
_SLIDER_PRECISIONS = ("auto", "bf16", "int8")
_SLIDER_EXPORT_DTYPES = ("fp16", "bf16", "fp32")


def _slider_active(params: dict, effective: dict) -> bool:
    """trainMode=slider（changes 或完整表单 / 生效值里任一处写着 slider）。"""
    return _text(params.get("trainMode")) == "slider" or _text((effective or {}).get("trainMode")) == "slider"


def _repo_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else layers.REPO / path


def _csv_ints(raw: str) -> list[int]:
    out = []
    for part in str(raw or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(float(part)))
        except ValueError:
            return []
    return out


def _csv_floats(raw: str) -> list[float]:
    out = []
    for part in str(raw or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(float(part))
        except ValueError:
            return []
    return out


def _slider_checks(params: dict, effective: dict, out: list[dict]) -> None:
    """通用滑块炼制的本地校验：底模目录、样本来源与导出参数。"""
    def add(level: str, field: str, text: str, fix: str = "", pure: bool = True) -> None:
        out.append({"level": level, "field": field, "text": text, "fix": fix, "pure": pure})

    def val(key: str):
        return _val(key, params, effective)

    raw_w = _text(val("weights"))
    if not raw_w:
        add("error", "weights", "底模路径还没填。",
            "填完整 MOSS pipeline 目录（含 transformer/ text_encoder/ vae/）。", False)
    else:
        wpath = _repo_path(raw_w)
        if not wpath.is_dir():
            add("error", "weights", f"底模目录不存在：{wpath}",
                "滑块炼制需要完整 pipeline 目录（transformer/ text_encoder/ vae/），"
                "不接受单文件或 Comfy 文件夹。", False)
        else:
            missing = [p for p in ("transformer", "text_encoder", "vae")
                       if not (wpath / p).is_dir()]
            if missing:
                add("error", "weights",
                    "滑块炼制需要完整 pipeline 目录，缺少：" + "、".join(p + "/" for p in missing),
                    f"换到含 transformer/ text_encoder/ vae/ 的 MOSS 目录：{wpath}", False)

    stage = _text(val("sliderStage")) or "all"
    if stage not in _SLIDER_STAGES:
        add("error", "sliderStage", f"执行阶段 {stage!r} 不合法。",
            "从 all / data / train / export 选一个。")

    data_mode = _text(val("sliderDataMode")) or "custom"
    if data_mode not in _SLIDER_DATA_MODES:
        add("error", "sliderDataMode", f"样本来源 {data_mode!r} 不合法。",
            "从 custom / pairs 选一个。")
    elif data_mode == "custom":
        scene = _text(val("sliderSceneFile"))
        wd = _text(val("sliderWorkDir")).strip().replace("\\", "/").rstrip("/") or "datasets/slider"
        fallback_scene = f"{wd}/sample_pairs.json"
        target_scene = scene or fallback_scene
        if not scene and not _repo_path(fallback_scene).is_file():
            add("error", "sliderSceneFile", f"还没有样本描述文件：{fallback_scene}",
                "在页面顶部「样本编辑器」新增样本并填写 content / positive / negative（或导入文本对），"
                "再点「保存样本描述并作为训练参数」；已有 JSON / JSONL 文件也可在上方「浏览...」选择。", False)
        elif not _repo_path(target_scene).is_file():
            add("error", "sliderSceneFile", f"自定义描述文件不存在：{_repo_path(target_scene)}",
                "在样本编辑器里保存，或检查自定义描述文件路径。", False)
    elif data_mode == "pairs":
        pdir = _text(val("sliderPairsDir"))
        if not pdir:
            add("error", "sliderPairsDir", "样本来源是已有缓存，但缓存目录还没填。",
                "填已有配对缓存目录（含 text.safetensors 与编号 .safetensors / PNG）。", False)
        elif not _repo_path(pdir).is_dir():
            add("error", "sliderPairsDir", f"缓存目录不存在：{_repo_path(pdir)}",
                "检查路径，或改用自定义样本描述自动生成。", False)
        elif not (_repo_path(pdir) / "text.safetensors").is_file():
            add("error", "sliderPairsDir", "缓存目录里缺 text.safetensors。",
                "需使用完整的配对缓存目录；也可改用自定义样本描述。", False)

    if pylit.as_bool(val("sliderPreviewOn"), True):
        prompts = _text(val("sliderPreviewPrompts"))
        if not prompts:
            add("error", "sliderPreviewPrompts", "预览提示词不能为空。",
                "填一条中性提示词，或关闭「导出后生成预览图」。")
        seeds_raw = val("sliderPreviewSeeds")
        seeds_text = (
            ",".join(str(x) for x in seeds_raw)
            if isinstance(seeds_raw, (list, tuple))
            else _text(seeds_raw)
        )
        seeds = _csv_ints(seeds_text or "0")
        if not seeds:
            add("error", "sliderPreviewSeeds", "预览种子需为逗号分隔的整数。", "例如 0 或 0,1。")
        strengths = _csv_floats(_text(val("sliderPreviewStrengths")) or "")
        if not strengths:
            add("error", "sliderPreviewStrengths", "强度档位需为逗号分隔的数字。",
                "例如 -4,-2,0,2,4；0 表示未加载 LoRA 的底模对照。")
        elif any(abs(s) > 64 for s in strengths):
            add("error", "sliderPreviewStrengths", "强度档位需在 -64..64。", "常用 -8..8。")
        pv_text = _text(val("sliderPreviewSize")) or "512,768"
        pv_parts = _csv_ints(pv_text.replace("x", ",").replace("\u00d7", ","))
        if len(pv_parts) != 2:
            add("error", "sliderPreviewSize", f"预览尺寸 {pv_text!r} 认不出来。", '填 "宽,高"，例如 "512,768"。')
        else:
            for label, side in zip(("宽", "高"), pv_parts):
                if side < 128 or side > 2048 or side % 16:
                    add("error", "sliderPreviewSize",
                        f"预览图{label}={side}：需在 128..2048 且是 16 的倍数。",
                        "改成 16 的倍数，例如 512,768 或 448,576。")
        pv_steps = _int(val("sliderPreviewSteps"), 26)
        if not 1 <= pv_steps <= 100:
            add("error", "sliderPreviewSteps", "预览采样步数需在 1..100。", "默认 26 步。")
        pv_cfg = _float(val("sliderPreviewCfg"), 3.0)
        if not 0.0 <= pv_cfg <= 20.0:
            add("error", "sliderPreviewCfg", "预览 CFG 需在 0..20。", "默认 3.0。")

    image_dir = _text(val("sliderImageDir"))
    if image_dir and not _repo_path(image_dir).is_dir():
        add("warn", "sliderImageDir",
            f"数据集图片目录不存在：{_repo_path(image_dir)}（它只用于样本编辑器，训练用自定义描述文件）。",
            "重新选择图片目录，或忽略这一条直接使用已有的自定义描述文件。", False)

    size_text = _text(val("sliderGenSize")) or "448,576"
    size_parts = _csv_ints(size_text.replace("x", ",").replace("×", ","))
    if len(size_parts) != 2:
        add("error", "sliderGenSize", f"目标图尺寸 {size_text!r} 认不出来。", '填 "宽,高"，例如 "448,576"。')
    else:
        for label, side in zip(("宽", "高"), size_parts):
            if side < 128 or side > 2048 or side % 16:
                add("error", "sliderGenSize",
                    f"目标图{label}={side}：需在 128..2048 且是 16 的倍数。",
                    "改成 16 的倍数，例如 448,576 或 352,448。")

    gen_steps = _int(val("sliderGenSteps"), 13)
    if not 1 <= gen_steps <= 50:
        add("error", "sliderGenSteps", "目标图采样步数需在 1..50。", "默认 13；也可用 10。")
    gen_cfg = _float(val("sliderGenCfg"), 3.0)
    if not 0.0 <= gen_cfg <= 20.0:
        add("error", "sliderGenCfg", "目标图 CFG 需在 0..20。", "默认 3.0。")
    rank = _int(val("sliderRank"), 16)
    if not 1 <= rank <= 128:
        add("error", "sliderRank", "注意力秩 RANK 需在 1..128。", "默认 16。")
    epochs = _int(val("sliderEpochs"), 12)
    if not 1 <= epochs <= 100:
        add("error", "sliderEpochs", "训练轮数需在 1..100。",
            "总步数 = 轮数 × 样本对数。")
    if _float(val("sliderLr"), 0.00018) <= 0:
        add("error", "sliderLr", "注意力学习率必须大于 0。", "默认 0.00018。")
    if _float(val("sliderTextLr"), 0.029) <= 0:
        add("error", "sliderTextLr", "文本投影学习率必须大于 0。", "默认 0.029。")
    if _float(val("sliderInit"), 0.86) <= 0:
        add("error", "sliderInit", "文本投影初始强度必须大于 0。", "默认 0.86。")

    layers_raw = _text(val("sliderLayers")) or ""
    layers_list = _csv_ints(layers_raw)
    if not layers_list:
        add("error", "sliderLayers", "挂载块编号为空或格式不对。",
            '用逗号分隔的块号，例如 "2,5,8,...,38"。')
    elif any(i < 0 or i > 63 for i in layers_list):
        add("error", "sliderLayers", "挂载块编号需在 0..63。", "默认 2,5,...,38 共 13 个块。")

    strengths = _csv_floats(_text(val("sliderStrengths")) or "1")
    if not strengths or any(s <= 0 for s in strengths):
        add("error", "sliderStrengths", "训练强度抽样必须是非空的逗号分隔正数。",
            "固定强度填 1；也可以填多个正数，如 0.82,0.94,1.0,1.1,1.26,1.5。")

    precision = _text(val("sliderBasePrecision")) or "auto"
    if precision not in _SLIDER_PRECISIONS:
        add("error", "sliderBasePrecision", f"底模加载精度 {precision!r} 不合法。",
            "从 auto / bf16 / int8 选一个。")
    dtype = _text(val("sliderExportDtype")) or "fp16"
    if dtype not in _SLIDER_EXPORT_DTYPES:
        add("error", "sliderExportDtype", f"导出张量精度 {dtype!r} 不合法。",
            "从 fp16 / bf16 / fp32 选一个。")

    export_dir = _text(val("sliderExportDir"))
    if not export_dir:
        add("error", "sliderExportDir", "导出根目录还没填。", "填 outputs/lora 或任意可写目录。")
    export_name = _text(val("sliderExportName"))
    if not export_name:
        add("error", "sliderExportName", "导出名称还没填。", "填一个名字，如 MOSS_Image_Base_Light_Slider。")
    out_dir = _text(val("sliderOutDir"))
    if not out_dir:
        add("error", "sliderOutDir", "run 根目录还没填。", "填 runs/slider 或任意可写目录。")
    else:
        free = _disk_free_gb(_repo_path(out_dir))
        if 0 <= free < 5:
            add("warn", "sliderOutDir",
                f"输出盘只剩 {free:.1f} GB：目标图缓存、检查点和导出可能写满磁盘。",
                "先清盘，或把工作目录/run 目录换到空间更大的盘。")

    if precision == "auto" and _VRAM_MB and _VRAM_MB < 12 * 1024:
        add("info", "sliderBasePrecision",
            f"本机显存 {_VRAM_MB / 1024:.1f} GB：auto 会先把底模量化成 int8 再上卡"
            "（约 5 GiB 权重）；点火前尽量关掉其他占显存的程序。")
    if stage == "export" and not _text(val("sliderResume")):
        add("info", "sliderResume",
            "执行阶段=export 且没填检查点：会在 run 目录的 checkpoints/ 下找最近一份检查点导出。")


# ------------------------------------------------------------------ 主入口


def local_checks(params: dict, effective: dict) -> list[dict]:
    """本地三级校验；`effective` 是 `config_builder.build()` 返回的最终生效值。"""
    out: list[dict] = []

    def add(level: str, field: str, text: str, fix: str = "") -> None:
        out.append({"level": level, "field": field, "text": text, "fix": fix})

    if _slider_active(params, effective):
        _slider_checks(params, effective, out)
        for item in out:
            item.setdefault("fix", "")
            item.setdefault("field", "")
            item.setdefault("level", "info")
            item.setdefault("text", "")
            item.setdefault("pure", True)
        return out

    mode = pylit.as_text(_val("weightMode", params, effective), "pipeline")
    algo = pylit.as_text(_val("algo", params, effective), "lora")
    variant = pylit.as_text(_val("variant", params, effective), "base")
    memory = pylit.as_text(_val("memory", params, effective), "auto")
    precision = pylit.as_text(_val("precision", params, effective), "bf16")
    base_precision = pylit.as_text(_val("basePrecision", params, effective), "compute")
    optimizer = pylit.as_text(_val("optimizer", params, effective), "adamw")
    optim_state = pylit.as_text(_val("optimState", params, effective), "auto")

    # 规则组按「判据依赖什么」分开跑，顺手标 `pure`：
    #   False = 随环境变（磁盘、显存、权重/数据集探测），前端要标「随环境变化」
    #   True  = 只依赖入参（范围、必填、下拉冲突），同样的 changes 结论恒定
    _run_rules(out, _weights_rules, False, params, effective, out, mode, variant)
    _run_rules(out, _dataset_rules, False, params, effective, out)
    _run_rules(out, _field_rules, True, params, effective, out)
    _run_rules(out, _combo_rules, True, params, effective, out, algo, memory,
               base_precision, optimizer, optim_state)
    _run_rules(out, _resource_rules, False, params, effective, out, algo, memory, precision)
    # 契约：每条都带 fix（前端要能画出「改哪里」），谁加的规则都不许漏
    for item in out:
        item.setdefault("fix", "")
        item.setdefault("field", "")
        item.setdefault("level", "info")
        item.setdefault("text", "")
        item.setdefault("pure", True)
    for item in out:
        # 续训目录存不存在要看磁盘，单独降级
        if item.get("field") == "resume":
            item["pure"] = False
    return out


def _run_rules(out: list[dict], rule, pure: bool, *args) -> None:
    """跑一组规则，并给它新加的条目打上 `pure` 标记。"""
    start = len(out)
    rule(*args)
    for item in out[start:]:
        item.setdefault("pure", pure)


def _weights_rules(params, effective, out, mode, variant) -> None:
    raw = _text(_val("weights", params, effective))
    if not raw:
        out.append({"level": "error", "field": "weights",
                    "text": "底模路径还没填。",
                    "fix": "填完整 pipeline 目录（含 transformer/ text_encoder/ vae/）、"
                            "comfymodels 下的子文件夹（三个文件）或单个 unet .safetensors。"})
        return
    hit = weights.probe(raw)
    actual = hit["mode"]
    if mode == "pipeline" and actual == "comfy":
        kind = "一个 Comfy 文件夹（三个文件）" if hit.get("bundle") else "单文件"
        out.append({
            "level": "error", "field": "weights",
            "text": f"形态选的是「完整 pipeline」，但这个路径是{kind}。",
            "fix": "把「权重形态」改成「Comfy 单文件」，或换成含 transformer/ text_encoder/ vae/ 的完整目录。",
        })
    if mode == "comfy" and actual == "pipeline":
        out.append({
            "level": "error", "field": "weights",
            "text": "形态选的是「ComfyUI 单文件」，但填的是完整 pipeline 目录。",
            "fix": "改成形态「完整 pipeline 目录」，或填 comfymodels 下的子文件夹 / 单个 unet-*.safetensors 文件。",
        })
    if mode == "comfy" and actual == "comfy" and not hit.get("bundle"):
        wrong = _role_error("weights", "底模", "transformer", Path(raw))
        if wrong:
            out.append(wrong)
    for problem in hit["problems"]:
        out.append({"level": "error", "field": "weights", "text": problem,
                    "fix": _weights_fix(problem)})
    chosen_dir = Path(_text(params.get("weights"))).is_dir()
    for note in hit.get("notes", []):
        if chosen_dir:
            continue  # 选的是文件夹：三个文件已解析出来，这条提醒不适用
        out.append({"level": "info", "field": "weights", "text": note})

    if mode == "comfy":
        for key, label in (("textEncoder", "clip（文本编码器）"), ("vaeFile", "VAE")):
            text = _text(_val(key, params, effective))
            if not text:
                continue  # 缺件由探测的问题报
            part = Path(text)
            if not (part.is_dir() or part.is_file()):
                out.append({"level": "error", "field": "weights",
                            "text": f"{label}路径不存在：{part}",
                            "fix": f"把 {label} 的 .safetensors 放进底模那个文件夹。"})
            elif not weights.has_weights(part):
                out.append({"level": "error", "field": "weights",
                            "text": f"{label}里没有权重文件：{part}",
                            "fix": f"换一个带权重的 {label}。"})
            else:
                for problem in weights.quant_problems(part):
                    out.append({
                        "level": "error", "field": "weights",
                        "text": f"{label}（{part.name}）{problem}",
                        "fix": _QUANT_FIX,
                    })
                if key == "textEncoder":
                    for problem in weights.clip_problems(part):
                        out.append({
                            "level": "error", "field": "weights", "text": problem,
                            "fix": f"从 MOSS-Image-Base 的 text_encoder/ 拷 {weights.CLIP_SIDE_FILES} 放到 clip 旁边。",
                        })
        if _text(_val("weights", params, effective)).lower().endswith(".bin"):
            out.append({"level": "warn", "field": "weights",
                        "text": "ComfyUI 形态通常给 .safetensors；.bin 也可能能读，但少了元信息。",
                        "fix": "优先用 unet-*.safetensors。"})
    if mode == "pipeline":
        if variant == "sft":
            root = Path(raw)
            if not (root / "sft").is_dir() and (root / "base").is_dir():
                out.append({
                    "level": "error", "field": "variant",
                    "text": "VERSION 选了 sft，但这个权重根下没有 sft/ 目录。",
                    "fix": "换成有 sft/ 的权重根，或把 VERSION 改回 base。",
                })
        for key, label in (("textEncoder", "文本编码器"), ("vaeFile", "VAE")):
            if _text(params.get(key)):
                out.append({
                    "level": "info", "field": key,
                    "text": f"pipeline 形态下不写 {label}（用目录里自带的）；"
                            "你填的值不会进配置。",
                    "fix": "想用目录自带的就不用管；想单独指就选「Comfy 单文件」形态。",
                })
    if variant == "sft":
        out.append({
            "level": "info", "field": "variant",
            "text": "SFT 权重训练：文本编码器通常要指回 base 目录那份（SFT 权重里往往没有编码器）。",
            "fix": "把底模路径换成带 text_encoder 的完整目录。",
        })


def _role_error(field: str, label: str, want: str, path: Path) -> dict | None:
    """单文件认出来是别的角色时拦一下（三个文件放错位置是最常见的错）。"""
    if not path.is_file():
        return None
    role = weights.classify(path)
    if not role or role == want:
        return None
    return {
        "level": "error", "field": field,
        "text": f"{label}这个文件认出来是 {weights.ROLE_LABEL[role]}，不是 {weights.ROLE_LABEL[want]}。",
        "fix": f"换成 {weights.ROLE_LABEL[want]} 的 .safetensors。",
    }


def _weights_fix(problem: str) -> str:
    if "已移除" in problem:
        return ("换成含 transformer/ text_encoder/ vae/ 的完整目录，"
                "或把 clip 和 VAE 与它放进同一个文件夹。")
    if "认不出" in problem:
        return ("把文件改名成带 unet / clip / vae 的名字，"
                "或确认放的是 MOSS 的 diffusion model、Qwen 文本编码器与 FLUX.2 VAE。")
    if "ComfyUI 量化权重" in problem:
        return _QUANT_FIX
    if "clip 旁边" in problem or "clip 目录" in problem or "词表目录" in problem:
        return f"从 MOSS-Image-Base 的 text_encoder/ 拷 {weights.CLIP_SIDE_FILES} 放到 clip 旁边。"
    if "只留一个" in problem:
        return "把多余的 .safetensors 挪出这个文件夹。"
    if "这个文件夹里" in problem:
        return "把缺的 .safetensors 放进这个文件夹（clip 旁边还要 config.json 和词表）。"
    if "不存在" in problem:
        return "把路径改成真实存在的目录/文件，或点「浏览」重新选。"
    if "没有权重文件" in problem:
        return "确认目录里有 .safetensors；ComfyUI 形态要给 unet-*.safetensors 文件本身。"
    if "缺组件" in problem:
        return "补齐子目录，或换成 Comfy 文件夹（三个 .safetensors 放一起）。"
    return "按提示换一个路径。"


def _json_all(path: Path) -> list:
    """读缓存目录里的 `.settings.json`，**保留全部条目**。

    缓存支持多套并存（先按 1024² 编过、再按 768² 编一次，文件里就是两条）。
    只看第一条会把「已经编过新尺寸」误判成不一致。
    """
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(rows, dict):
        return [rows]
    if isinstance(rows, list):
        return [r for r in rows if isinstance(r, dict)]
    return []


def _json_first(path: Path) -> dict:
    """读缓存目录里的 `.settings.json`：它是 `[{...}]`，读坏了就当空。"""
    rows = _json_all(path)
    return rows[0] if rows else {}


def _cache_drift(cache: Path, effective: dict, out: list,
                 latents: bool = True, text: bool = True) -> None:
    """缓存是按一套参数建出来的：分辨率或字幕规则一改，第一个 step 就 CacheMiss。

    `latents.settings.json` / `text.settings.json` 都是**列表**（可以并存多套）。
    只要其中任何一套与当前参数吻合就算过——只看第一条会把「已经编过新尺寸」
    误判成不一致，逼着人重编一遍。

    级别是 `error`：拦点火。以前是 warn，结果「改完尺寸点一把，跑到第一个 step
    才 CacheMiss 退出」，白等一次加载。尺寸仍然随便选，但得先按新尺寸重编。

    `latents` / `text` 是这一侧是否走 offline。online 边跑边建，改完参数下一轮
    自己就编了，拿旧 settings 拦它是纯误报。
    """
    lat_rows = _json_all(cache / "latents.settings.json")
    areas = sorted({_int(r.get("target_area"), 0) for r in lat_rows} - {0})
    want = _int(effective.get("TARGET_AREA"), 0)
    if latents and areas and want and want not in areas:
        have = "、".join(f"{a}（约 {round(a ** 0.5)}×{round(a ** 0.5)}）" for a in areas)
        out.append({
            "level": "error",
            "field": "targetSize",
            "text": f"「目标尺寸」是 {want} 像素（约 {round(want ** 0.5)}×{round(want ** 0.5)}），"
                    f"latent 缓存里只有 {have} —— 尺寸可以随便选，但选中之后要按它重编一次缓存，"
                    f"否则第一个 step 会 CacheMiss 退出（原因只写在 console.log）。",
            "fix": "回到参数页把「目标尺寸」改回缓存里那一个，或者按现在的尺寸重编一次"
                   "（点「开始训练」，面板会先编 latent，60 张约 15 秒）。"
                   "多套缓存可以并存，改回旧尺寸不用再编。",
        })

    txt_rows = _json_all(cache / "text.settings.json")
    cap = effective.get("CAPTION")
    if text and isinstance(cap, dict):
        keys = ("template", "shuffle", "tag_dropout", "keep", "keep_first")
        seen = [r.get("caption") for r in txt_rows
                if isinstance(r.get("caption"), dict)]
        same = any(all(db.get(k) == cap.get(k) for k in keys if k in db and k in cap)
                   for db in seen)
        if seen and not same:
            db_cap = seen[-1]
            diff = [k for k in keys
                    if k in db_cap and k in cap and db_cap.get(k) != cap.get(k)]
            shown = "、".join(
                f"{k}: 缓存 {db_cap.get(k)!r} ≠ 当前 {cap.get(k)!r}" for k in diff[:3]
            ) or "缓存里那套规则与当前不同"
            out.append({
                "level": "error",
                "field": "captionTemplate",
                "text": f"字幕规则与文本缓存不一致（{shown}）—— 规则可以换，换完要重编一次 "
                        f"text 缓存，否则第一个 step 会 CacheMiss。",
                "fix": "回到参数页把「字幕规则」改回缓存里那套最省事；真要换就点「开始训练」，"
                       "面板会先重编 text 缓存再开跑（文本编码器在缓存 pass 里上卡跑，"
                       "几百条一分钟上下）。",
            })

    vars_seen = {_int(r.get("caption_variants"), 0) for r in txt_rows} - {0}
    var = _int(effective.get("CAPTION_VARIANTS"), 0)
    if text and vars_seen and var and var not in vars_seen:
        have = "、".join(str(v) for v in sorted(vars_seen))
        out.append({
            "level": "error",
            "field": "captionVariants",
            "text": f"「每图 caption 变体数」是 {var}，文本缓存里只有 {have} —— 数量可调，"
                    f"但文本缓存要按新数量重编一次，否则会对不上。",
            "fix": "把「每图 caption 变体数」改回缓存里那个值最省事；真要换就点「开始训练」"
                   "重编一遍 —— 条目数是 图数 × 变体数，变体越多越慢。",
        })


def _cache_rules(root, params, effective, out) -> None:
    """offline 缓存是「先建好才训练」：目录里没有 db，第一个 step 就会 CacheMiss。

    训练器把 CacheMiss 写到 stderr（console.log），log.txt 里只有 logging 那几行，
    所以用户以前只能看到「训练从第 0 步开始」然后没了。这里提前拦住并给出命令。
    """
    cache = root / "cache"
    plan = [
        ("latentCache", "latents.db", "latent 缓存", "编一遍 latent"),
        ("textCache", "text.db", "文本缓存", "编一遍文本"),
    ]
    for key, fname, label, what in plan:
        mode = _text(_val(key, params, effective)).lower()
        if mode != "offline":
            continue
        target = cache / fname
        mark = cache / fname.replace(".db", ".settings.json")
        # online 模式按 writer 分片写成 <stem>.r<rank>.kv，主文件根本不存在。只认
        # fname 会把「分片里有全部条目」判成没缓存，逼着把同一批数据再编一遍。
        shards = sorted(cache.glob(fname.replace(".db", ".r*.kv")))
        present = target.is_file() or bool(shards)
        size = (
            target.stat().st_size
            if target.is_file()
            else sum(p.stat().st_size for p in shards)
        )
        # 判据是 settings，不是 db 尺寸：`cache.build` 只在整遍跑完时 record()，
        # 而 db 在中途就已经有内容了。只看尺寸会把「编到一半被打断」当成编好，
        # 训练跑到第一个缺 key 的样本才 CacheMiss —— 而那条原因只写进 console.log。
        if present and size > 4096 and mark.is_file():
            continue
        half = present and size > 4096
        # 名字照实说：分片存的是 `text.r0.kv`，说成 `text.db` 会让人去翻一个不存在的文件。
        shown = fname if target.is_file() or not shards else "、".join(
            p.name for p in shards
        )
        # 用户只动了 latent、text 落回预设层的 offline 时，最容易怀疑「我明明选了
        # online，怎么还逼我编」—— 把这个 offline 是谁给的直接说出来。
        came_from = (
            f"　另外「{label}」这一项你没设过，这个 offline 是预设层给的。"
            if key not in params
            else ""
        )
        if half:
            text = (f"{label} offline，{root.name}/cache 里的 {shown} 编到一半就断了"
                    f"（{mark.name} 不在，说明那一遍没跑完）：接上编完才能开跑，"
                    f"否则第一个缺的样本会 CacheMiss 退出。")
            fix = (f"点「开始训练」就行 —— 面板会接着{what}、编完自动开跑；"
                   f"已经编好的条目会跳过，不会从头再来。")
        else:
            text = (f"{label} offline，但 {root.name}/cache 里没有 {shown}："
                    f"第一个 step 就会 CacheMiss 退出。")
            fix = (f"点「开始训练」就行 —— 面板会先{what}再开跑；"
                   f"也可以把「{label}」改成 online 边跑边建。")
        out.append({
            "level": "error",
            "field": key,
            "kind": "cache",
            "text": text + came_from,
            "fix": fix,
        })

    lat_offline = _text(_val("latentCache", params, effective)).lower() == "offline"
    text_offline = _text(_val("textCache", params, effective)).lower() == "offline"
    _cache_drift(cache, effective, out, latents=lat_offline, text=text_offline)


def _dataset_rules(params, effective, out) -> None:
    raw = _text(_val("dataset", params, effective))
    if not raw:
        out.append({"level": "error", "field": "dataset", "text": "数据集目录还没填。",
                    "fix": "填训练图所在目录（png/jpg/jpeg/webp，每张配一个同名 .txt）。"})
        return
    root = Path(raw)
    if not root.is_dir():
        out.append({"level": "error", "field": "dataset",
                    "text": f"数据集目录不存在：{root}", "fix": "换成存在的目录。"})
        return
    if not _has_image(root):
        out.append({"level": "error", "field": "dataset",
                    "text": f"这个目录里没有图片：{root}",
                    "fix": "放 png/jpg/jpeg/webp 图片（每张配一个同名 .txt 字幕），或换目录。"})
    if root.is_dir():
        _cache_rules(root, params, effective, out)
    val_on = pylit.as_bool(_val("valOn", params, effective), False)
    if val_on:
        every = _int(_val("validateEvery", params, effective), 0)
        if every <= 0:
            out.append({"level": "warn", "field": "validateEvery",
                        "text": "开了验证集但「验证间隔」是 0 —— 训练器把 0 当成关闭，val_loss 不会出现。",
                        "fix": "填 20–50 步（或更大），再点校验。"})
        val = _text(_val("valDataset", params, effective))
        if not val:
            out.append({"level": "error", "field": "valDataset",
                        "text": "开了验证集但没填验证集路径。",
                        "fix": "填验证图目录，或关掉「验证集 val_loss」。"})
        elif not Path(val).is_dir():
            out.append({"level": "error", "field": "valDataset",
                        "text": f"验证集目录不存在：{val}", "fix": "换成存在的目录。"})
        elif not _has_image(Path(val)):
            out.append({"level": "error", "field": "valDataset",
                        "text": f"验证集目录里没有图片：{val}", "fix": "放几张没参与训练的图。"})


def _range_rules(params: dict, out: list) -> None:
    """用户填的**原始**值 vs schema 的 min/max/choices：类型、范围、可选值三类非法都拦。

    只看 `params`：生效值已经被 `config_builder` 夹进合法区间了，靠它查不出「填了 99999」。
    """
    from . import registries

    for spec in field_table.FIELDS:
        key = str(spec["key"])
        if key not in params:
            continue
        field = _FIELDS.get(key) or schema.Field(spec)
        raw = params.get(key)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if field.min is not None or field.max is not None:
            number = _to_num(raw)
            if number is None:
                out.append({"level": "error", "field": key,
                            "text": f"{field.label} 要填数字，收到的是 {raw!r}。",
                            "fix": "改成数字（小数用 0.5 这种写法）。"})
                continue
            if field.min is not None and number < float(field.min):
                out.append({"level": "error", "field": key,
                            "text": f"{field.label} 最小 {field.min}，现在是 {raw}。",
                            "fix": f"改成 {field.min} 或更大。"})
            if field.max is not None and number > float(field.max):
                out.append({"level": "error", "field": key,
                            "text": f"{field.label} 最大 {field.max}，现在是 {raw}。",
                            "fix": f"改成 {field.max} 或更小。"})
        options = field.options()
        if not options:
            continue
        # 注册表没导进来时静态清单可能不全（比如显存档），不拿它当判据
        if field.reg and not field.choices and registries.origin() != "registry":
            continue
        if field.type == "enum":
            if str(raw) not in options:
                out.append({"level": "error", "field": key,
                            "text": f"{field.label} 的取值 {raw!r} 不在可选项里。",
                            "fix": "从下拉里选一个：" + "、".join(options[:6]) + "…"})
        elif field.type == "multienum":
            bad = [x for x in pylit.as_text_list(raw) if x not in options]
            if bad:
                out.append({"level": "error", "field": key,
                            "text": f"{field.label} 里有不认识的值：{'、'.join(bad)}",
                            "fix": "只从这些里选：" + "、".join(options)})


def _to_num(raw):
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _field_rules(params, effective, out) -> None:
    """单字段的范围 / 必填 / 可选值。"""
    _range_rules(params, out)
    steps = _int(_val("steps", params, effective), 0)
    if steps <= 0:
        out.append({"level": "error", "field": "steps", "text": f"总步数必须是正整数，现在是 {steps}。",
                    "fix": "填一个 > 0 的步数（试跑 20–30，正式 1000+）。"})
    grad_acc = _int(_val("gradAcc", params, effective), 1)
    if grad_acc < 1:
        out.append({"level": "error", "field": "gradAcc", "text": "梯度累积必须 >= 1。",
                    "fix": "改成 1（不累积）或更大。"})
    lr = pylit.as_float(_val("lr", params, effective), 0.0)
    if lr <= 0:
        out.append({"level": "error", "field": "lr", "text": f"学习率必须为正，现在是 {lr}。",
                    "fix": "LoRA 常用 1e-4；LoKr/LoHa 2e-4；full 5e-5。"})
    dim = _int(_val("dim", params, effective), 0)
    if dim <= 0:
        out.append({"level": "error", "field": "dim", "text": "DIM 必须是正整数。",
                    "fix": "LoRA 常用 8–64；LoKr 用 10000。"})
    log_every = _int(_val("logEvery", params, effective), 1)
    if log_every <= 0:
        out.append({"level": "error", "field": "logEvery", "text": "日志间隔必须 > 0。",
                    "fix": "改成 1–10。"})
    size = effective.get("SAMPLE_SIZE") or (0, 0)
    try:
        h, w = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError):
        h, w = 0, 0
    if not (64 <= h <= 2048 and 64 <= w <= 2048):
        out.append({"level": "error", "field": "sampleW",
                    "text": f"SAMPLE_SIZE 不合法：({h}, {w})，允许 64–2048。",
                    "fix": "把采样宽高改成 64–2048 之间（常用 1024×1024）。"})
    elif h % 8 or w % 8:
        out.append({"level": "warn", "field": "sampleW",
                    "text": f"采样尺寸 ({w}×{h}) 不是 8 的倍数，VAE 会自己补边。",
                    "fix": "改成 8 的倍数。"})
    formats = effective.get("EXPORT_FORMATS") or ()
    if not tuple(formats):
        out.append({"level": "warn", "field": "exportFormats",
                    "text": "没有选任何导出格式：训完只有 checkpoint，拿不到能直接用的权重。",
                    "fix": "至少选 comfy 或 lycoris（full 微调选 merged）。"})
    out_dir = _text(_val("outDir", params, effective))
    if not out_dir:
        out.append({"level": "error", "field": "outDir", "text": "输出根目录还没填。",
                    "fix": "填一个目录（面板会在这下面按 run 名建子目录）。"})
    resume = _text(_val("resume", params, effective))
    if resume and resume.lower() != "latest" and not Path(resume).exists():
        out.append({"level": "warn", "field": "resume",
                    "text": f"续训目录不存在：{resume}",
                    "fix": "改成存在的 checkpoint 目录，或留空从头训。"})
    te_pinned = pylit.as_text(_val("tePinned", params, effective), "auto")
    if te_pinned == "on":
        ram = total_ram_gb()
        out.append({"level": "warn", "field": "tePinned",
                    "text": "强制打开文本编码器的锁页内存：主机内存不足时会在构建编码器阶段失败，"
                            f"报错还会伪装成显存不足（本机内存 {ram:.0f} GiB）。" if ram
                            else "强制打开文本编码器的锁页内存可能导致构建阶段失败。",
                    "fix": "留 auto 让面板按主机内存判；跑通了再考虑强制开。"})
    # 上游 README 的 host RAM 表：流式档出样图时要把 15.6 GiB 的编码器整体载入主机内存，
    # 构建阶段按文档约需 32 GiB。但 2026-11 起 `offload/weights/memory.py:pin_safe` 会
    # 把锁页分配失败降级成可分页内存（慢一点、不崩），实测 31 GiB 主机 + 8 GB 卡开采样
    # 一路跑通（2048²、8 步、cfg 3 都出图了），所以这里只提示一句，不拦。
    sample_every = pylit.as_int(_val("sampleEvery", params, effective), 0)
    memory = pylit.as_text(_val("memory", params, effective), "auto")
    if sample_every > 0 and memory not in ("ckpt-resident", "manual"):
        ram = total_ram_gb()
        if ram and ram < 32:
            out.append({"level": "info", "field": "sampleEvery",
                        "text": f"主机内存 {ram:.0f} GiB，比上游文档的 32 GiB 少一点："
                                "出图那一步要临时把文本编码器整体搬进主机内存，锁页预算不够会"
                                "自动降级成可分页内存——训练不崩，只是那一步慢一些。"
                                "实测这个组合能出图。",
                        "fix": "想更快就把「latent 缓存」「文本缓存」都设成 offline，"
                               "让编码器在那一步之外不常驻；尺寸压在 1024 附近也更省。"})


def _combo_rules(params, effective, out, algo, memory, base_precision, optimizer, optim_state) -> None:
    """两个下拉互相冲突时的拦截（对齐 knobs.validate 的判据）。"""
    if optimizer != "adamw" and optim_state in ("stream", "cpu"):
        out.append({
            "level": "error", "field": "optimState",
            "text": f"「优化器状态」设成了 {optim_state}，但只有 adamw 能把状态放主机内存；"
                    f"OPTIMIZER={optimizer} 的状态必须留在显存，训练器会在加载完底模后拒绝启动。",
            "fix": "改成 gpu（LoRA 的状态很小，通常多占不到 200 MB），或把优化器换回 adamw。",
        })
    if optimizer in _GPU_STATE_ONLY and optim_state == "auto" and memory in _fused_profiles():
        out.append({
            "level": "error", "field": "memory",
            "text": f"OPTIMIZER={optimizer} 需要自己的显存状态，而显存档「{memory}」把优化器状态"
                    "放到主机内存（optim_state=stream）。",
            "fix": "把显存档改成 ckpt-resident（常驻），或把「优化器状态位置」改成 gpu。",
        })
    if optimizer == "muon" and memory in _fused_profiles():
        out.append({
            "level": "error", "field": "memory",
            "text": f"OPTIMIZER=muon 需要逐参数的 step，而显存档「{memory}」开着 fused_step。",
            "fix": "显存档改 ckpt-resident（muon 的官方默认档）。",
        })
    budget = pylit.as_text(_val("tokenBudget", params, effective), "estimate")
    text_cache = pylit.as_text(_val("textCache", params, effective), "online")
    if budget == "exact" and text_cache != "offline":
        out.append({
            "level": "error", "field": "tokenBudget",
            "text": "组批预算选了「按缓存精确算」（exact），但文本缓存不是 offline：精确算要读缓存里的真实长度。",
            "fix": "把「文本缓存」改成 offline（先跑一次文本编码），或把预算来源改回 estimate。",
        })
    text_device = pylit.as_text(_val("textDevice", params, effective), "")
    if text_cache == "off" and text_device == "cpu":
        out.append({
            "level": "error", "field": "textDevice",
            "text": "文本编码器放 cpu 时文本缓存必须是 offline（否则每步都要在 CPU 上重编）。",
            "fix": "把「文本缓存」改成 offline，或把编码器设备留空。",
        })
    if base_precision in _QUANT_PRECISIONS and algo == "full":
        out.append({
            "level": "error", "field": "basePrecision",
            "text": f"底模精度 {base_precision} 是给冻结底模用的；全量微调要更新底模权重，装不下也训不动。",
            "fix": "改成 compute（全量微调），或把算法换成 LoRA/LoKr 之类。",
        })
    adapter_mode = pylit.as_text(_val("adapterMode", params, effective), "bypass")
    if base_precision in _QUANT_PRECISIONS and adapter_mode == "merge":
        out.append({
            "level": "error", "field": "adapterMode",
            "text": "底模量化时只能用 bypass：merge 要往量化权重里合并，数值上不成立。",
            "fix": "把「适配器加载方式」改回 bypass。",
        })
    loss = pylit.as_text(_val("loss", params, effective), "mse")
    if loss == "masked_mse":
        out.append({
            "level": "error", "field": "loss",
            "text": "masked_mse 需要逐 token 的 loss mask，训练器会直接拒绝。",
            "fix": "换成 mse / huber / l1。",
        })
    if algo == "full":
        formats = tuple(effective.get("EXPORT_FORMATS") or ())
        if formats and "merged" not in formats:
            out.append({
                "level": "info", "field": "exportFormats",
                "text": "全量微调的产物是整份底模，导出格式一般是 merged。",
                "fix": "把导出格式改成 merged。",
            })
        if memory != "ckpt-resident":
            out.append({
                "level": "info", "field": "memory",
                "text": "全量微调的官方默认显存档是 ckpt-resident（algo_full.py）。",
                "fix": "显存不够就换 LoRA，而不是把全量微调压到 minimal/balanced。",
            })
    te_quant = pylit.as_text(_val("teQuant", params, effective), "compute")
    if te_quant in ("fp8_compute", "mxfp8"):
        out.append({
            "level": "info", "field": "teQuant",
            "text": f"文本编码器 {te_quant} 需要 fp8 GEMM（sm89+，40 系 / H100 以上）。",
            "fix": "旧卡用 int8 或 fp8（只量化权重）。",
        })
    compile_mode = pylit.as_text(_val("compile", params, effective), "off")
    if compile_mode != "off":
        out.append({
            "level": "info", "field": "compile",
            "text": f"编译范围 {compile_mode}：第一次命中新形状会先卡一段（tune 阶段）。",
            "fix": "先跑通再开；Windows 上建议留 off。",
        })


def _resource_rules(params, effective, out, algo, memory, precision) -> None:
    """资源类告警只由后端出（前端不重复判断）。"""
    vram = _VRAM_MB
    if vram:
        gb = vram / 1024
        if algo == "full" and gb < 10:
            out.append({
                "level": "error", "field": "algo",
                "text": f"这张卡 {gb:.1f} GB：全量微调的常驻量装不下（参数 + 梯度 + 优化器状态）。",
                "fix": "换成 LoRA / LoKr（8 GB 上能跑），或用 24 GB 以上的卡训全量。",
            })
        if memory == "auto" and gb < 10:
            out.append({
                "level": "warn", "field": "memory",
                "text": f"这张卡 {gb:.1f} GB，显存档选 auto：planner 会按它测到的显存挑档，"
                        "实测在 8 GB 上会被挑成 16 GB 那一档然后 OOM。",
                "fix": "直接把显存档改成 minimal（8 GB 档，VAE 走 offload + tile）。",
            })
        if memory == "balanced" and gb < 12:
            out.append({
                "level": "warn", "field": "memory",
                "text": f"balanced 是 24 GB 那一档（vram_24g.py）；点火时若你没明确选过显存档，"
                        f"面板会自动换成 minimal。实测在这张 {gb:.1f} GB 上"
                        "能跑：768² 3.07 s/步（minimal 3.30），峰值 4.59 GiB，但采样时余量只剩约 3.4 GiB。",
                "fix": "想快 8% 就用它；采样那一步余量偏小（约 3.4 GiB），尺寸压在 1024 "
                       "以下最稳——真撞了会自动缩一档重试，不会把整条 run 弄死。",
            })
        te_mem = _text(_val("teMemory", params, effective))
        if gb < 10 and te_mem in ("stream", "resident", "ring"):
            out.append({
                "level": "warn", "field": "teMemory",
                "text": f"这张卡 {gb:.1f} GB：文本编码器放显存会和 DiT 的流式权重、"
                        "kernel 探测工作区抢同一块显存，实测在第一个 step 之前就 cuMemAlloc 失败。",
                "fix": "驻留改成「放主机内存」；真要试 stream，训练器会按预算把它降回主机内存并打警告。",
            })
        if precision == "bf16" and gb < 6:
            out.append({"level": "warn", "field": "precision",
                        "text": "这张卡显存很小，bf16 可能不如 fp16 + fp16_fix 稳。",
                        "fix": "把训练精度改 fp16（面板会自动带 fp16 修正）。"})
    out_dir = _text(_val("outDir", params, effective))
    free = _disk_free_gb(Path(out_dir) if out_dir else layers.REPO)
    if 0 <= free < 5:
        out.append({
            "level": "warn", "field": "outDir",
            "text": f"输出盘只剩 {free:.1f} GB。导出按保存间隔累积，余量不够时训练会在写盘那一刻中断。",
            "fix": "先清盘，或把保存间隔调大、关掉「每次保存顺便导出」。",
        })
    if not vram:
        out.append({"level": "info", "field": "",
                    "text": "读不到显存读数：显存档是否装得下这一项没判（由训练器兜底）。"})


# ------------------------------------------------------------------ 深校验


def deep_check(config_text: str, timeout: int = 180) -> list[dict]:
    """把生成的配置落盘，让训练器自己跑一遍 `check`（判据的唯一真相）。"""
    out: list[dict] = []
    try:
        layers.PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        path = layers.PREVIEW_DIR / "config.py"
        path.write_text(config_text, encoding="utf-8")
    except OSError as exc:
        return [{"level": "error", "field": "", "text": f"写不下预览配置：{exc}",
                 "fix": "检查 webui/.preview 目录权限。"}]
    python = layers.REPO / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        python = Path(sys.executable)
    try:
        run = subprocess.run(
            [str(python), "-m", "kohakumoss.cli.config.main", "check", str(path)],
            cwd=str(layers.REPO), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return [{"level": "error", "field": "",
                 "text": f"训练器校验超过 {timeout} 秒没有返回（多半是环境卡住，不是配置写错）。",
                 "fix": f"手动跑 .venv\\Scripts\\python.exe -m kohakumoss.cli.config.main check {path}"}]
    except Exception:  # noqa: BLE001 - 起子进程失败要如实回报，不能吞
        return [{"level": "error", "field": "", "text": traceback.format_exc(limit=2),
                 "fix": "看服务端日志；面板本身还没跑起来。"}]
    text = ((run.stdout or "") + (run.stderr or "")).strip()
    if run.returncode == 0:
        return [{"level": "ok", "field": "",
                 "text": "训练器校验通过：旋钮名、类型和路径都认。", "fix": ""}]
    lines = [line.strip(" -") for line in text.splitlines() if line.strip()]
    for line in lines[-8:] or [f"check 退出码 {run.returncode}，没有输出。"]:
        out.append({"level": "error", "field": "", "text": line,
                    "fix": "按这句改；它来自训练器自己的 knobs.validate。"})
    return out
