"""面板字段表（纯数据，无逻辑）：`/api/schema` 的唯一真相。

一个字段 = 一行 `F(...)`。**不写默认值**：默认值来自 `layers.fold()`（层栈）+
`layers.SCRIPT_DEFAULTS`（训练脚本自己的兜底），`fields.py` 只声明「值该往哪写」。

字段键含义（`schema.Field` 升格后同名可取属性）：

| 键 | 语义 |
|---|---|
| `key` | 面板字段键（前端 `params` 的键） |
| `knob` | 写到哪个旋钮；空串 = 纯面板字段，不生成任何一行 |
| `type` | `panel/path/text/str/int/float/bool/enum/multienum/size/pair/csv_int/betas/kv/tags` |
| `dict_key` | 不是独立旋钮，而是某个字典旋钮里的一个键（`TEXT_ENCODE.memory`） |
| `reg` | 选项来自 `registries`；`choices` 是静态清单（二选一） |
| `fallback` | 层和脚本都没给这个键时的展示值（只影响显示，不影响生成） |
| `show_if` | 不成立即隐藏，**隐藏 = 不写**（保证生成确定性） |
| `always` | 等于默认也照写（I2 白名单，见 `ALWAYS`) |
| `write` | 生成模板；缺省按 knob/type 推断 |
| `value_map` | 表单值 -> 写出的值；映射到 `None` 表示「这一项不写」 |

`ALWAYS`（硬白名单，AUDIT I2）：WEIGHTS / DATASETS / OUTPUT_DIR / RUN_NAME / OVERLONG /
LOG_EVERY / SAVE_MINUTES / SAMPLE_SIZE / KEEP_LAST / EXPORT_FORMATS / VALIDATE_EVERY。
其余字段一律「没改就不写」。

`METRICS_EVERY` 不在白名单里（B3）：面板「留空」的语义是**跟随 LOG_EVERY**，渲染成
`METRICS_EVERY = 0` 会被训练器判非法（只接受 `None` 或 `int > 0`），所以 0 一律不写。
"""

from __future__ import annotations

__all__ = [
    "ALWAYS",
    "CAPTION_NOTE",
    "FIELDS",
    "GROUPS",
    "KV_KNOBS",
    "MULTI_FIELDS",
    "SIMPLE_CHOICES",
    "SIMPLE_DEFAULTS",
    "SIMPLE_GROUPS",
    "SIMPLE_HELP",
    "SIMPLE_LABELS",
    "SIMPLE_LOCKS",
    "SIMPLE_MIRROR",
    "SIMPLE_PROMPT",
    "SLIDER_FIELDS",
    "SLIDER_GROUPS",
    "SLIDER_GROUP_KEYS",
    "SLIDER_SIMPLE_GROUPS",
    "SL_KEYS",
    "field_map",
    "simple_spec",
]

# 分组：按「一次训练要决定的顺序」排，order 就是页面上的顺序。
GROUPS: list[dict] = [
    {"key": "model", "name": "权重与形态", "desc": "读哪个底模、哪种形态，编码器与 VAE 在哪", "order": 1},
    {"key": "data", "name": "数据与尺寸", "desc": "数据集、分辨率规划、解码与扫描", "order": 2},
    {"key": "cache", "name": "字幕与缓存", "desc": "字幕渲染规则与 latent / text 缓存键", "order": 3},
    {"key": "adapter", "name": "适配器", "desc": "算法、目标层、秩与 LyCORIS 参数", "order": 4},
    {"key": "objective", "name": "目标与批次", "desc": "组批、超长处理、损失与时间步", "order": 5},
    {"key": "optim", "name": "优化与调度", "desc": "优化器、学习率、日程与裁剪", "order": 6},
    {"key": "memory", "name": "精度与显存", "desc": "精度、显存档位、内核与 manual 细旋钮", "order": 7},
    {"key": "sample", "name": "采样与验证", "desc": "训练中出图与 val_loss", "order": 8},
    {"key": "io", "name": "保存与导出", "desc": "步数节奏、保存与导出格式", "order": 9},
    {"key": "runtime", "name": "运行与工程", "desc": "日志、并行、种子、残差流压制", "order": 10},
]

ALWAYS: frozenset[str] = frozenset({
    "WEIGHTS", "DATASETS", "OUTPUT_DIR", "RUN_NAME", "OVERLONG", "LOG_EVERY",
    "SAVE_MINUTES", "SAMPLE_SIZE", "KEEP_LAST", "EXPORT_FORMATS",
    "VALIDATE_EVERY",
})

# KV 控件承载的旋钮 -> 取值类型。多键字段（dataKnobs/engineKnobs/cacheKeys/slKnobs/
# manualKnobs）按这张表把表单里的字符串归一成正确的 Python 类型。
KV_KNOBS: dict[str, str] = {
    "ARCH_OVERRIDES": "dict",
    "PLANNER_KWARGS": "dict",
    "KERNELS": "dict",
    "DATA_RESCAN": "bool_or_text",
    "DATA_SCAN_WORKERS": "int",
    "DATA_WAIT": "float",
    "CACHE_DIR": "path",
    "LATENT_ENCODER_ID": "str",
    "TEXT_ENCODER_ID": "str",
    "LATENT_DRAW": "str",
    # MEMORY_PROFILE="manual" 的八个细旋钮：空 = 不设置（None）
    "CHECKPOINT": "str_or_none",
    "STREAM": "str_or_none",
    "STREAM_RESIDENT": "int_or_none",
    "PINNED": "bool_or_none",
    "ACT_OFFLOAD": "bool_or_none",
    "OPTIM_STATE": "str_or_none",
    "GRAD_OFFLOAD": "bool_or_none",
    "FUSED_STEP": "bool_or_none",
    # 残差流压制插件的数值档
    "SL_WEIGHT": "float",
    "SL_TARGET": "float",
    "SL_SPEED": "str",
    "SL_STRIDE": "int",
    "SL_PROBE": "int",
    "SL_RMS": "str",
    "SL_RMS_TARGET": "float",
    "SL_SKIP": "str",
    "SL_QMC": "str",
    "SL_EMA": "float",
}

# 由「一个 KV 控件承载多个键」的字段：key -> 允许出现的旋钮
MULTI_FIELDS: dict[str, tuple[str, ...]] = {
    "dataKnobs": ("DATA_RESCAN", "DATA_SCAN_WORKERS", "DATA_WAIT"),
    "engineKnobs": ("ARCH_OVERRIDES", "PLANNER_KWARGS"),
    "cacheKeys": ("CACHE_DIR", "LATENT_ENCODER_ID", "TEXT_ENCODER_ID", "LATENT_DRAW"),
    "manualKnobs": (
        "CHECKPOINT", "STREAM", "STREAM_RESIDENT", "PINNED",
        "ACT_OFFLOAD", "OPTIM_STATE", "GRAD_OFFLOAD", "FUSED_STEP",
    ),
}

# 残差流压制：streamLora='on' 时整块写出（关掉时连 import 都不出现）。
# 这 10 个旋钮只在 stream_lora 插件里，`scripts/train/moss.py` 不声明它们
# （`knobs.KNOWN` 认得，但没有脚本默认值），所以默认值由面板给（沿用旧面板的档位）。
SL_KEYS: tuple[str, ...] = (
    "SL_WEIGHT", "SL_TARGET", "SL_SPEED", "SL_STRIDE", "SL_PROBE",
    "SL_RMS", "SL_RMS_TARGET", "SL_SKIP", "SL_QMC", "SL_EMA",
)
SL_DEFAULTS: dict = {
    "SL_WEIGHT": 0.45,
    "SL_TARGET": 0.5,
    "SL_SPEED": "fast",
    "SL_STRIDE": 2,
    "SL_PROBE": 0,
    "SL_RMS": "off",
    "SL_RMS_TARGET": 39.0,
    "SL_SKIP": "block0",
    "SL_QMC": "on",
    "SL_EMA": 0.05,
}

CAPTION_NOTE = "字幕模板的键（keep / keep_first / group_dropout …）只有 CAPTION 支持时才生效"

# ---------------------------------------------------------------- 简单档
# 面板顶部「简单 / 高级」两档里简单档的清单：只露这几组字段（权重格式与底模路径在
# 顶部那张卡里，不在这里）。没露出来的字段不是删掉：值沿用高级档里的，没动过就是
# 层默认。五个表：
#   locks    简单档锁死的值——露出来的显示成只读，没露出来的直接按这个值写
#   defaults 这一项没在高级档动过时简单档给的值（动过就保留动过的）
#   choices  简单档收窄的选项
#   mirror   一个输入同时写两个键（run 名 = 导出文件名前缀）
#   labels / help  简单档里的叫法与说明

SIMPLE_PROMPT = (
    "a character standing in a garden, anime illustration"
)

SIMPLE_GROUPS: list[dict] = [
    {
        "key": "s-data", "name": "数据与尺寸", "order": 1,
        "desc": "数据集在哪、什么格式、训练多大、每批多少 token、缓存与标签怎么打",
        "fields": ["dataset", "source", "targetSize", "maxTokens", "latentCache",
                   "captionShuffle", "captionKeepFirst"],
    },
    {
        "key": "s-train", "name": "训练", "order": 2,
        "desc": "步数、秩、学习率、日程、显存挡位与精度",
        "fields": ["steps", "dim", "alpha", "dora", "lr", "optimizer", "scheduleMode",
                   "warmup", "memory", "precision", "basePrecision"],
    },
    {
        "key": "s-sample", "name": "训练中出图", "order": 3,
        "desc": "隔多少步出一张、什么尺寸、什么提示词",
        "fields": ["sampleOn", "sampleEvery", "sampleW", "sampleH", "sampleSteps",
                   "sampleSeeds", "samplePrompt"],
    },
    {
        "key": "s-io", "name": "保存与日志", "order": 4,
        "desc": "run 名、存盘节奏、续训、导出与日志",
        "fields": ["runName", "saveEvery", "keepLast", "resume", "exportFormats",
                   "keepCheckpoints", "logEvery", "metricsEvery", "logger"],
    },
]

SIMPLE_LOCKS: dict = {
    "optimizer": "adamw",     # 露出来，只读
    "batching": "tokens",     # 不露，只显示每批 token 上限
    "saveMinutes": 0.0,       # 不露，简单档只按步数保存
}

SIMPLE_DEFAULTS: dict = {
    "keepLast": 1,
    "keepCheckpoints": True,
    "logEvery": 1,
    "metricsEvery": 1,
    "logger": "console",
    "samplePrompt": SIMPLE_PROMPT,
}

SIMPLE_CHOICES: dict = {"source": ["folder", "kohya"]}

SIMPLE_MIRROR: dict = {"runName": "exportName"}

SIMPLE_LABELS: dict = {
    "steps": "训练步数（总步数）",
    "source": "数据集格式",
    "runName": "run 名称 / 导出前缀",
}

SIMPLE_HELP: dict = {
    "optimizer": "简单档锁死 adamw；换别的优化器切到高级档",
    "runName": "run 目录名和导出文件名前缀用同一个；留空=时间戳",
    "keepLast": "checkpoints/ 里最多留几份续训快照；0 = 全留",
}


def simple_spec() -> dict:
    """`/api/schema` 里下发的简单档清单（前端渲染简单面板用）。"""
    groups = [{**group, "fields": list(group["fields"])} for group in SIMPLE_GROUPS]
    return {
        "groups": groups,
        "locks": dict(SIMPLE_LOCKS),
        "defaults": dict(SIMPLE_DEFAULTS),
        "choices": {k: list(v) for k, v in SIMPLE_CHOICES.items()},
        "mirror": dict(SIMPLE_MIRROR),
        "labels": dict(SIMPLE_LABELS),
        "help": dict(SIMPLE_HELP),
        "slider": {
            "groups": [{**group, "fields": list(group["fields"])} for group in SLIDER_SIMPLE_GROUPS],
            "locks": {},
            "defaults": {},
            "choices": {},
            "mirror": {},
            "labels": {},
            "help": {},
        },
    }


def F(key: str, knob: str, group: str, label: str, type_: str = "text", **kw) -> dict:
    """一条字段声明。`always` 由白名单推导，不允许逐字段手写。"""
    spec = {"key": key, "knob": knob, "group": group, "label": label, "type": type_}
    spec.update(kw)
    spec["always"] = bool(knob) and knob in ALWAYS and bool(spec.get("always", True))
    return spec


def _in(key: str, *values: str) -> dict:
    return {"key": key, "op": "in", "value": list(values)}


def _eq(key: str, value) -> dict:
    return {"key": key, "op": "eq", "value": value}


def _truthy(key: str) -> dict:
    return {"key": key, "op": "truthy", "value": True}


_NOT_FULL = {"key": "algo", "op": "ne", "value": "full"}
_HAS_WEIGHTS = _in("weightMode", "pipeline", "comfy")
_NEEDS_PATHS = _in("weightMode", "comfy")

FIELDS: list[dict] = [
    # ------------------------------------------------------------ 炼制模式（醒目开关，顶部卡片）
    F("trainMode", "", "model", "炼制模式", "enum",
      choices=["lora", "slider"], fallback="lora",
      help="lora=普通 LoRA 炼制（原参数页）；slider=通用概念滑块炼制（参数页整体切换成滑块参数）。"
           "只切换面板与生成的 config，不改动已填的其他值"),
    # ------------------------------------------------------------ 权重与形态
    F("weightMode", "", "model", "权重形态", "enum",
      choices=["pipeline", "comfy"], fallback="pipeline", required=True,
      help="pipeline=完整官方目录（含 transformer/ text_encoder/ vae/）；"
           "comfy=Comfy 文件夹（diffusion model / clip / vae 三个 .safetensors 放一个子文件夹）"
           "或单个 unet*.safetensors"),
    F("weights", "WEIGHTS", "model", "底模路径", "path", required=True,
      help="pipeline 形态填目录；comfy 形态填 comfymodels 下的子文件夹（三个文件放一起），"
           "也接受单个 unet-*.safetensors 文件"),
    F("variant", "VARIANT", "model", "权重版本", "enum", reg="variant",
      show_if=_in("weightMode", "pipeline"),
      help="base=基座；sft=已做 SFT 的权重（文本编码器请指回 base 目录）。"
           "只在 pipeline 形态下选；comfy 形态由文件夹里的 diffusion model 决定，这一栏不出现"),
    F("textEncoder", "TEXT_ENCODER", "model", "文本编码器", "path",
      show_if=_NEEDS_PATHS, required=True, write="model_path",
      help="comfy 形态：由底模文件夹里的 clip 解析（表单不单独填）；"
           "clip 单文件旁边要有 config.json 与词表"),
    F("vaeFile", "VAE", "model", "VAE", "path", show_if=_NEEDS_PATHS, required=True,
      write="model_path",
      help="comfy 形态：由底模文件夹里的 VAE 解析（表单不单独填）；目录或单个 .safetensors 都认"),
    F("teMemory", "TEXT_ENCODE", "model", "文本编码器驻留", "enum", reg="te_memory",
      dict_key="memory", fallback="resident", show_if=_HAS_WEIGHTS,
      help="auto=训练器按显存预算挑（挑不下就放主机）；stream=层环流（上游文档里叫 ring，两个名字等价）；offload=整块逐次搬运；cpu/off=不驻留，全放主机内存——8 GB 卡只有这一档不会在第一个 step 前 cuMemAlloc 失败"),
    F("teQuant", "TEXT_ENCODE", "model", "文本编码器量化档", "enum", reg="quant",
      dict_key="precision", fallback="compute", show_if=_HAS_WEIGHTS,
      help="compute=不量化；int8/fp8=只量化权重；fp8_compute/mxfp8=fp8 GEMM（sm89+）"),
    F("teDtype", "TEXT_ENCODE", "model", "文本编码器 dtype", "enum",
      choices=["auto", "bf16", "fp16"], dict_key="dtype", fallback="auto",
      show_if=_HAS_WEIGHTS,
      help="与量化档是两件事：dtype 是权重/激活的浮点格式"),
    F("teAhead", "TEXT_ENCODE", "model", "编码器预取批数", "int", dict_key="ahead",
      fallback=1, min=0, max=64, show_if=_HAS_WEIGHTS,
      help="在线缓存时每次编码几批（越大越占显存）"),
    F("teBatch", "TEXT_ENCODE", "model", "编码器批大小", "int", dict_key="batch",
      fallback=32, min=1, max=512, advanced=True, show_if=_HAS_WEIGHTS,
      help="每次 kernel 调用几条提示词"),
    F("teMaxTokens", "TEXT_ENCODE", "model", "编码器单次 token 上限", "int",
      dict_key="max_tokens", fallback=16384, min=256, advanced=True, show_if=_HAS_WEIGHTS,
      help="每次 kernel 调用的 token 上限；8 GB 档给 8192"),
    F("teStreamResident", "TEXT_ENCODE", "model", "编码器环槽数", "int",
      dict_key="stream_resident", fallback=2, min=1, max=8, advanced=True,
      show_if={"key": "teMemory", "op": "eq", "value": "stream"},
      help="stream 时同时驻留几层"),
    F("tePinned", "TEXT_ENCODE", "model", "编码器锁页内存", "enum",
      choices=["auto", "on", "off"], dict_key="pinned", fallback="auto",
      value_map={"on": True, "off": False, "auto": None}, advanced=True,
      show_if=_HAS_WEIGHTS, help="auto=按主机内存判；强制开会伪装成显存不足"),
    F("vaeMemory", "VAE_ENCODE", "model", "VAE 驻留", "enum", reg="vae_memory",
      dict_key="memory", fallback="resident", show_if=_HAS_WEIGHTS,
      help="resident=常驻显存；offload/stream=按需搬运；auto=训练器决定"),
    F("vaeTile", "VAE_ENCODE", "model", "VAE 分块解码", "bool", dict_key="tile",
      fallback=False, show_if=_HAS_WEIGHTS, help="大图 OOM 时装；分辨率小时关掉更快"),
    F("vaeAhead", "VAE_ENCODE", "model", "VAE 预取批数", "int", dict_key="ahead",
      fallback=1, min=0, advanced=True, show_if=_HAS_WEIGHTS),
    F("vaeDtype", "VAE_DTYPE", "model", "VAE 精度", "enum", reg="dtype", fallback="auto",
      show_if=_HAS_WEIGHTS),
    F("textDevice", "TEXT_DEVICE", "model", "文本编码器设备", "text", fallback="",
      advanced=True, show_if=_HAS_WEIGHTS,
      help='留空=跟训练设备；"cpu" 只允许配 TEXT_CACHE="offline"'),

    # ------------------------------------------------------------ 数据与尺寸
    F("dataset", "DATASETS", "data", "数据集路径", "path", required=True, write="datasets",
      help="训练图所在目录；kohya 结构带 N_name/ 前缀也可以（改「数据集结构」）"),
    F("source", "DATASETS", "data", "数据集结构", "enum", reg="source", write="datasets",
      help="folder=一层层扫；kohya=按 N_name 读重复次数；jsonl/parquet/webdataset/moss_shard=打包数据集"),
    F("resolutionMode", "RESOLUTION_MODE", "data", "分辨率模式", "enum", reg="resolution",
      help="resize=按面积缩放并保持原比例；bucket/square_crop 见文档"),
    F("targetSize", "TARGET_AREA", "data", "目标尺寸", "size", write="area",
      help='形如 "1024,1024"（宽×高）；训练器只收面积，宽高记在配置注释里供回填。缓存的 latent 是按面积编的：改了面积要么按新尺寸重编一次（cache_latents），要么把「缓存」改成 online 边跑边建；面板会 warn 但不会拦你点火'),
    F("aspect", "ASPECT_RANGE", "data", "长宽比范围", "pair", fallback=(0.25, 4.0),
      advanced=True, help='形如 "0.33,3.0"'),
    F("sizeStep", "SIZE_STEP", "data", "尺寸步长", "int", fallback=16, min=8, max=128,
      advanced=True, help="像素必须是的倍数（VAE /8 × patchify 2）"),
    F("upscale", "UPSCALE", "data", "放大策略", "enum", reg="upscale", advanced=True,
      help="never=不放大小图；to_area=小图放大到目标面积"),
    F("batching", "BATCHING", "data", "组批方式", "enum", reg="batching",
      help="tokens=按 token 数贪心拼批；count=按张数；tokens_ffd=首尾填充"),
    F("maxTokens", "MAX_TOKENS", "data", "每批 token 上限", "int", min=256,
      show_if={"key": "batching", "op": "ne", "value": "count"},
      help="每卡每批（图 + 文）联合 token；显存档会给更保守的数。8 GB 卡实测：4608 = 两张 768²，和 2560（一张）同速（3.30 s/步 vs 3.30 s/步），只多 0.03 GiB；再抬到 6144 反而翻倍慢（5.7 s/步）——贪心拼批拼不下就会退化。默认就是按这张卡的实测值填的"),
    F("batchSize", "BATCH_SIZE", "data", "每批张数", "int", fallback=4, min=1,
      show_if=_eq("batching", "count")),
    F("overlong", "OVERLONG", "data", "超长样本处理", "enum", reg="overlong",
      help="drop=丢整条；drop_tokens=随机裁掉超出的图 token；truncate_text=只截字幕"),
    F("maxSamples", "MAX_SAMPLES", "data", "每批样本数上限", "int", fallback=0, min=0,
      help="0=不限（pipeline 并行需要 > 0）"),
    F("tokenBudget", "TOKEN_BUDGET", "data", "组批预算来源", "enum", reg="token_budget",
      help="estimate=按字幕字符估算；render=逐条真渲染；exact=只读缓存的真实长度"),
    F("crop", "CROP", "data", "裁剪方式", "enum", reg="crop",
      help="center=居中裁；random=随机裁（离线 latent 缓存必须 center）"),
    F("flip", "FLIP", "data", "水平翻转增强", "bool"),
    F("background", "BACKGROUND", "data", "透明图底色", "enum", reg="background"),
    F("resample", "RESAMPLE", "data", "缩放滤镜", "enum", reg="resample", advanced=True),
    F("numWorkers", "NUM_WORKERS", "data", "加载进程数", "int", fallback=4, min=0, max=32,
      help="0=主进程加载；Windows 上过大会抢内存"),
    F("prefetch", "PREFETCH", "data", "预取批数", "int", fallback=2, min=0, max=16,
      advanced=True),
    F("pinMemory", "PIN_MEMORY", "data", "锁页内存", "bool", fallback=True, advanced=True,
      help="异步 H2D 拷贝用；主机内存吃紧时关掉"),
    F("maxTextTokens", "MAX_TEXT_TOKENS", "data", "字幕 token 上限", "int", fallback=4096,
      min=64, help="规划时单条字幕最多算多少 token"),
    F("dataKnobs", "", "data", "扫描与缓存目录（KV）", "kv", write="multi", advanced=True,
      fallback={}, help="DATA_RESCAN / DATA_SCAN_WORKERS / DATA_WAIT，一个控件管这三个"),

    # ------------------------------------------------------------ 字幕与缓存
    F("latentCache", "LATENT_CACHE", "cache", "latent 缓存", "enum",
      choices=["off", "offline", "online"],
      help="offline=先编码好落盘（二次训练最快）；online=边训边编码。"
           "缓存在数据集目录的 cache/ 子目录里，一个数据集一套：换数据集就要重编一次"),
    F("textCache", "TEXT_CACHE", "cache", "文本缓存", "enum",
      choices=["off", "offline", "online"],
      help="同 latent 缓存：落在 <数据集>/cache/，换数据集要重编"),
    F("cacheDtype", "CACHE_DTYPE", "cache", "缓存精度", "enum",
      choices=["bf16", "fp8"], advanced=True),
    F("captionTemplate", "CAPTION", "cache", "字幕模板", "enum", reg="caption",
      dict_key="template", fallback="tags",
      help="tags=标签串；nl=自然语言；mix=混合；json=读 sidecar 的 json"),
    F("captionKeep", "CAPTION", "cache", "置顶字段", "tags", dict_key="keep",
      fallback=("artist",), advanced=True, help="这些字段的内容固定放最前面"),
    F("captionKeepFirst", "CAPTION", "cache", "固定前 N 个标签", "int", dict_key="keep_first",
      fallback=0, min=0, advanced=True, help="前 N 个标签不参与打乱"),
    F("captionShuffle", "CAPTION", "cache", "打乱标签", "bool", dict_key="shuffle",
      fallback=True),
    F("captionTagDropout", "CAPTION", "cache", "标签丢弃率", "float", dict_key="tag_dropout",
      fallback=0.0, min=0.0, max=1.0, step=0.01),
    F("captionGroupDropout", "CAPTION", "cache", "标签组分丢弃率", "float",
      dict_key="group_dropout", fallback=0.0, min=0.0, max=1.0, step=0.01, advanced=True,
      help="按 %% 分组的整组丢弃，比逐标签丢弃更狠"),
    F("captionVariants", "CAPTION_VARIANTS", "cache", "每图缓存字幕版本数", "int", fallback=4,
      min=1, max=32, help="缓存几份不同的打乱结果"),
    F("textDrop", "TEXT_DROP", "cache", "空提示词概率", "float", min=0.0, max=1.0, step=0.01,
      help="按这个概率换成空字幕（classifier-free 训练）"),
    F("textCharsPerToken", "TEXT_CHARS_PER_TOKEN", "cache", "字符/token 估算", "float",
      fallback=3.5, min=0.5, advanced=True),
    F("textOverheadTokens", "TEXT_OVERHEAD_TOKENS", "cache", "字幕模板开销 token", "int",
      fallback=12, min=0, advanced=True),
    F("cacheKeys", "", "cache", "缓存键与目录（KV）", "kv", write="multi", advanced=True,
      fallback={}, help="CACHE_DIR / LATENT_ENCODER_ID / TEXT_ENCODER_ID / LATENT_DRAW"),

    # ------------------------------------------------------------ 适配器
    F("algo", "ALGO", "adapter", "算法", "enum", reg="algo",
      help="lora/locon/loha/lokr/oft/boft/glora/ia3/dylora/tlora/full"),
    F("preset", "PRESET", "adapter", "目标层预设", "text", show_if=_NOT_FULL,
      help='attn / attn-mlp / full-block / all，可加 "+text-refiner" "+modulation" "+embed"，也可填 toml 路径'),
    F("dim", "DIM", "adapter", "秩 DIM", "int", min=1, max=1000000, show_if=_NOT_FULL,
      help="lokr 用 10000（分解秩由 factor 决定）；oft 这里是块大小"),
    F("alpha", "ALPHA", "adapter", "缩放 ALPHA", "float", min=0.0, show_if=_NOT_FULL),
    F("factor", "ALGO_KWARGS", "adapter", "LoKr 分解因子", "int", dict_key="factor",
      fallback=8, min=1, show_if=_eq("algo", "lokr"),
      help="官方默认 8；不是把 DIM 当秩用"),
    F("decomposeBoth", "ALGO_KWARGS", "adapter", "LoKr 双向分解", "bool",
      dict_key="decompose_both", fallback=False, show_if=_eq("algo", "lokr")),
    F("fullMatrix", "ALGO_KWARGS", "adapter", "LoKr 完整矩阵", "bool", dict_key="full_matrix",
      fallback=False, show_if=_eq("algo", "lokr"),
      help="True 走完整矩阵分解，和作者的 factor 分解不是一回事"),
    F("oftConstraint", "ALGO_KWARGS", "adapter", "OFT 约束", "float", dict_key="constraint",
      fallback=0.0, min=0.0, show_if=_in("algo", "oft", "boft"),
      help="非 0 时是另一种 OFT（COFT），语义会变"),
    F("oftRescaled", "ALGO_KWARGS", "adapter", "OFT 重标定", "bool", dict_key="rescaled",
      fallback=False, show_if=_in("algo", "oft", "boft")),
    F("useTucker", "ALGO_KWARGS", "adapter", "Tucker 分解", "bool", dict_key="use_tucker",
      fallback=False, advanced=True, show_if=_in("algo", "lora", "locon", "loha", "lokr")),
    F("useScalar", "ALGO_KWARGS", "adapter", "标量缩放", "bool", dict_key="use_scalar",
      fallback=False, advanced=True, show_if=_in("algo", "lora", "locon", "loha", "lokr")),
    F("rsLora", "ALGO_KWARGS", "adapter", "rsLoRA", "bool", dict_key="rs_lora",
      fallback=False, advanced=True, show_if=_in("algo", "lora", "locon"),
      help="缩放改成 1/sqrt(r)"),
    F("rankDropoutScale", "ALGO_KWARGS", "adapter", "秩丢弃缩放", "bool",
      dict_key="rank_dropout_scale", fallback=False, advanced=True,
      show_if=_in("algo", "lora", "locon", "loha", "lokr")),
    F("dora", "DORA", "adapter", "DoRA", "bool", show_if=_NOT_FULL),
    F("doraDetach", "DORA_DETACH", "adapter", "DoRA 分离权重范数", "bool", show_if=_truthy("dora")),
    F("loraplus", "LORAPLUS_RATIO", "adapter", "LoRA+ 上/下学习率比", "float", fallback=1.0,
      min=1.0, show_if=_NOT_FULL, help="1.0=关闭"),
    F("dropoutInput", "DROPOUT", "adapter", "输入 dropout", "float", dict_key="input",
      fallback=0.0, min=0.0, max=1.0, step=0.01, show_if=_NOT_FULL),
    F("dropoutRank", "DROPOUT", "adapter", "秩 dropout", "float", dict_key="rank",
      fallback=0.0, min=0.0, max=1.0, step=0.01, show_if=_NOT_FULL),
    F("dropoutModule", "DROPOUT", "adapter", "模块 dropout", "float", dict_key="module",
      fallback=0.0, min=0.0, max=1.0, step=0.01, show_if=_NOT_FULL),
    F("trainNorms", "TRAIN_NORMS", "adapter", "训练 norm 层", "bool", show_if=_NOT_FULL),
    F("trainTextRefiner", "TRAIN_TEXT_REFINER", "adapter", "训练 text-refiner 块", "bool",
      show_if=_NOT_FULL, help="两个文本精炼块跟着一起训"),
    F("adapterMode", "ADAPTER_MODE", "adapter", "适配器加载方式", "enum", reg="adapter_mode",
      help="bypass=前向绕过注入；merge=合并进权重（底模量化时只能 bypass）"),

    # ------------------------------------------------------------ 目标与批次
    F("loss", "LOSS", "objective", "损失函数", "enum", reg="loss"),
    F("huberDelta", "LOSS_KWARGS", "objective", "Huber delta", "float", dict_key="delta",
      fallback=1.0, min=0.0, show_if=_eq("loss", "huber")),
    F("timestep", "TIMESTEP", "objective", "时间步采样", "enum", reg="timestep"),
    F("tsShift", "TIMESTEP_KWARGS", "objective", "时间步 shift", "float", dict_key="shift",
      fallback=1.0, min=0.0),
    F("tsMu", "TIMESTEP_KWARGS", "objective", "moss mu", "float", dict_key="mu",
      fallback=-1.09, advanced=True, show_if=_eq("timestep", "moss")),
    F("tsS", "TIMESTEP_KWARGS", "objective", "moss s", "float", dict_key="s",
      fallback=0.95, advanced=True, show_if=_eq("timestep", "moss")),
    F("tsCutoff", "TIMESTEP_KWARGS", "objective", "moss cutoff", "float", dict_key="cutoff",
      fallback=0.95, min=0.0, max=1.0, advanced=True, show_if=_eq("timestep", "moss")),
    F("tsUniformMix", "TIMESTEP_KWARGS", "objective", "均匀混合比", "float",
      dict_key="uniform_mix", fallback=0.01, min=0.0, max=1.0, advanced=True,
      show_if=_eq("timestep", "moss")),
    F("weighting", "WEIGHTING", "objective", "损失加权", "enum", reg="weighting"),
    F("steps", "STEPS", "objective", "总步数", "int", required=True, min=1,
      help="梯度累积后的优化步数"),
    F("gradAcc", "GRAD_ACC", "objective", "梯度累积", "int", fallback=1, min=1),
    F("seed", "SEED", "objective", "随机种子", "int", fallback=0, min=0),
    F("nonfinitePatience", "NONFINITE_PATIENCE", "objective", "非有限值容忍步数", "int",
      fallback=8, min=0, advanced=True, help="连续这么多步非有限值就停（0=不停）"),

    # ------------------------------------------------------------ 优化与调度
    F("optimizer", "OPTIMIZER", "optim", "优化器", "enum", reg="optimizer"),
    F("lr", "LR", "optim", "学习率", "float", min=0.0),
    F("betas", "BETAS", "optim", "betas", "betas", fallback=(0.9, 0.95),
      help='形如 "0.9,0.95"'),
    F("eps", "EPS", "optim", "eps", "float", fallback=1e-08, min=0.0, advanced=True),
    F("weightDecay", "WEIGHT_DECAY", "optim", "权重衰减", "float", min=0.0, step=0.001),
    F("wdRules", "WD_RULES", "optim", "衰减规则", "enum", reg="wd_rules",
      help="moss=不衰减 bias/norm，末层 qk norm 衰减到 1；all=全都衰减；none=不衰减"),
    F("gradClip", "GRAD_CLIP", "optim", "梯度裁剪", "float", min=0.0, help="0=不裁剪"),
    F("ema", "EMA", "optim", "EMA 衰减", "float", fallback=0.0, min=0.0, max=0.9999,
      step=0.0001, help="0=关闭；0.9999 是常用档"),
    F("scheduleMode", "SCHEDULE", "optim", "日程形状", "enum", reg="schedule",
      dict_key="mode", fallback="constant"),
    F("warmup", "SCHEDULE", "optim", "预热步数", "int", dict_key="warmup", fallback=0, min=0,
      help="必须小于 STEPS，否则日程永远出不了预热"),
    F("minValue", "SCHEDULE", "optim", "末端学习率比例", "float", dict_key="min_value",
      fallback=0.1, min=0.0, max=1.0,
      show_if={"key": "scheduleMode", "op": "ne", "value": "constant"}),
    F("optimState", "MEMORY_OVERRIDES", "optim", "优化器状态位置", "enum", reg="optim_state",
      dict_key="optim_state", fallback="auto",
      help="auto=跟随显存档；只有 adamw 能把状态放主机内存"),
    F("prodigyDcoef", "OPTIMIZER_KWARGS", "optim", "Prodigy d_coef", "float", dict_key="d_coef",
      fallback=1.0, min=0.0, show_if=_eq("optimizer", "prodigy")),
    F("muonMomentum", "OPTIMIZER_KWARGS", "optim", "Muon momentum", "float",
      dict_key="momentum", fallback=0.95, min=0.0, max=1.0, show_if=_eq("optimizer", "muon")),
    F("muonNsSteps", "OPTIMIZER_KWARGS", "optim", "Muon Newton-Schulz 步数", "int",
      dict_key="ns_steps", fallback=5, min=1, max=16, show_if=_eq("optimizer", "muon")),
    F("sfWarmup", "OPTIMIZER_KWARGS", "optim", "schedule_free 预热", "int",
      dict_key="warmup_steps", fallback=0, min=0, show_if=_eq("optimizer", "schedule_free")),
    F("optRounding", "OPTIMIZER_KWARGS", "optim", "8bit 取整方式", "enum", reg="rounding",
      dict_key="rounding", fallback="nearest",
      show_if=_in("optimizer", "adamw16", "adamw8bit_kernel")),

    # ------------------------------------------------------------ 精度与显存
    F("memory", "MEMORY_PROFILE", "memory", "显存档位", "enum", reg="memory",
      help="auto=让 planner 按实测显存挑；minimal=8 GB 档（768² 实测 1.8~2.0 GiB 峰值、3.3 s/步）；low≈12 GB 档；balanced=24 GB 档（8 GB 卡首跑会在优化器阶段 CUDA OOM）；manual=自己排。面板没动过这一栏时，10 GB 以下的卡点火会自动换成 minimal"),
    F("memoryAutoForce", "MEMORY_AUTO_FORCE", "memory", "auto 装不下也照跑", "bool",
      show_if=_eq("memory", "auto"), advanced=True),
    F("precision", "PRECISION", "memory", "训练精度", "enum", reg="precision",
      help="auto=卡支持 bf16 就用 bf16，否则 fp16"),
    F("fp16Fix", "FP16_FIX", "memory", "fp16 修正", "enum", reg="fp16_fix",
      show_if=_eq("precision", "fp16"),
      help="online=运行时修正因子；none=权重文件自带修正时选这个"),
    F("fp16FixC", "FP16_FIX_KWARGS", "memory", "fp16 修正系数 c", "float", dict_key="c",
      fallback=0.0625, min=0.0, show_if=_eq("fp16Fix", "online"),
      help="base 权重用 1/16"),
    F("basePrecision", "BASE_PRECISION", "memory", "底模精度", "enum", reg="base_precision",
      help="compute=不量化；int8/fp8 省显存；quant=有 fp8 就用 fp8 否则 int8"),
    F("fp8Recipe", "FP8_RECIPE", "memory", "fp8 缩放方式", "enum", reg="fp8_recipe",
      show_if=_eq("basePrecision", "fp8_compute")),
    F("compile", "COMPILE", "memory", "编译范围", "enum", reg="compile",
      help="block=逐块编译（A100/H100 上快）；Windows 上先留 off"),
    F("tune", "TUNE", "memory", "内核调优", "enum", reg="tune"),
    F("retuneSteps", "RETUNE_STEPS", "memory", "重调优步数", "int", fallback=3, min=0,
      max=64, advanced=True),
    F("stepRelease", "STEP_RELEASE", "memory", "步间释放显存", "text", fallback="none",
      write="step_release", help='none / empty_cache / 数字 N（每 N 步释放一次）'),
    F("kernels", "KERNELS", "memory", "内核后端（KV）", "kv", fallback={}, advanced=True,
      help='如 {"attention_varlen": "triton"}；空=按架构优先级'),
    F("manualKnobs", "", "memory", "manual 细旋钮（KV）", "kv", write="manual",
      fallback={}, advanced=True, show_if=_eq("memory", "manual"),
      help="CHECKPOINT / STREAM / STREAM_RESIDENT / PINNED / ACT_OFFLOAD / "
           "OPTIM_STATE / GRAD_OFFLOAD / FUSED_STEP"),

    # ------------------------------------------------------------ 采样与验证
    F("sampleOn", "", "sample", "训练中出图", "bool", fallback=True),
    F("sampleEvery", "SAMPLE_EVERY", "sample", "出图间隔", "int", min=0,
      write="sample_every", show_if=_truthy("sampleOn"), help="0=关闭"),
    F("sampleAtZero", "SAMPLE_AT_ZERO", "sample", "第 0 步基准图", "bool", fallback=False,
      show_if=_truthy("sampleOn"),
      help="上游文档叫 SAMPLE_AT_START（两个名字等价）：第一个 step 之前先出一组图，用来对照“训练前长什么样”。会多花一次出图的时间"),
    F("sampleW", "SAMPLE_SIZE", "sample", "采样宽", "int", fallback=1024, min=64, max=2048,
      write="sample_size", pick=1, help="配置里是 (高, 宽)，面板按宽×高填"),
    F("sampleH", "SAMPLE_SIZE", "sample", "采样高", "int", fallback=1024, min=64, max=2048,
      write="sample_size", pick=0),
    F("sampleSteps", "SAMPLE_STEPS", "sample", "采样步数", "int", fallback=20, min=1,
      show_if=_truthy("sampleOn")),
    F("sampleCfg", "SAMPLE_CFG", "sample", "采样 CFG", "float", fallback=3.0, min=0.0,
      show_if=_truthy("sampleOn")),
    F("sampleShift", "SAMPLE_SHIFT", "sample", "采样 shift", "float", fallback=5.0, min=0.0,
      show_if=_truthy("sampleOn")),
    F("sampleSkip", "SAMPLE_SKIP_LAYERS", "sample", "跳层", "csv_int", fallback=(22,),
      show_if=_truthy("sampleOn"), help='如 "22, 10"'),
    F("sampleSeeds", "SAMPLE_SEEDS", "sample", "采样种子", "csv_int", fallback=(0,),
      show_if=_truthy("sampleOn")),
    F("samplePrompt", "SAMPLE_PROMPTS", "sample", "采样提示词", "prompts", write="prompts",
      fallback=(), show_if=_truthy("sampleOn"), help="空行分隔多条：每条各出一张图（一个 checkpoint × N 条 = N 张）；单换行属于同一条，会压成空格"),
    F("sampleNegative", "SAMPLE_NEGATIVE", "sample", "负向提示词", "text", fallback="",
      show_if=_truthy("sampleOn")),
    F("valOn", "", "sample", "验证集 val_loss", "bool", fallback=False),
    F("validateEvery", "VALIDATE_EVERY", "sample", "验证间隔", "int", min=0,
      write="validate_every", fallback=0, show_if=_truthy("valOn"), help="0=关闭"),
    F("valDataset", "VALIDATION", "sample", "验证集路径", "path", write="validation",
      show_if=_truthy("valOn")),
    F("valSource", "VALIDATION", "sample", "验证集结构", "enum", reg="source",
      write="validation", show_if=_truthy("valOn"), fallback="folder"),
    F("valBatches", "VALIDATION", "sample", "验证批数", "int", fallback=4, min=1,
      write="validation", show_if=_truthy("valOn")),
    F("valSeed", "VALIDATION", "sample", "验证种子", "int", fallback=0, write="validation",
      show_if=_truthy("valOn"), advanced=True),

    # ------------------------------------------------------------ 保存与导出
    F("outDir", "OUTPUT_DIR", "io", "输出根目录", "path", required=True, write="tail",
      help="每次训练在它下面建一个 run 目录"),
    F("runName", "RUN_NAME", "io", "run 名称", "text", write="tail",
      help="留空=时间戳；重名会自动加后缀"),
    F("saveEvery", "SAVE_EVERY", "io", "保存间隔", "int", min=0, help="0=不按步保存"),
    F("saveMinutes", "SAVE_MINUTES", "io", "按时间保存", "float", min=0.0,
      help="分钟；0=关闭"),
    F("keepLast", "KEEP_LAST", "io", "保留 checkpoint 数", "int", min=0),
    F("resume", "RESUME", "io", "续训", "text", fallback="",
      help='<run>/checkpoints/step_XXXXXXXX，或 "latest" 取最近一份；留空=从头。'
           '要先打开「保留续训快照」，否则那个目录根本不会存在，填了就是报错'),
    F("exportFormats", "EXPORT_FORMATS", "io", "导出格式", "multienum", reg="export",
      help="comfy=ComfyUI 单文件键名；lycoris=LyCORIS（上游文档把这一种叫 hf）；merged=合进底模；diffusers=目录格式。上游旧写法是 SAVE_FORMAT = comfy|hf|both|none，both 等于这里的 comfy + lycoris；本机两种写法都认，面板这一栏写的是新写法"),
    F("exportDir", "EXPORT_DIR", "io", "导出目录", "path", fallback="",
      help="留空=每次训练写在 <run>/export；填一个固定目录，每个导出前缀在它下面占一个子目录，不同 run 的 LoRA 不会混在一起"),
    F("exportName", "EXPORT_NAME", "io", "导出文件名前缀", "text", fallback="",
      help="留空=同 run 名"),
    F("keyStyle", "EXPORT_KEY_STYLE", "io", "safetensors 键名风格", "enum",
      choices=["lora_unet", "diffusion_model"]),
    F("exportPrefix", "EXPORT_PREFIX", "io", "键名前缀", "text", fallback="lora_unet",
      advanced=True),
    F("exportEachSave", "EXPORT_EACH_SAVE", "io", "每次保存顺便导出", "bool", fallback=True),
    F("keepCheckpoints", "KEEP_CHECKPOINTS", "io", "保留续训快照", "bool", fallback=False,
      help="每 SAVE_EVERY 步落一份 trainable + 优化器状态 + RNG，几十 MB 到几 GB；"
           "关着就只导出 LoRA，中断之后没有可续的东西"),

    # ------------------------------------------------------------ 运行与工程
    F("logEvery", "LOG_EVERY", "runtime", "控制台日志间隔", "int", min=1),
    F("metricsEvery", "METRICS_EVERY", "runtime", "指标行间隔", "int", min=1,
      write="metrics_every",
      help="留空=跟日志间隔；监控页按它画曲线"),
    F("progress", "PROGRESS", "runtime", "tqdm 进度条", "bool", fallback=True,
      advanced=True),
    F("logger", "LOGGER", "runtime", "日志后端", "enum", reg="logger",
      help="console=只写文件；board=TensorBoard；wandb=云端"),
    F("project", "PROJECT", "runtime", "日志项目名", "text", fallback="kohakumoss",
      advanced=True),
    F("parallel", "PARALLEL", "runtime", "并行方式", "enum", reg="parallel", advanced=True),
    F("devices", "DEVICES", "runtime", "设备号", "csv_int", fallback=(0,), advanced=True,
      show_if={"key": "parallel", "op": "ne", "value": "none"}),
    F("streamLora", "STREAM_LORA", "runtime", "残差流压制", "enum", reg="stream_lora",
      fallback="off",
      help="上游 main 把这件事叫 STREAM_LOSS（逐 writer 的 top-k 通道集中度 + RMS 电平，见上游 docs/concepts/stream-healing.md）；本机这棵树没有那个实现，用 stream_lora 插件做等价的事。开=安装插件并写 SL_* 系列；只对画师笔触这类高频细节有用，角色/构图任务建议关"),
    F("slKnobs", "", "runtime", "压制细档（KV）", "kv", write="sl", fallback={},
      advanced=True, show_if=_eq("streamLora", "on"),
      help="SL_WEIGHT / SL_TARGET / SL_SPEED / SL_STRIDE / SL_PROBE / "
           "SL_RMS / SL_RMS_TARGET / SL_SKIP / SL_QMC / SL_EMA"),
    F("engineKnobs", "", "runtime", "工程旋钮（KV）", "kv", write="multi", fallback={},
      advanced=True, help="ARCH_OVERRIDES / PLANNER_KWARGS"),
]

# ---------------------------------------------------------------- 滑块炼制
# 通用概念滑块（配对带符号 LoRA）的独立参数组；trainMode=slider 时整套参数页切到这里。
SLIDER_GROUPS: list[dict] = [
    {"key": "slider_data", "name": "滑块 · 数据与样本", "order": 21, "mode": "slider",
     "desc": "样本来源、目标图与缓存：每组样本 = 一段共同内容 + 正端/负端两段描述，由冻结底模生成两端目标图"},
    {"key": "slider_train", "name": "滑块 · 训练", "order": 22, "mode": "slider",
     "desc": "带符号 LoRA：正端样本加、负端样本减，同一组权重学出一个概念方向"},
    {"key": "slider_preview", "name": "滑块 · 预览图", "order": 23, "mode": "slider",
     "desc": "导出后固定提示词与种子、只改 LoRA 强度，一次生成一整组多权重预览图（按提示词 × 种子分组）"},
    {"key": "slider_export", "name": "滑块 · 导出与校准", "order": 24, "mode": "slider",
     "desc": "把训练因子折成标准 ComfyUI LoRA：各分支增益、空提示校准与输出头调制拟合"},
    {"key": "slider_run", "name": "滑块 · 运行", "order": 25, "mode": "slider",
     "desc": "本次滑块炼制的 run 目录、运行名与底模加载精度"},
]

# 滑块模式的简单档清单：只露常用字段，其余字段（目标图生成、校准增益、训练细节等）
# 在高级档里显示；两边共享同一份状态，切换档位不丢值。
SLIDER_SIMPLE_GROUPS: list[dict] = [
    {"key": "s-slider-data", "name": "滑块 · 样本与数据", "order": 21,
     "desc": "样本描述文件、样本对上限与工作目录；先在上方「样本对编辑器」填好并保存",
     "fields": ["sliderStage", "sliderDataMode", "sliderSceneFile", "sliderPairsDir",
                "sliderSceneLimit", "sliderWorkDir"]},
    {"key": "s-slider-train", "name": "滑块 · 训练", "order": 22,
     "desc": "训练轮数、学习率、注意力秩与检查点间隔；其余训练细节在高级档",
     "fields": ["sliderEpochs", "sliderLr", "sliderRank", "sliderSaveEvery"]},
    {"key": "s-slider-preview", "name": "滑块 · 预览图", "order": 23,
     "desc": "导出后固定提示词与种子、只改 LoRA 强度生成预览图",
     "fields": ["sliderPreviewOn", "sliderPreviewPrompts", "sliderPreviewSeeds",
                "sliderPreviewStrengths"]},
    {"key": "s-slider-export", "name": "滑块 · 导出", "order": 24,
     "desc": "滑块轴名称、正负端名称与导出位置；校准和增益细节在高级档",
     "fields": ["sliderAxisName", "sliderPositiveName", "sliderNegativeName",
                "sliderExportDir", "sliderExportName"]},
    {"key": "s-slider-run", "name": "滑块 · 运行", "order": 25,
     "desc": "底模加载精度与 run 名称；其余运行细节在高级档",
     "fields": ["sliderBasePrecision", "sliderRunName"]},
]

SLIDER_FIELDS: list[dict] = [
    # ------------------------------------------------------------ 滑块 · 数据与样本
    F("sliderImageDir", "", "slider_data", "数据集图片目录", "path", fallback="", ui_hidden=True,
      help="选一个图片目录，分组上方「样本对编辑器」会列出每张图并让你填写 content / positive / negative；"
           "保存后自动写成样本描述文件并填进「自定义描述文件」。导入的图片用于建立条目与对照，"
           "训练目标图仍由冻结底模按描述生成"),
    F("sliderStage", "SLIDER_STAGE", "slider_data", "执行阶段", "enum",
      choices=["all", "data", "train", "export"], fallback="all",
      choice_labels={
          "all": "全部（数据 → 训练 → 导出）",
          "data": "只准备数据（目标图与缓存）",
          "train": "只训练（用已有缓存）",
          "export": "只导出（用已有检查点）",
      },
      help="all=准备数据→训练→导出一条龙；data=只生成/检查正负目标图与潜变量缓存；"
           "train=只用已有缓存训练；export=只从已有检查点导出标准 LoRA"),
    F("sliderDataMode", "SLIDER_DATA_MODE", "slider_data", "样本来源", "enum",
      choices=["custom", "pairs"], fallback="custom",
      choice_labels={
          "custom": "自定义样本描述",
          "pairs": "已有配对缓存目录",
      },
      help="custom=使用自己的样本描述文件（任意成对概念：年龄/质感/表情…），"
           "可在上方「样本对编辑器」逐图填写 content / positive / negative 后保存；"
           "pairs=导入已有配对缓存目录（含 text.safetensors、编号 .safetensors 与正/负目标图 PNG）"),
    F("sliderSceneFile", "SLIDER_SCENE_FILE", "slider_data", "自定义描述文件", "path",
      fallback="", show_if={"key": "sliderDataMode", "op": "eq", "value": "custom"},
      help="JSON 列表 / JSONL：每条含 content（共同内容描述）、positive（正端描述）、"
           "negative（负端描述），可选 landscape（是否横版）。样本来源=自定义时才生效；"
           "留空时默认用 <工作目录>/sample_pairs.json（上方「样本对编辑器」保存到该路径）"),
    F("sliderPairsDir", "SLIDER_PAIRS_DIR", "slider_data", "已有缓存目录", "path",
      fallback="", show_if={"key": "sliderDataMode", "op": "eq", "value": "pairs"},
      help="已准备好的配对缓存目录：含 text.safetensors、编号 .safetensors 与正/负目标图 PNG。"
           "样本来源=已有缓存时才生效，会导入到工作目录后训练"),
    F("sliderSceneLimit", "SLIDER_SCENE_LIMIT", "slider_data", "样本对数量上限", "int",
      fallback=0, min=0, max=1000,
      help="最多使用多少组样本对（每组 = 共同内容 + 正端 + 负端）；0=全部。"
           "想先快速跑通可填 2~3（目标图生成和训练都会按比例变快）"),
    F("sliderWorkDir", "SLIDER_WORK_DIR", "slider_data", "工作与缓存目录", "path",
      fallback="datasets/slider",
      help="正负目标图、潜变量缓存、文本向量的存放目录（相对仓库根或绝对路径）；"
           "原始图片不用放这里。已有缓存自动复用，样本列表变化会重建；"
           "改了目标图生成参数想重生成时，换一个目录或删掉 pairs 缓存。不同概念建议用不同目录"),
    F("sliderGenSize", "SLIDER_GEN_SIZE", "slider_data", "目标图尺寸（宽,高）", "text",
      fallback="448,576", advanced=True,
      help='生成正负目标图的宽×高（像素，16 的倍数，形如 "448,576"）；竖版样本按此宽高，横版样本自动交换'),
    F("sliderGenSteps", "SLIDER_GEN_STEPS", "slider_data", "目标图采样步数", "int",
      fallback=13, min=1, max=50, advanced=True,
      help="生成正负目标图时的采样步数；13 / 10 步使用预设日程，其他值自动用线性日程。"
           "步数越多目标图质量越好、生成越慢"),
    F("sliderGenCfg", "SLIDER_GEN_CFG", "slider_data", "目标图 CFG", "float",
      fallback=3.0, min=0.0, max=20.0, step=0.1, advanced=True,
      help="生成正负目标图时的 CFG（无分类器引导）；默认 3.0"),
    F("sliderGenSeed", "SLIDER_GEN_SEED", "slider_data", "目标图起始种子", "int",
      fallback=19622, min=0, advanced=True,
      help="生成目标图的起始随机种子；每组样本对按 +139 递增。正负两端共用同一份初始噪声，只换描述"),
    # ------------------------------------------------------------ 滑块 · 训练
    F("sliderLr", "SLIDER_LR", "slider_train", "注意力学习率", "float",
      fallback=0.00018, min=0.0, step=0.00001,
      help="注意力 LoRA（选中块的 Q/K/V/O 投影）基础学习率；默认 0.00018"),
    F("sliderTextLr", "SLIDER_TEXT_LR", "slider_train", "文本投影学习率", "float",
      fallback=0.029, min=0.0, step=0.001, advanced=True,
      help="文本投影 8 方向系数（归一化后的 B）学习率；默认 0.029"),
    F("sliderEpochs", "SLIDER_EPOCHS", "slider_train", "训练轮数", "int",
      fallback=12, min=1, max=100,
      help="每组样本对的训练轮数；总步数 = 轮数 × 样本对数"),
    F("sliderRank", "SLIDER_RANK", "slider_train", "注意力秩 RANK", "int",
      fallback=16, min=1, max=128,
      help="每个选中块 Q/K/V/O 投影的 LoRA 秩；默认 16。导出后注意力部分约 10 MB（不含文本投影与小头调制）"),
    F("sliderInit", "SLIDER_INIT", "slider_train", "文本投影初始强度", "float",
      fallback=0.86, min=0.0, step=0.01, advanced=True,
      help="文本投影系数的初始强度；默认 0.86，从父检查点继续训练时可用 1.0"),
    F("sliderStrengths", "SLIDER_STRENGTHS", "slider_train", "训练强度抽样", "text",
      fallback="1", advanced=True,
      help="每步从这些逗号分隔的强度绝对值中随机抽一个（正负号由正端/负端决定）；"
           "填 1=固定强度；需要抖动时可填多个正数，如 0.82,0.94,1.0,1.1,1.26,1.5"),
    F("sliderLayers", "SLIDER_LAYERS", "slider_train", "挂载块编号", "text",
      fallback="2,5,8,11,14,17,20,23,26,29,32,35,38", advanced=True,
      help="挂注意力 LoRA 的块编号（逗号分隔）；默认 13 个块（Q/K/V/O 共 52 个投影模块），不训练 FFN"),
    F("sliderGradClip", "SLIDER_GRAD_CLIP", "slider_train", "梯度裁剪", "float",
      fallback=0.45, min=0.0, step=0.01, advanced=True,
      help="训练时的全局梯度范数裁剪阈值；默认 0.45"),
    F("sliderWeightDecay", "SLIDER_WEIGHT_DECAY", "slider_train", "权重衰减", "float",
      fallback=0.009, min=0.0, step=0.001, advanced=True,
      help="AdamW 权重衰减；默认 0.009，beta=(0.9, 0.98)"),
    F("sliderSeed", "SLIDER_SEED", "slider_train", "训练种子", "int",
      fallback=740, min=0, advanced=True,
      help="训练随机种子（任务分配 / 噪声 / 强度抽样）；默认 740"),
    F("sliderSaveEvery", "SLIDER_SAVE_EVERY", "slider_train", "检查点间隔", "int",
      fallback=180, min=0,
      help="每多少步保存一份训练检查点（.A/.B/axis）；0=只在结束时保存最后一份。导出使用最后一份检查点"),
    F("sliderResume", "SLIDER_RESUME", "slider_train", "续训/导出检查点", "text",
      fallback="", advanced=True,
      help="续训或导出用的检查点路径（.safetensors 或目录）；填了就从它继续训练（沿用父因子）。"
           "执行阶段=export 时就是「要导出哪一份」"),
    F("sliderParent", "SLIDER_PARENT", "slider_train", "父检查点", "text",
      fallback="", advanced=True,
      help="继续训练用的父检查点路径：保留父因子并在其上继续训练；留空=从头训练"),
    # ------------------------------------------------------------ 滑块 · 预览图
    F("sliderPreviewOn", "SLIDER_PREVIEW", "slider_preview", "导出后生成预览图", "bool",
      fallback=True,
      help="导出完成后，固定同一提示词和随机种子，只改变导出 LoRA 的模型强度（0=未加载 LoRA 的底模对照），"
           "一次生成一整组多权重预览图，按「提示词 × 种子」分组。关闭则跳过预览、节省时间"),
    F("sliderPreviewPrompts", "SLIDER_PREVIEW_PROMPTS", "slider_preview", "预览提示词", "prompts",
      fallback=("An adult traveler in a dark coat holding a brass lantern, standing beside a "
                "stone bridge, detailed illustration"),
      show_if=_truthy("sliderPreviewOn"),
      help="空行分隔多条；每条提示词 × 每个种子生成一组图。建议用不参与训练的中性提示词，"
           "想测试具体概念也可以自行写相关描述"),
    F("sliderPreviewSeeds", "SLIDER_PREVIEW_SEEDS", "slider_preview", "预览种子", "csv_int",
      fallback=(0,), show_if=_truthy("sliderPreviewOn"),
      help="逗号分隔多个整数种子；同一种子在所有强度档位下保持相同初始噪声，只比较 LoRA 强度的影响"),
    F("sliderPreviewStrengths", "SLIDER_PREVIEW_STRENGTHS", "slider_preview", "强度档位", "text",
      fallback="-4,-2,0,2,4", show_if=_truthy("sliderPreviewOn"),
      help="逗号分隔的 LoRA 模型强度（可正可负，0=底模对照）；每档出一张单图，并在组图里按强度排成一行。默认 -4,-2,0,2,4"),
    F("sliderPreviewSize", "SLIDER_PREVIEW_SIZE", "slider_preview", "预览尺寸（宽,高）", "text",
      fallback="512,768", show_if=_truthy("sliderPreviewOn"),
      help='每张预览图的宽×高（像素，16 的倍数，如 "512,768"）；8 GB 卡建议 512×768 或 448×576'),
    F("sliderPreviewSteps", "SLIDER_PREVIEW_STEPS", "slider_preview", "预览采样步数", "int",
      fallback=26, min=1, max=100, show_if=_truthy("sliderPreviewOn"),
      help="每张预览图的采样步数；默认 26 步，调低可加快生成"),
    F("sliderPreviewCfg", "SLIDER_PREVIEW_CFG", "slider_preview", "预览 CFG", "float",
      fallback=3.0, min=0.0, max=20.0, step=0.1, show_if=_truthy("sliderPreviewOn"),
      help="预览采样 CFG；默认 3.0，负向分支按模型默认跳过层"),
    # ------------------------------------------------------------ 滑块 · 导出与校准
    F("sliderAxisName", "SLIDER_AXIS_NAME", "slider_export", "滑块轴名称", "text",
      fallback="Custom",
      help="这条滑块代表的概念轴名称，用于导出 metadata 的标题与描述，例如：年龄、丝袜质感、开心到难过。"
           "留空=Custom"),
    F("sliderPositiveName", "SLIDER_POS_LABEL", "slider_export", "正端名称", "text",
      fallback="正端",
      help="模型强度为正（+）时对应的那一端叫什么，用于导出描述，例如：年轻、开心、磨皮、有丝袜。留空=正端"),
    F("sliderNegativeName", "SLIDER_NEG_LABEL", "slider_export", "负端名称", "text",
      fallback="负端",
      help="模型强度为负（-）时对应的那一端叫什么，用于导出描述，例如：年长、难过、油皮、无丝袜。留空=负端"),
    F("sliderCalibrate", "SLIDER_CALIBRATE", "slider_export", "空提示与输出头校准", "bool",
      fallback=True,
      help="开启=完整导出：空提示校准（追加 7 个空文本方向）并拟合输出头调制/最后输出投影；"
           "关闭=只导出注意力 + 文本投影"),
    F("sliderTextGain", "SLIDER_TEXT_GAIN", "slider_export", "文本投影增益", "float",
      fallback=1.0, min=0.0, step=0.05, advanced=True,
      help="导出时文本投影的增益（semantic_gain）；默认 1.0"),
    F("sliderJointGain", "SLIDER_JOINT_GAIN", "slider_export", "注意力联合增益", "float",
      fallback=1.0, min=0.0, step=0.05, advanced=True,
      help="导出时注意力 LoRA 的联合增益（joint_gain）；默认 1.0"),
    F("sliderQk", "SLIDER_QK", "slider_export", "Q/K 额外倍率", "float",
      fallback=1.0, min=0.0, step=0.05, advanced=True,
      help="在联合增益之上给 Q/K 投影的额外倍率；1=不额外调整"),
    F("sliderEarly", "SLIDER_EARLY", "slider_export", "前 9 块额外倍率", "float",
      fallback=1.0, min=0.0, step=0.05, advanced=True,
      help="在联合增益之上给块编号 ≤8 的早期块额外倍率；1=不额外调整"),
    F("sliderBlank", "SLIDER_BLANK", "slider_export", "空提示校准增益", "float",
      fallback=3.25, min=0.0, step=0.05, advanced=True,
      show_if=_truthy("sliderCalibrate"),
      help="空提示校准方向的增益（blank）；默认 3.25。只在开启校准后生效"),
    F("sliderTail", "SLIDER_TAIL", "slider_export", "空提示尾部混合", "float",
      fallback=0.5, min=0.0, step=0.05, advanced=True,
      show_if=_truthy("sliderCalibrate"),
      help="把空提示方向混入训练文本 7 个尾部方向的强度（tail）；默认 0.5"),
    F("sliderAmbientGain", "SLIDER_AMBIENT_GAIN", "slider_export", "输出头调制总增益", "float",
      fallback=2.47, min=0.0, step=0.05, advanced=True,
      show_if=_truthy("sliderCalibrate"),
      help="输出头调制拟合的总增益（gain）；默认 2.47"),
    F("sliderBend", "SLIDER_BEND", "slider_export", "大强度弯曲项", "float",
      fallback=-0.41, min=-5.0, max=5.0, step=0.01, advanced=True,
      show_if=_truthy("sliderCalibrate"),
      help="大强度下的响应弯曲项（bend，负值让高增益收敛）；默认 -0.41"),
    F("sliderLate", "SLIDER_LATE", "slider_export", "后期调制权重", "float",
      fallback=0.036, min=0.0, step=0.001, advanced=True,
      show_if=_truthy("sliderCalibrate"),
      help="采样后期调制项权重（late）；默认 0.036"),
    F("sliderColor", "SLIDER_COLOR", "slider_export", "概念轴混合比例", "float",
      fallback=0.8, min=0.0, max=1.0, step=0.05, advanced=True,
      show_if=_truthy("sliderCalibrate"),
      help="拟合时沿潜变量概念轴混合的比例（0~1）；默认 0.8"),
    F("sliderDelay", "SLIDER_DELAY", "slider_export", "调制延迟", "float",
      fallback=0.0, min=0.0, max=1.0, step=0.01, advanced=True,
      show_if=_truthy("sliderCalibrate"),
      help="输出头调制延迟出现的时间（0~1，0=一开始就生效）；默认 0"),
    F("sliderStart", "SLIDER_START", "slider_export", "延迟前增益", "float",
      fallback=0.0, min=0.0, max=2.0, step=0.05, advanced=True,
      show_if=_truthy("sliderCalibrate"),
      help="延迟生效前使用的调制增益（0~2）；默认 0"),
    F("sliderExportDtype", "SLIDER_EXPORT_DTYPE", "slider_export", "导出张量精度", "enum",
      choices=["fp16", "bf16", "fp32"], fallback="fp16", advanced=True,
      choice_labels={"fp16": "fp16（推荐）", "bf16": "bf16", "fp32": "fp32"},
      help="导出 LoRA 权重张量的数据类型；默认 fp16（秩 16 约 10 MB）"),
    F("sliderExportDir", "SLIDER_EXPORT_DIR", "slider_export", "导出根目录", "path",
      fallback="outputs/lora",
      help="导出 LoRA 的根目录：每次导出在它下面建一个以导出名命名的子目录，"
           "与炉子普通 LoRA 的导出目录布局一致（输出页能直接看到）"),
    F("sliderExportName", "SLIDER_EXPORT_NAME", "slider_export", "导出名称", "text",
      fallback="MOSS_Image_Base_Slider",
      help="导出 LoRA 的名称（目录名与文件前缀）；重名（同名目录已有文件）会自动加 _2、_3，不会覆盖旧成品"),
    # ------------------------------------------------------------ 滑块 · 运行
    F("sliderBasePrecision", "SLIDER_BASE_PRECISION", "slider_run", "底模加载精度", "enum",
      choices=["auto", "bf16", "int8"], fallback="auto",
      choice_labels={"auto": "自动（<12 GB 用 int8）", "bf16": "bf16（需 12 GB+ 显存）", "int8": "int8（先在主机量化）"},
      help="auto=按显存自动选（12 GB 以下把底模量化成 int8 再上卡，以上直接 bf16）；"
           "bf16=直接 bf16 上卡（需要约 12 GB+ 显存）；int8=先在主机量化成 int8 再上卡（8 GB 卡更稳，启动慢一点）"),
    F("sliderOutDir", "SLIDER_OUT_DIR", "slider_run", "run 根目录", "path",
      fallback="runs/slider",
      help="本次滑块炼制的 run 根目录：checkpoints、metrics.jsonl、log.txt 都会落在 <根目录>/<run 名>/ 下"),
    F("sliderRunName", "SLIDER_RUN_NAME", "slider_run", "run 名称", "text",
      fallback="",
      help="本次滑块 run 的目录名；留空=时间戳。与 LoRA 的 run 名互不影响"),
]

FIELDS.extend(SLIDER_FIELDS)
SLIDER_GROUP_KEYS = frozenset(group["key"] for group in SLIDER_GROUPS)

# 模式归属：lora=只在 LoRA 炼制模式出现；slider=只在滑块炼制模式出现；
# both=两种模式共用（weights 在顶部卡渲染、trainMode 是开关自己）。
# 原始 show_if 保持原样；模式过滤在 schema 输出、config_builder 与 checks 里叠加。
for _spec in FIELDS:
    _key = _spec["key"]
    if _key in ("weights", "trainMode"):
        _spec["mode"] = "both"
    elif _spec["group"] in SLIDER_GROUP_KEYS:
        _spec["mode"] = "slider"
    else:
        _spec["mode"] = "lora"

_BY_KEY = {f["key"]: f for f in FIELDS}


def field_map() -> dict[str, dict]:
    """`key -> 声明`，schema 构建与回填共用。"""
    return dict(_BY_KEY)
