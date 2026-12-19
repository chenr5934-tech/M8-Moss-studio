"""权重形态探测：pipeline 目录 / ComfyUI 单文件或文件夹；只有 DiT 的目录只报问题。

训练器解析组件路径的规则是 `k[knob] or os.path.join(k["WEIGHTS"], sub)`
（`training/build/model.py:262`）：`WEIGHTS` 指到只有 DiT 的路径时，文本编码器会被解析成
`<WEIGHTS>/text_encoder` —— 那个目录根本不存在，训练器要到构建编码器阶段才炸，
用户白等两三分钟。所以面板在点火前就必须给出 `problems[]`，并且把能推断的兄弟目录
填进 `suggested`（推断结果标「自动推断，可改」，绝不静默改用户填的值）。
`mode="transformer"` 只是「这个目录只有 DiT」的探测结论，不是可选形态。

Comfy 文件夹：一个文件夹里放齐 diffusion model / clip / VAE 三个 `.safetensors`
（约定放在 `comfymodels/<名字>/`），面板按张量名认出谁是谁；clip 单文件旁边还要有
`config.json` 与词表（训练器只在同目录找，见 `encoders/text/single.py`）。
"""

from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

__all__ = [
    "CLIP_SIDE_FILES",
    "COMFY_ROOT",
    "PART_NAMES",
    "ROLE_LABEL",
    "bundle",
    "classify",
    "clip_problems",
    "comfy_parts",
    "has_weights",
    "header_keys",
    "probe",
    "quant_problems",
    "sibling_parts",
]

PART_NAMES = ("transformer", "text_encoder", "vae")
SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
# 这三个子目录是「完整 pipeline 目录」的判据（diffusers 布局）。
PIPELINE_PARTS = ("transformer", "text_encoder", "vae")
# 权重根下可能按版本分叉一级（官方发布就是这样）。
VARIANT_DIRS = ("base", "sft")
# Comfy 三件套的约定位置：每个子文件夹放一套。
COMFY_ROOT = Path(__file__).resolve().parents[2] / "comfymodels"
ROLE_LABEL = {"transformer": "diffusion model", "text_encoder": "clip", "vae": "VAE"}
# clip 单文件旁边必须有的小文件（`encoders/text/single.py` 的 find_config / find_tokenizer）。
CLIP_CONFIG = "config.json"
CLIP_TOKENIZER = ("tokenizer_config.json", "tokenizer.json")
CLIP_TEMPLATE = "chat_template.jinja"
CLIP_SIDE_FILES = "config.json、tokenizer.json、tokenizer_config.json、chat_template.jinja"

_HEADER_MAX = 16 << 20
_BUNDLE_MAX_FILES = 64
_SCAN_LIMIT = 20000
_MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
_DIT_LAYER = re.compile(r"^layers\.\d+\.proj\.")
_DIT_PARTS = ("shared_block_modulation.", "video_embedder.", "time_embedding.", "text_embedder.", "rope.")
_VAE_PARTS = ("encoder.", "decoder.", "mid.", "quant_conv.", "post_quant_conv.", "bn.")
_CLIP_PARTS = ("language_model.", "mtp.", "lm_head.", "embed_tokens.")
# ComfyUI 量化权重（int8 / fp8 + comfy_quant）与训练器自己导出的预量化标记。
_QUANT_DTYPES = ("I8", "F8_E4M3")
_STORED_RECORDS = ("kohakumoss_fp8", "kohakumoss_text_quant")


def has_weights(path: Path, limit: int = 4000) -> bool:
    """目录里有没有权重文件（不递归到底，只看一层 + 直接子目录一层）。"""
    if path.is_file():
        return path.suffix.lower() in SUFFIXES
    if not path.is_dir():
        return False
    seen = 0
    try:
        for child in path.iterdir():
            if child.is_file() and child.suffix.lower() in SUFFIXES:
                return True
            seen += 1
            if seen > limit:
                break
        for child in path.iterdir():
            if not child.is_dir():
                continue
            for leaf in child.iterdir():
                if leaf.is_file() and leaf.suffix.lower() in SUFFIXES:
                    return True
                seen += 1
                if seen > limit:
                    return False
    except OSError:
        return False
    return False


def header_keys(path: Path) -> list[str]:
    """safetensors 头里的张量名（只读头，不碰张量数据）；读不出来给空表。"""
    head = _header(path)
    return list(head[0]) if head else []


def _header(path: Path) -> tuple[dict, dict] | None:
    """safetensors 的头：`(张量表, 元数据)`；读不出来给 None。只读头，不碰张量数据。"""
    try:
        with path.open("rb") as fh:
            raw = fh.read(8)
            if len(raw) != 8:
                return None
            (size,) = struct.unpack("<Q", raw)
            if size <= 0 or size > _HEADER_MAX:
                return None
            head = fh.read(size)
        data = json.loads(head.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, struct.error):
        return None
    if not isinstance(data, dict):
        return None
    meta = data.get("__metadata__")
    tensors = {key: value for key, value in data.items() if key != "__metadata__"}
    return tensors, meta if isinstance(meta, dict) else {}


def _role_of_key(key: str) -> str:
    """一个张量名属于哪个角色；认不出给空串。"""
    name = key
    for prefix in _MODEL_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if _DIT_LAYER.match(name) or name.startswith(_DIT_PARTS):
        return "transformer"
    if name.startswith(_VAE_PARTS):
        return "vae"
    bare = name[len("model.") :] if name.startswith("model.") else name
    if bare.startswith(_CLIP_PARTS):
        return "text_encoder"
    return ""


def _role_of_name(name: str) -> str:
    """文件名里的线索（头读不出来或没命中规则时用）。"""
    low = name.lower()
    if "vae" in low or re.search(r"(^|[^a-z])ae([^a-z]|$)", low):
        return "vae"
    if any(tag in low for tag in ("clip", "text_encoder", "textencoder", "qwen", "t5")):
        return "text_encoder"
    if low.startswith("unet") or any(tag in low for tag in ("diffusion", "dit", "moss", "transformer")):
        return "transformer"
    return ""


def classify(path: Path) -> str:
    """一个 `.safetensors` 是哪个角色：transformer / text_encoder / vae；认不出给空串。

    先看张量名（权威）；头读不出来或没命中规则时退回文件名。同时像两个角色（合成的
    大文件）按认不出处理。
    """
    if path.suffix.lower() != ".safetensors":
        return ""
    hits = {role for role in (_role_of_key(key) for key in header_keys(path)) if role}
    if len(hits) == 1:
        return hits.pop()
    if hits:
        return ""
    return _role_of_name(path.name)


def quant_problems(path: Path) -> list[str]:
    """ComfyUI 量化权重（int8 / fp8 + `comfy_quant`）：训练器的单文件加载不认。"""
    if not path.is_file() or path.suffix.lower() != ".safetensors":
        return []
    head = _header(path)
    if head is None:
        return []
    tensors, meta = head
    if any(key in meta for key in _STORED_RECORDS):
        return []
    dtypes = sorted(
        {
            str(info.get("dtype"))
            for key, info in tensors.items()
            if key.endswith(".weight")
            and isinstance(info, dict)
            and info.get("dtype") in _QUANT_DTYPES
        }
    )
    comfy = any(key.endswith(".comfy_quant") for key in tensors)
    if not dtypes and not comfy:
        return []
    kind = " / ".join(dtypes) if dtypes else "comfy_quant"
    return [
        f"这是 ComfyUI 量化权重（{kind}）：训练器的单文件加载只认未量化的权重，"
        "或它自己导出的预量化文件（带 kohakumoss_fp8 / kohakumoss_text_quant 标记）。"
    ]


def _tokenizer_dir(root: Path) -> Path | None:
    """词表在哪：同目录、`tokenizer/` 子目录、或上一级的 `tokenizer/`（同 `tokens.tokenizer_dir`）。"""
    if any((root / name).is_file() for name in CLIP_TOKENIZER):
        return root
    for cand in (root / "tokenizer", root.parent / "tokenizer"):
        if cand.is_dir():
            return cand
    return None


def _has_template(folder: Path) -> bool:
    """词表目录里有没有训练用的对话模板（`chat_template.jinja`，或写在 tokenizer_config.json 里）。"""
    if (folder / CLIP_TEMPLATE).is_file():
        return True
    try:
        cfg = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(isinstance(cfg, dict) and cfg.get("chat_template"))


def _tokenizer_problems(folder: Path | None) -> list[str]:
    """词表与对话模板缺什么（`folder` 是 `_tokenizer_dir` 的结果）。"""
    if folder is None:
        return [
            "clip 旁边缺词表：从 MOSS-Image-Base 的 text_encoder/ 拷 tokenizer.json 和 "
            "tokenizer_config.json（放这个文件夹或它的 tokenizer/ 子目录）。"
        ]
    if not _has_template(folder):
        return [
            f"词表目录里缺 {CLIP_TEMPLATE}（没有它第一条提示词就报 chat_template not set）："
            "从 text_encoder/ 拷一份。"
        ]
    return []


def clip_problems(path: Path) -> list[str]:
    """clip 缺什么：单文件要在同目录有 `config.json` 与词表，目录要自带这两样。"""
    if path.is_dir():
        out: list[str] = []
        if not (path / CLIP_CONFIG).is_file():
            out.append(f"clip 目录里缺 {CLIP_CONFIG}：确认这是完整的 text_encoder 目录。")
        out.extend(_tokenizer_problems(_tokenizer_dir(path)))
        return out
    if not path.is_file():
        return []
    root = path.parent
    out = []
    if not ((root / CLIP_CONFIG).is_file() or (root / "text_encoder" / CLIP_CONFIG).is_file()):
        out.append(
            f"clip 旁边缺 {CLIP_CONFIG}：从 MOSS-Image-Base 的 text_encoder/ 拷一份到这个文件夹。"
        )
    out.extend(_tokenizer_problems(_tokenizer_dir(root)))
    return out


def _safetensors_in(path: Path) -> list[Path] | None:
    """目录第一层的 `.safetensors`（按名字排序）；太多或扫不完给 None（不像一套三件套）。"""
    found: list[Path] = []
    seen = 0
    try:
        with os.scandir(path) as it:
            for entry in it:
                seen += 1
                if seen > _SCAN_LIMIT:
                    return None
                if entry.name.lower().endswith(".safetensors") and entry.is_file():
                    found.append(Path(entry.path))
                    if len(found) > _BUNDLE_MAX_FILES:
                        return None
    except OSError:
        return []
    return sorted(found)


def bundle(path: Path) -> dict:
    """一个文件夹里的 Comfy 三件套：谁是谁、缺什么、clip 旁边的小文件齐不齐。

    返回 `{path, parts, files, problems[], ready}`；`files` 是 `{name, role}` 列表。
    """
    out = {
        "path": str(path),
        "parts": {name: "" for name in PART_NAMES},
        "files": [],
        "problems": [],
        "ready": False,
    }
    if not path.is_dir():
        out["problems"].append(f"这不是一个文件夹：{path}")
        return out
    items = _safetensors_in(path)
    if items is None:
        out["problems"].append("这个文件夹里的 .safetensors 太多，不像一套 Comfy 三件套。")
        return out
    found: dict[str, list[Path]] = {name: [] for name in PART_NAMES}
    for item in items:
        role = classify(item)
        out["files"].append({"name": item.name, "role": role})
        if role:
            found[role].append(item)
    for role in PART_NAMES:
        picks = found[role]
        if len(picks) == 1:
            out["parts"][role] = picks[0].as_posix()
        elif len(picks) > 1:
            names = "、".join(p.name for p in picks)
            out["problems"].append(
                f"有 {len(picks)} 个 {ROLE_LABEL[role]}（{names}）：只留一个，或把多余的挪走。"
            )
    for role in ("text_encoder", "vae"):
        if out["parts"][role] or found[role]:
            continue
        sub = path / role
        if sub.is_dir() and has_weights(sub):
            out["parts"][role] = sub.as_posix()
    for role in PART_NAMES:
        if not out["parts"][role]:
            out["problems"].append(f"这个文件夹里缺 {ROLE_LABEL[role]}（.safetensors）。")
    unknown = [item["name"] for item in out["files"] if not item["role"]]
    if unknown:
        out["problems"].append(
            "认不出这些文件是哪一个（键名和文件名都没线索）：" + "、".join(unknown) + "。"
        )
    for role in PART_NAMES:
        part = out["parts"][role]
        if not part:
            continue
        for problem in quant_problems(Path(part)):
            out["problems"].append(f"{ROLE_LABEL[role]}（{Path(part).name}）{problem}")
    clip = out["parts"]["text_encoder"]
    if clip:
        out["problems"].extend(clip_problems(Path(clip)))
    out["ready"] = not out["problems"]
    return out


def comfy_parts(path_text: str) -> dict:
    """comfy 形态的三个文件：文件夹按张量名认，单文件取同一个文件夹里的 clip / VAE。"""
    path = Path(str(path_text or "").strip())
    if path.is_dir():
        return bundle(path)["parts"]
    if path.is_file():
        sib = sibling_parts(path)
        return {"transformer": path.as_posix(), **sib}
    return {name: "" for name in PART_NAMES}


def sibling_parts(path: Path) -> dict:
    """同一个文件夹里的 clip / VAE：先找 text_encoder/ 与 vae/ 子目录，再找同目录的单文件。"""
    out = {"text_encoder": "", "vae": ""}
    bases = [path.parent, path] if path.is_dir() else [path.parent]
    for base in bases:
        if not base.is_dir():
            continue
        for name in ("text_encoder", "vae"):
            if out[name]:
                continue
            guess = base / name
            if guess.is_dir() and has_weights(guess):
                out[name] = guess.as_posix()
    if path.is_file() and path.parent.is_dir():
        hit = bundle(path.parent)
        for name in ("text_encoder", "vae"):
            if not out[name]:
                out[name] = hit["parts"][name]
    return out


def probe(path_text: str) -> dict:
    """探测一个路径属于哪种形态，并给出组件位置与问题清单。

    返回 `{mode, bundle, parts, suggested, problems[], ready}`；`problems` 为空且 `ready`
    为真才允许点火（面板只做提前拦截，最终仍以训练器 check 为准）。
    """
    text = str(path_text or "").strip()
    out = {
        "path": text,
        "mode": "unknown",
        "bundle": False,
        "parts": {"transformer": "", "text_encoder": "", "vae": ""},
        "suggested": {"text_encoder": "", "vae": ""},
        "problems": [],
        "notes": [],
        "ready": False,
    }
    if not text:
        out["problems"].append(
            "路径是空的：填完整 pipeline 目录、Comfy 文件夹（三个文件）或单个 .safetensors。"
        )
        return out
    root = Path(text)
    if not root.exists():
        out["problems"].append(f"路径不存在：{root}")
        return out

    if root.is_file():
        return _probe_file(root, out)
    return _probe_dir(root, out)


def _probe_file(root: Path, out: dict) -> dict:
    """ComfyUI 单文件：只有 DiT，文本编码器与 VAE 必须另外指。"""
    if root.suffix.lower() != ".safetensors":
        out["mode"] = "unknown"
        out["problems"].append(
            f"主权重是 {root.suffix or '（无扩展名）'}，ComfyUI 单文件形态只认 .safetensors。"
        )
        return out
    out["mode"] = "comfy"
    out["parts"]["transformer"] = root.as_posix()
    out["problems"].extend(quant_problems(root))
    out["suggested"] = sibling_parts(root)
    for name in ("text_encoder", "vae"):
        out["parts"][name] = out["suggested"][name]
    out["ready"] = bool(out["suggested"]["text_encoder"] and out["suggested"]["vae"])
    out["notes"].append("单文件里只有 DiT：clip 与 VAE 取自同一个文件夹。")
    if not out["suggested"]["text_encoder"]:
        out["problems"].append(
            "这个文件夹里没有 clip（文本编码器）：把 clip 的 .safetensors 放进同一个文件夹。"
        )
    if not out["suggested"]["vae"]:
        out["problems"].append(
            "这个文件夹里没有 VAE：把 VAE 的 .safetensors 放进同一个文件夹。"
        )
    return out


def _probe_dir(root: Path, out: dict) -> dict:
    """目录形态：先判 Comfy 文件夹，再判完整 pipeline，最后看是不是只有 DiT 或权重根。"""
    hit = bundle(root)
    if {item["role"] for item in hit["files"]} & {"text_encoder", "vae"}:
        # 同目录里有 clip / VAE 的单文件：这是一个 Comfy 文件夹。
        out["mode"] = "comfy"
        out["bundle"] = True
        out["parts"] = dict(hit["parts"])
        out["suggested"] = {
            "text_encoder": hit["parts"]["text_encoder"],
            "vae": hit["parts"]["vae"],
        }
        out["problems"].extend(hit["problems"])
        out["ready"] = hit["ready"]
        return out

    inner = {name: root / name for name in PIPELINE_PARTS}
    weights_in = {name: has_weights(path) for name, path in inner.items()}
    if all(weights_in.values()):
        out["mode"] = "pipeline"
        out["parts"] = {name: inner[name].as_posix() for name in PIPELINE_PARTS}
        out["ready"] = True
        return out

    if any(path.is_dir() for path in inner.values()):
        # 有子目录但某个缺权重：仍然是 pipeline 意图，把缺的说清楚。
        out["mode"] = "pipeline"
        out["parts"] = {name: inner[name].as_posix() for name in PIPELINE_PARTS}
        missing = [name for name, ok in weights_in.items() if not ok]
        out["problems"].append(
            "完整目录缺组件：" + "、".join(f"{name}/（没有权重文件）" for name in missing)
            + "。补齐，或换成 Comfy 文件夹（三个 .safetensors 放一起）。"
        )
        return out

    variant = _variant_child(root)
    if variant is not None:
        names = "/".join(sorted(p.name for p in root.iterdir() if p.is_dir() and p.name in VARIANT_DIRS))
        out["notes"].append(f"目录下是权重根（{names}/），按版本下钻一级：{variant.name}/")
        return _probe_dir(variant, out)

    if has_weights(root):
        # 有权重但没有组件子目录：只有 DiT 的目录（面板不再支持这种形态）。
        out["mode"] = "transformer"
        out["parts"]["transformer"] = root.as_posix()
        out["problems"].append(
            "这个目录只有 DiT（原生 transformer 形态已移除）："
            "换成含 transformer/ text_encoder/ vae/ 的完整目录，"
            "或把 clip 和 VAE 与它放进同一个文件夹（Comfy 文件夹）。"
        )
        return out

    out["mode"] = "unknown"
    out["problems"].append(
        f"这个目录里没有权重文件（找 .safetensors / .bin / .pt）：{root}"
    )
    for hint in _child_hints(root):
        out["notes"].append(hint)
    return out


def _child_hints(root: Path, limit: int = 12) -> list[str]:
    """选到了上一层目录时给一句「你大概想选的是哪个」。"""
    hints = []
    try:
        children = [c for c in root.iterdir() if c.is_dir()][:limit]
    except OSError:
        return hints
    for child in children:
        if all((child / name).is_dir() for name in PIPELINE_PARTS):
            hints.append(f"子目录 {child.name}/ 看起来是完整 pipeline：把路径改成 {child.as_posix()}")
        elif (child / "transformer").is_dir():
            hints.append(f"子目录 {child.name}/ 里有 transformer/：路径改成 {child.as_posix()}")
        if len(hints) >= 3:
            break
    return hints


def _variant_child(root: Path):
    """权重根（`base/` + `sft/`）-> 该用哪个（有 base 就优先，说明在 notes 里）。"""
    dirs = {name: root / name for name in VARIANT_DIRS if (root / name).is_dir()}
    if not dirs:
        return None
    if len(dirs) == 1:
        return next(iter(dirs.values()))
    return dirs["base"]
