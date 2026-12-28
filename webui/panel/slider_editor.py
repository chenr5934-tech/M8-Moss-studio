"""Backend for the panel's text-first sample editor.

The editor stores content / positive / negative sample rows in a JSON file under
the slider work directory (or the path already set in SLIDER_SCENE_FILE). Rows can
be typed by hand, imported from text pairs, or seeded from an image directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import layers

__all__ = [
    "DEFAULT_IMPORT_CONTENT",
    "IMAGE_EXTS",
    "MAX_IMAGES",
    "default_scene_path",
    "display_path",
    "image_path",
    "load_items",
    "load_saved_items",
    "parse_text_pairs",
    "parse_text_pairs_report",
    "resolve_path",
    "save_items",
    "scan_images",
    "scene_path_for",
]

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
MAX_IMAGES = 500
MAX_IMAGE_BYTES = 64 * 1024 * 1024
_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", "cache"}
DEFAULT_IMPORT_CONTENT = "detailed illustration, natural lighting"


def resolve_path(raw: str | Path) -> Path:
    """Relative paths resolve against the repository root."""
    text = str(raw or "").strip()
    if not text:
        return Path("")
    path = Path(text)
    return path if path.is_absolute() else layers.REPO / path


def display_path(path: Path) -> str:
    """Repository-relative posix path when inside the repo, else absolute posix."""
    try:
        return path.resolve().relative_to(layers.REPO.resolve()).as_posix()
    except (ValueError, OSError):
        return path.as_posix()


def default_scene_path(work_dir: str = "") -> Path:
    """The sample description file the editor saves to when SLIDER_SCENE_FILE is empty."""
    base = resolve_path(work_dir or "datasets/slider")
    return base / "sample_pairs.json"


def scene_path_for(scene: str = "", work_dir: str = "") -> Path:
    text = str(scene or "").strip()
    if text:
        return resolve_path(text)
    return default_scene_path(work_dir)


def image_path(raw: str) -> Path:
    """Validate a local image path for the preview endpoint."""
    path = resolve_path(raw)
    if not path.is_file():
        raise ValueError(f"image not found: {path}")
    if path.suffix.lower() not in IMAGE_EXTS:
        raise ValueError("only png / jpg / jpeg / webp images can be previewed")
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError("image is larger than 64 MB")
    return path


def scan_images(folder: str, limit: int = MAX_IMAGES) -> tuple[list[dict], int]:
    """(images, total) under `folder`: sorted relative names of image files."""
    root = resolve_path(folder)
    if not str(folder or "").strip():
        raise ValueError("no dataset image directory selected")
    if not root.is_dir():
        raise ValueError(f"dataset image directory not found: {root}")
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")
        )
        for name in filenames:
            if Path(name).suffix.lower() not in IMAGE_EXTS:
                continue
            path = Path(dirpath) / name
            try:
                rel = path.relative_to(root).as_posix()
            except ValueError:
                rel = name
            found.append((rel, path))
    found.sort(key=lambda pair: pair[0])
    images = []
    for rel, path in found[: max(1, int(limit))]:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        images.append({"image": rel, "path": path.as_posix(), "size": size})
    return images, len(found)


def _raw_items(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []
    try:
        doc = json.loads(text)
    except ValueError:
        rows = []
        for lineno, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
            except ValueError as exc:
                raise ValueError(
                    f"{path.name}: line {lineno} is not valid JSON: {exc}"
                ) from None
            if not isinstance(item, dict):
                raise ValueError(f"{path.name}: line {lineno} is not a JSON object")
            rows.append(item)
        return rows
    if isinstance(doc, dict):
        found = False
        for key in ("scenes", "pairs", "items", "samples"):
            if key in doc:
                doc = doc[key]
                found = True
                break
        if not found:
            raise ValueError(
                f"{path.name}: JSON object must hold scenes / pairs / items / samples"
            )
    if not isinstance(doc, list):
        raise ValueError(
            f"{path.name}: sample file must hold a JSON list, {{scenes: [...]}} or JSONL"
        )
    out = []
    for index, item in enumerate(doc):
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}: entry #{index + 1} is not a JSON object")
        out.append(item)
    return out


def _item_fields(raw: dict) -> dict:
    return {
        "content": str(raw.get("content") or raw.get("base") or ""),
        "positive": str(raw.get("positive") or raw.get("day") or ""),
        "negative": str(raw.get("negative") or raw.get("night") or ""),
        "landscape": bool(raw.get("landscape", False)),
    }


def load_items(scene_path: Path, images: list[dict]) -> list[dict]:
    """Merge saved annotations onto `images` and keep saved text-only rows.

    Rows with an explicit empty `image` stay text samples; legacy rows missing
    the `image` key match images by index when no named image rows exist.
    """
    saved = _raw_items(Path(scene_path))
    by_image: dict[str, dict] = {}
    unnamed_raw: list[dict] = []
    text_raw: list[dict] = []
    legacy_raw: list[dict] = []
    for item in saved:
        has_image_key = "image" in item
        name = (
            str(item.get("image") or "").replace("\\", "/").strip()
            if has_image_key
            else ""
        )
        if name:
            by_image.setdefault(name, item)
            continue
        unnamed_raw.append(item)
        if has_image_key:
            text_raw.append(item)
        else:
            legacy_raw.append(item)
    out = []
    for index, image in enumerate(images):
        name = str(image.get("image") or "")
        raw = None
        if by_image:
            raw = by_image.get(name.replace("\\", "/"))
        elif index < len(legacy_raw):
            raw = legacy_raw[index]
        fields = (
            _item_fields(raw)
            if isinstance(raw, dict)
            else {"content": "", "positive": "", "negative": "", "landscape": False}
        )
        out.append({"image": name, "path": image.get("path", ""), "size": image.get("size", 0), **fields})
    trailing = unnamed_raw if by_image else text_raw
    for raw in trailing:
        fields = _item_fields(raw)
        if fields["content"] or fields["positive"] or fields["negative"]:
            out.append({"image": "", "path": "", "size": 0, **fields})
    return out


def load_saved_items(scene_path: str | Path) -> list[dict]:
    """Read saved sample rows from the description file (no image directory needed)."""
    path = resolve_path(scene_path)
    out = []
    for raw in _raw_items(path):
        fields = _item_fields(raw)
        image = str(raw.get("image") or "")
        out.append({"image": image, "path": "", "size": 0, **fields})
    return out


def _import_row(content: str, positive: str, negative: str, image: str = "",
                landscape: bool = False,
                fallback_content: str = DEFAULT_IMPORT_CONTENT) -> dict:
    pos = positive.strip()
    neg = negative.strip()
    if not pos or not neg:
        raise ValueError("positive and negative are required")
    missing = not content.strip()
    text = content.strip() or (fallback_content.strip() or DEFAULT_IMPORT_CONTENT)
    row = {
        "image": image.strip(),
        "content": text,
        "positive": pos,
        "negative": neg,
        "landscape": bool(landscape),
    }
    if missing:
        row["_default_content"] = True
    return row


def _row_from_object(raw, label: str, fallback_content: str) -> dict:
    if isinstance(raw, (list, tuple)):
        parts = [str(p) for p in raw]
        if len(parts) == 2:
            return _import_row("", parts[0], parts[1], fallback_content=fallback_content)
        if len(parts) == 3:
            return _import_row(parts[0], parts[1], parts[2], fallback_content=fallback_content)
        raise ValueError(f"{label}: expected 2 or 3 columns")
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: expected an object or list")
    content = str(raw.get("content") or raw.get("base") or raw.get("prompt") or "")
    positive = str(raw.get("positive") or raw.get("day") or "")
    negative = str(raw.get("negative") or raw.get("night") or "")
    try:
        return _import_row(
            content, positive, negative,
            str(raw.get("image") or ""), bool(raw.get("landscape", False)),
            fallback_content=fallback_content,
        )
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from None


def _row_from_columns(parts: list[str], label: str, fallback_content: str) -> dict:
    parts = [p.strip() for p in parts]
    if len(parts) == 2:
        return _import_row("", parts[0], parts[1], fallback_content=fallback_content)
    if len(parts) == 3:
        return _import_row(parts[0], parts[1], parts[2], fallback_content=fallback_content)
    raise ValueError(
        f"{label}: expected 2 columns (positive, negative) or 3 columns "
        "(content, positive, negative)"
    )


def parse_text_pairs_report(text: str, filename: str = "",
                             default_content: str = "") -> dict:
    """Parse imported text pairs and report rows that used the default content."""
    fallback = str(default_content or "").strip() or DEFAULT_IMPORT_CONTENT
    raw = str(text or "").lstrip("\ufeff")
    if not raw.strip():
        raise ValueError("text is empty")
    rows: list[dict] = []
    try:
        doc = json.loads(raw)
    except ValueError:
        doc = None
        lines = raw.splitlines()
        meaningful = [
            (lineno, line.strip())
            for lineno, line in enumerate(lines, 1)
            if line.strip() and not line.lstrip().startswith(("#", "//"))
        ]
        if meaningful and all(s.startswith(("{", "[")) for _, s in meaningful):
            for lineno, line in meaningful:
                try:
                    obj = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"line {lineno}: {exc}") from None
                rows.append(_row_from_object(obj, f"line {lineno}", fallback))
        else:
            for lineno, line in enumerate(lines, 1):
                raw_line = line.rstrip("\r\n")
                s = raw_line.strip()
                if not s or s.startswith(("#", "//")):
                    continue
                if "\t" in raw_line:
                    parts = raw_line.split("\t")
                elif "||" in s:
                    parts = s.split("||")
                else:
                    raise ValueError(
                        f"line {lineno}: expected tab or || separated columns "
                        "(positive, negative) or (content, positive, negative)"
                    )
                rows.append(_row_from_columns(parts, f"line {lineno}", fallback))
    else:
        if isinstance(doc, dict):
            doc = doc.get("scenes") or doc.get("pairs") or doc.get("items") or doc.get("samples")
        if not isinstance(doc, list):
            raise ValueError("JSON must hold a list, {scenes: [...]}, or JSONL")
        for index, item in enumerate(doc):
            rows.append(_row_from_object(item, f"entry #{index + 1}", fallback))
    if not rows:
        raise ValueError(f"no sample pairs found{(' in ' + str(filename)) if filename else ''}")
    if len(rows) > MAX_IMAGES:
        raise ValueError(f"too many sample pairs (limit {MAX_IMAGES})")
    defaulted = [index for index, row in enumerate(rows) if row.pop("_default_content", False)]
    return {
        "items": rows,
        "count": len(rows),
        "defaulted": len(defaulted),
        "defaulted_indices": defaulted,
        "default_content": fallback,
    }


def parse_text_pairs(text: str, filename: str = "",
                     default_content: str = "") -> list[dict]:
    """Parse imported text pairs into sample rows (see parse_text_pairs_report)."""
    return parse_text_pairs_report(text, filename, default_content)["items"]


def save_items(path: str | Path, items: list) -> dict:
    """Validate and write the scene JSON (`content/positive/negative/image`)."""
    target = resolve_path(path)
    if not str(target):
        raise ValueError("sample description file path is empty")
    if not isinstance(items, list) or not items:
        raise ValueError("no sample entries to save")
    rows = []
    missing = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"entry #{index} is not an object")
        fields = _item_fields(item)
        name = str(item.get("image") or f"#{index + 1}")
        lack = [key for key in ("content", "positive", "negative") if not fields[key].strip()]
        if lack:
            missing.append(f"{name} ({', '.join(lack)})")
            continue
        rows.append(
            {
                "image": str(item.get("image") or ""),
                "content": fields["content"].strip(),
                "positive": fields["positive"].strip(),
                "negative": fields["negative"].strip(),
                "landscape": bool(fields["landscape"]),
            }
        )
    if missing:
        raise ValueError("missing descriptions: " + "; ".join(missing[:8]))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return {"path": display_path(target), "count": len(rows)}
