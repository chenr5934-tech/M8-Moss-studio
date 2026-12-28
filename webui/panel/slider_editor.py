"""Backend for the panel's sample-pair editor (image list + scene caption file).

The editor lists images from a chosen dataset directory and stores one
content / positive / negative entry per image as a scene JSON file under the
slider work directory (or the path already set in SLIDER_SCENE_FILE).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import layers

__all__ = [
    "IMAGE_EXTS",
    "MAX_IMAGES",
    "default_scene_path",
    "display_path",
    "image_path",
    "load_items",
    "resolve_path",
    "save_items",
    "scan_images",
    "scene_path_for",
]

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
MAX_IMAGES = 500
MAX_IMAGE_BYTES = 64 * 1024 * 1024
_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", "cache"}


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
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        doc = json.loads(text)
    except ValueError:
        doc = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(doc, dict):
        doc = doc.get("scenes") or doc.get("pairs") or doc.get("items") or []
    if not isinstance(doc, list):
        return []
    return [item for item in doc if isinstance(item, dict)]


def _item_fields(raw: dict) -> dict:
    return {
        "content": str(raw.get("content") or raw.get("base") or ""),
        "positive": str(raw.get("positive") or raw.get("day") or ""),
        "negative": str(raw.get("negative") or raw.get("night") or ""),
        "landscape": bool(raw.get("landscape", False)),
    }


def load_items(scene_path: Path, images: list[dict]) -> list[dict]:
    """Merge saved annotations onto `images` (by `image` field, else by index)."""
    saved = _raw_items(Path(scene_path))
    by_image: dict[str, dict] = {}
    has_image_field = False
    for item in saved:
        name = str(item.get("image") or "").replace("\\", "/").strip()
        if name:
            has_image_field = True
            by_image.setdefault(name, item)
    out = []
    for index, image in enumerate(images):
        name = str(image.get("image") or "")
        raw = None
        if has_image_field:
            raw = by_image.get(name.replace("\\", "/"))
        elif index < len(saved):
            raw = saved[index]
        fields = (
            _item_fields(raw)
            if isinstance(raw, dict)
            else {"content": "", "positive": "", "negative": "", "landscape": False}
        )
        out.append({"image": name, "path": image.get("path", ""), "size": image.get("size", 0), **fields})
    return out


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
