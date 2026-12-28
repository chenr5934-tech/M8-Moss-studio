"""Sample rows for the generic slider trainer.

A row carries the shared content caption plus its positive (+1) and negative (-1)
endpoint captions. Custom sample files are JSON lists, {"scenes": [...]} objects or
JSONL; `build_scenes` returns their rows capped by `limit`.
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["build_scenes", "load_scene_file"]


def load_scene_file(path: str | Path) -> list[dict]:
    """Read a custom sample file (JSON list/object or JSONL).

    Every sample needs the shared content caption and both endpoint captions:
    `content`/`base`, plus `positive`/`day` and `negative`/`night`.
    """
    raw = Path(path).read_text(encoding="utf-8")
    text = raw.strip()
    if not text:
        raise ValueError(f"scene file is empty: {path}")
    try:
        doc = json.loads(text)
    except ValueError:
        doc = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(doc, dict):
        doc = doc.get("scenes") or doc.get("pairs") or doc.get("items")
    if not isinstance(doc, list):
        raise ValueError("scene file must hold a JSON list, {scenes: [...]} or JSONL")
    rows = []
    for slot, item in enumerate(doc):
        if not isinstance(item, dict):
            raise ValueError(f"scene #{slot} is not an object")
        base = item.get("content") or item.get("base") or item.get("prompt")
        positive = item.get("positive") or item.get("day")
        negative = item.get("negative") or item.get("night")
        if not (isinstance(base, str) and base.strip()):
            raise ValueError(f"scene #{slot} is missing content")
        if not (isinstance(positive, str) and positive.strip()):
            raise ValueError(f"scene #{slot} is missing positive")
        if not (isinstance(negative, str) and negative.strip()):
            raise ValueError(f"scene #{slot} is missing negative")
        rows.append(
            {
                "slot": slot,
                "id": item.get("id", slot),
                "source": str(item.get("source") or ""),
                "image": str(item.get("image") or ""),
                "landscape": bool(item.get("landscape", False)),
                "base": base.strip(),
                "day": positive.strip(),
                "night": negative.strip(),
            }
        )
    if not rows:
        raise ValueError(f"scene file holds no samples: {path}")
    return rows


def build_scenes(mode: str, scene_file: str = "", limit: int = 0) -> list[dict]:
    """Rows for the custom sample description source."""
    if mode != "custom":
        raise ValueError(f"unsupported slider data mode: {mode!r}")
    rows = load_scene_file(scene_file)
    if limit and limit > 0:
        rows = rows[:limit]
    for slot, row in enumerate(rows):
        row["slot"] = slot
    return rows
