"""导出清单汇总 + 复制到统一目录。

PRD B3 / P1-1 / P1-2：所有 run 的 `export/` 集中呈现，能按步数排序、能看到体积与时间，
能一键复制到面板级统一目录（**只复制文件，不改任何训练配置** —— 遵守 AUDIT C 边界）。

输出文件名规则（`training/build/model.py:export`）：
- 没填 EXPORT_DIR：`<OUTPUT_DIR>/<RUN_NAME>/export/<name>--stepNNNNNNNN-<fmt>.safetensors`
- 填了 EXPORT_DIR：`<EXPORT_DIR>/<EXPORT_NAME 或 RUN_NAME>/<name>--stepNNNNNNNN-<fmt>.safetensors`
  （相对路径按仓库根算，训练器的工作目录就是仓库根）
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

__all__ = [
    "DEFAULT_UNIFIED",
    "copy_exports",
    "export_dirs",
    "list_exports",
    "parse_export_name",
    "reveal_path",
    "reveal_targets",
]

HERE = Path(__file__).resolve().parent
_REPO = HERE.parent.parent
DEFAULT_UNIFIED = _REPO / "runs" / "_exports"

_NAME = re.compile(r"^(?P<stem>.+?)--step(?P<step>\d+)-(?P<fmt>[A-Za-z0-9_]+)\.safetensors$", re.I)


def parse_export_name(name: str) -> dict:
    """`xxx--step00000800-comfy.safetensors` -> {stem, step, format}；不符规则给 0/空。"""
    match = _NAME.match(str(name or ""))
    if not match:
        return {"stem": Path(str(name or "")).stem, "step": 0, "format": ""}
    return {
        "stem": match.group("stem"),
        "step": int(match.group("step")),
        "format": match.group("fmt").lower(),
    }


def _run_config(run_dir: Path) -> dict:
    """run 的 config.json；没有或坏了给空字典。"""
    try:
        data = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _run_export_dirs(run_dir: Path) -> list[tuple[Path, str]]:
    """这个 run 可能导出到的目录，连同它显示用的 run 名。"""
    dirs = [(run_dir / "export", run_dir.name)]
    cfg = _run_config(run_dir)
    raw = str(cfg.get("EXPORT_DIR") or "").strip()
    if not raw:
        return dirs
    base = Path(raw)
    if not base.is_absolute():
        base = _REPO / base
    name = str(cfg.get("EXPORT_NAME") or cfg.get("RUN_NAME") or "").strip() or run_dir.name
    dirs.append((base / name, name))
    return dirs


def _fallback_dirs() -> list[tuple[Path, str]]:
    """默认导出根 `outputs/lora` 下的分组目录。

    命令行起的 run 没有 config.json，EXPORT_DIR 无从得知；框架默认（base_lora.py）
    把每个 run 的导出放在以它命名的那一层里。
    """
    root = _REPO / "outputs" / "lora"
    if not root.is_dir():
        return []
    try:
        subs = sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return []
    return [(p, p.name) for p in subs]


def _dir_created(folder: Path, files) -> float:
    """导出文件夹的创建时间（epoch 秒）。

    Windows 的 `st_ctime` 就是创建时间，macOS / BSD 有 `st_birthtime`；Linux 没有可移植的
    创建时间，用文件夹里最老的那个文件顶上。
    """
    try:
        st = folder.stat()
    except OSError:
        st = None
    if st is not None:
        if hasattr(st, "st_birthtime"):
            return float(st.st_birthtime)
        if os.name == "nt":
            return float(st.st_ctime)
    mtimes = []
    for path in files:
        try:
            mtimes.append(path.stat().st_mtime)
        except OSError:
            continue
    return float(min(mtimes)) if mtimes else 0.0


def export_dirs(run_dirs) -> list[Path]:
    """复制时允许的源目录：每个 run 的导出目录 + 兜底的分组目录。"""
    dirs: list[Path] = []
    for raw in run_dirs or []:
        dirs.extend(d for d, _ in _run_export_dirs(Path(raw)))
    dirs.extend(d for d, _ in _fallback_dirs())
    return dirs


def list_exports(run_dirs, unified: Path | str = "") -> dict:
    """汇总所有 run 的导出文件（按步数从大到小），附带统一目录的现状。"""
    items: list[dict] = []
    seen: set[Path] = set()
    entries: list[tuple[Path, Path, str]] = []
    for raw in run_dirs or []:
        run_dir = Path(raw)
        entries.extend((d, run_dir, label) for d, label in _run_export_dirs(run_dir))
    entries.extend((d, d, label) for d, label in _fallback_dirs())
    for export_dir, run_dir, label in entries:
        if not export_dir.is_dir():
            continue
        try:
            files = sorted(export_dir.glob("*.safetensors"))
        except OSError:
            continue
        created = _dir_created(export_dir, files)
        for path in files:
            try:
                key = path.resolve()
            except OSError:
                key = path
            if key in seen:
                continue
            seen.add(key)
            try:
                stat = path.stat()
            except OSError:
                continue
            meta = parse_export_name(path.name)
            items.append({
                "rel": path.as_posix(),
                "path": path.as_posix(),
                "name": path.name,
                "run": label,
                "run_dir": run_dir.as_posix(),
                "dir_created": created,
                "step": meta["step"],
                "format": meta["format"],
                "stem": meta["stem"],
                "size": stat.st_size,
                "mtime": stat.st_mtime,
                "time": time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime)),
            })
    items.sort(key=lambda x: (-int(x.get("step") or 0), -float(x.get("mtime") or 0)))
    target = Path(unified) if unified else DEFAULT_UNIFIED
    return {
        "items": items,
        "total": len(items),
        "bytes": sum(int(x.get("size") or 0) for x in items),
        "unified": _unified_state(target),
    }


def _unified_state(target: Path) -> dict:
    count, total = 0, 0
    if target.is_dir():
        try:
            for path in target.glob("*.safetensors"):
                try:
                    total += path.stat().st_size
                    count += 1
                except OSError:
                    continue
        except OSError:
            pass
    return {"dir": target.as_posix(), "count": count, "bytes": total}


def _guard(path: Path, allowed: set[Path] | None = None) -> str:
    """只允许复制「导出目录里的 .safetensors」；返回空串表示可以。

    `allowed` 是服务端算出来的导出目录白名单；不给时退回「父目录必须叫 export」。
    """
    if path.suffix.lower() != ".safetensors":
        return "不是 .safetensors"
    if not path.is_file():
        return "文件不存在"
    try:
        parent = path.parent.resolve()
    except OSError:
        return "路径不可读"
    if allowed is None:
        if parent.name != "export":
            return "不在 export/ 目录里"
    elif parent not in allowed:
        return "不在导出目录里"
    return ""


def _allowed_dirs(export_dirs) -> set[Path] | None:
    """解析后的导出目录白名单；None 表示没有白名单（退回旧的边界）。"""
    if export_dirs is None:
        return None
    allowed: set[Path] = set()
    for d in export_dirs:
        try:
            allowed.add(Path(d).resolve())
        except OSError:
            continue
    return allowed


def reveal_targets(rels, export_dirs=None) -> dict:
    """要在文件管理器里定位的文件：每个文件夹取选中的第一个，其余的记进 `skipped`。

    定位一个文件就是打开它所在的文件夹并选中它；不在导出目录里的路径一律拒绝。
    """
    allowed = _allowed_dirs(export_dirs)
    targets: list[dict] = []
    seen: set[Path] = set()
    skipped: list[dict] = []
    for raw in rels or []:
        text = str(raw or "").strip()
        if not text:
            continue
        source = Path(text)
        reason = _guard(source, allowed)
        if reason:
            skipped.append({"rel": text, "reason": reason})
            continue
        folder = source.parent
        if folder in seen:
            continue
        seen.add(folder)
        targets.append({"path": source.as_posix(), "dir": folder.as_posix()})
    return {"ok": bool(targets) or not skipped, "targets": targets, "skipped": skipped}


def reveal_path(path: Path) -> bool:
    """在系统文件管理器里打开 `path` 所在的文件夹并选中它；没有可用的打开方式时给 False。"""
    target = str(path)
    try:
        if sys.platform == "win32":
            # 传字符串而不是列表：list2cmdline 会把 `/select,...` 整个括进引号，资源管理器不认
            subprocess.Popen(f'explorer /select,"{target}"')
            return True
        if sys.platform == "darwin":
            return subprocess.run(["open", "-R", target], check=False).returncode == 0
        opener = shutil.which("xdg-open")
        if not opener:
            return False
        return subprocess.run([opener, str(path.parent)], check=False).returncode == 0
    except OSError:
        return False


def copy_exports(rels, target_dir: Path | str = "", roots=None, export_dirs=None) -> dict:
    """把选中的导出文件复制到统一目录；重名不覆盖（记进 `skipped`）。

    `export_dirs` 是允许的源目录（服务端按 run 配置算出来），给了就以它为准；
    不给时退回旧的两条边界：父目录必须叫 export，且源文件落在 `roots` 里。
    """
    target = Path(target_dir) if str(target_dir or "").strip() else DEFAULT_UNIFIED
    if not str(target.name or "").strip():
        return {"ok": False, "error": "目标目录不合法", "copied": [], "skipped": []}
    root_list = [Path(r).resolve() for r in (roots or []) if str(r or "").strip()]
    allowed = _allowed_dirs(export_dirs)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"ok": False, "error": f"建不出目录 {target}：{exc}", "copied": [], "skipped": []}

    copied: list[dict] = []
    skipped: list[dict] = []
    total = 0
    for raw in rels or []:
        text = str(raw or "").strip()
        if not text:
            continue
        source = Path(text)
        reason = _guard(source, allowed)
        if not reason and root_list and allowed is None:
            try:
                resolved = source.resolve()
            except OSError:
                resolved = source
            if not any(root == resolved.parent.parent or root in resolved.parents
                       for root in root_list):
                reason = "不在 run 目录里"
        if reason:
            skipped.append({"rel": text, "reason": reason})
            continue
        dest = target / source.name
        if dest.exists():
            skipped.append({"rel": text, "reason": f"目标已有同名文件：{dest.name}"})
            continue
        try:
            shutil.copy2(source, dest)
        except OSError as exc:
            skipped.append({"rel": text, "reason": f"复制失败：{exc}"})
            continue
        try:
            size = dest.stat().st_size
        except OSError:
            size = 0
        total += size
        copied.append({"rel": text, "name": dest.name, "path": dest.as_posix(),
                       "size": size, "target": dest.as_posix()})
    return {
        "ok": bool(copied) or not skipped,
        "copied": copied,
        "skipped": skipped,
        "dir": target.as_posix(),
        "bytes": total,
        "count": len(copied),
    }
