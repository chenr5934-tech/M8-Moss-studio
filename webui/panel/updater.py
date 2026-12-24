"""更新检测与一键拉取同步（纯标准库，支持 Git 仓库、便携包与源码工作区）。

- Git 形态（含 `.git`）：通过 `git fetch` 检测远端新提交与变更文件；同步走
  `git pull --ff-only`，本地有未提交的跟踪文件改动时拒绝覆盖。
- 便携包形态（无 `.git`）：对比远端 `MANIFEST.sha256` 与本地清单，并通过 GitHub
  REST API 读取提交记录；同步时下载仓库 zip 到临时目录，逐文件核对远端 SHA256
  与安全路径后原子替换，绝不碰模型、数据集、运行记录、队列与 `.venv/`。
- 源码工作区（Git 仓库但 origin 不是发布仓库）：只跟踪发布仓库的提交、版本与
  更新日志，不把便携包文件写回源码，同步操作一律拒绝。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

DEFAULT_REPO = os.environ.get("DANLU_UPDATE_REPO", "chenr5934-tech/M8-Moss-studio").strip()
DEFAULT_BRANCH = os.environ.get("DANLU_UPDATE_BRANCH", "main").strip() or "main"
MANIFEST_NAME = "MANIFEST.sha256"
CHANGELOG_NAME = "CHANGELOG.md"
UA = "danlu-panel-updater/1.0"
MAX_ZIP_BYTES = 64 * 1024 * 1024
MAX_CHANGELOG_BYTES = 64 * 1024

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_BRANCH_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
_PROTECTED_PREFIXES = (
    ".git/",
    ".venv/",
    "python/",
    ".portable/",
    "models/",
    "datasets/",
    "runs/",
    "outputs/",
    "webui/logs/",
    "webui/static/bg/",
    "webui/.preview/",
)
_PROTECTED_FILES = frozenset({
    "webui/queue.json",
    "webui/.schema_cache.json",
    "webui/.panel_out.log",
    "webui/.panel_err.log",
})


def _valid_repo(repo: str) -> str:
    text = (repo or DEFAULT_REPO).strip()
    if not _REPO_RE.match(text):
        return DEFAULT_REPO
    return text


def _valid_branch(branch: str) -> str:
    text = (branch or DEFAULT_BRANCH).strip()
    if not _BRANCH_RE.match(text) or ".." in text or text.startswith("/"):
        return DEFAULT_BRANCH
    return text


def _parse_github_slug(remote_url: str) -> str:
    text = (remote_url or "").strip()
    m = re.search(r"github\.com[:/]([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$", text)
    return m.group(1) if m else ""


def _safe_rel(rel: str) -> str | None:
    text = str(rel or "").replace("\\", "/")
    if not text or text.startswith("/"):
        return None
    parts = text.split("/")
    if any(not p or p in ("..", ".") or ":" in p or p.endswith((".", " ")) for p in parts):
        return None
    norm = "/".join(parts)
    folded = "/".join(p.rstrip(" .").casefold() for p in parts)
    if folded == ".git" or folded in {p.casefold() for p in _PROTECTED_FILES}:
        return None
    if any(folded.startswith(p.casefold()) for p in _PROTECTED_PREFIXES):
        return None
    if any(p.casefold() == "__pycache__" for p in parts) or folded.endswith((".pyc", ".pyo", ".pyd")):
        return None
    return norm


def _safe_target(root: Path, rel: str) -> Path | None:
    """Resolve a manifest path without allowing a symlinked parent to escape root."""
    norm = _safe_rel(rel)
    if norm is None:
        return None
    base = Path(root).resolve()
    target = base.joinpath(*norm.split("/"))
    try:
        target.resolve(strict=False).relative_to(base)
    except (OSError, ValueError, RuntimeError):
        return None
    return target


def _parse_manifest(text: str) -> dict[str, tuple[str, int]]:
    rows: dict[str, tuple[str, int]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 2)
        if len(parts) != 3:
            continue
        digest, size_text, rel = parts
        norm = _safe_rel(rel)
        if norm is None:
            continue
        try:
            size = int(size_text)
            if not re.fullmatch(r"[0-9a-fA-F]{64}", digest) or size < 0:
                continue
            rows[norm] = (digest.lower(), size)
        except ValueError:
            continue
    return rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_changelog(root: Path) -> str:
    path = root / CHANGELOG_NAME
    if not path.is_file():
        return ""
    try:
        raw = path.read_bytes()[:MAX_CHANGELOG_BYTES]
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _read_pkg_meta(root: Path) -> dict:
    path = root / "package.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _has_git(root: Path) -> bool:
    return (root / ".git").exists() and shutil.which("git") is not None


def _is_release_source_checkout(root: Path) -> bool:
    """A source checkout from another project checks the configured portable release."""
    if not _has_git(root):
        return False
    _, origin_url, _ = _run_git(root, ["config", "--get", "remote.origin.url"])
    slug = _parse_github_slug(origin_url)
    return bool(slug and slug.casefold() != _valid_repo(DEFAULT_REPO).casefold())


def _run_git(root: Path, args: list[str], timeout: int = 30, *, strip_output: bool = True) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C.UTF-8"
    try:
        proc = subprocess.run(
            ["git", "-C", str(root)] + args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
        )
        stdout = proc.stdout or ""
        return proc.returncode, stdout.strip() if strip_output else stdout, (proc.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return 124, "", f"git 命令超时（>{timeout}s）"
    except OSError as exc:
        return 127, "", str(exc)


def _git_commits(root: Path, rev_range: str, limit: int = 20) -> list[dict]:
    sep = "\x1f"
    fmt = f"%H{sep}%h{sep}%s{sep}%an{sep}%aI"
    code, out, _ = _run_git(root, ["log", f"-n{limit}", f"--pretty=format:{fmt}", rev_range])
    if code != 0 or not out:
        return []
    items = []
    for line in out.splitlines():
        parts = line.split(sep, 4)
        if len(parts) != 5:
            continue
        items.append({
            "sha": parts[0],
            "short": parts[1],
            "message": parts[2],
            "author": parts[3],
            "date": parts[4],
        })
    return items


def _git_dirty_files(root: Path) -> list[str]:
    code, out, _ = _run_git(
        root, ["status", "--porcelain=v1", "-z", "--untracked-files=no"], strip_output=False
    )
    if code != 0 or not out:
        return []
    rows = [item for item in out.split("\0") if item]
    dirty = []
    i = 0
    while i < len(rows):
        row = rows[i]
        if len(row) >= 4:
            dirty.append(row[3:])
            if row[:2].strip()[:1] in ("R", "C") and i + 1 < len(rows):
                i += 1
                dirty.append(rows[i])
        i += 1
    return dirty


def _git_diff_files(root: Path, rev_range: str) -> list[dict]:
    code, out, _ = _run_git(root, ["diff", "--name-status", rev_range])
    if code != 0 or not out:
        return []
    rows = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            status = parts[0][:1]
            if status == "R" and len(parts) >= 3:
                rows.append({"status": "D", "path": parts[-2]})
                rows.append({"status": "A", "path": parts[-1]})
            else:
                rows.append({"status": status if status in ("A", "M", "D") else "M", "path": parts[-1]})
    return rows


def _http_get(url: str, timeout: int = 12, max_bytes: int = 4 * 1024 * 1024) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": UA,
            "Accept": "application/vnd.github+json, text/plain, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        chunks = []
        total = 0
        while True:
            block = resp.read(1 << 16)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise ValueError("远端响应过大，已中止下载")
            chunks.append(block)
    return b"".join(chunks)


def _parse_commit_atom(raw: bytes, limit: int = 15) -> list[dict]:
    try:
        feed = ET.fromstring(raw)
    except ET.ParseError:
        return []
    commits = []
    for entry in feed.findall("atom:entry", _ATOM_NS):
        entry_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        sha = entry_id.rsplit("/", 1)[-1].lower()
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            continue
        message = " ".join((entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").split())
        commits.append({
            "sha": sha,
            "short": sha[:7],
            "message": message,
            "author": (entry.findtext("atom:author/atom:name", default="", namespaces=_ATOM_NS) or "").strip(),
            "date": (entry.findtext("atom:updated", default="", namespaces=_ATOM_NS) or "").strip(),
        })
        if len(commits) >= limit:
            break
    return commits


def _fetch_github_commits(repo: str, branch: str, limit: int = 15) -> tuple[list[dict], str]:
    atom_url = f"https://github.com/{repo}/commits/{branch}.atom"
    try:
        commits = _parse_commit_atom(_http_get(atom_url, timeout=12, max_bytes=2 * 1024 * 1024), limit)
        if commits:
            return commits, ""
    except (OSError, urllib.error.URLError, ValueError):
        pass
    url = f"https://api.github.com/repos/{repo}/commits?sha={branch}&per_page={limit}"
    try:
        data = json.loads(_http_get(url, timeout=10).decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return [], f"读取 GitHub 提交记录失败：{exc}"
    if not isinstance(data, list):
        return [], "GitHub 提交接口返回格式异常"
    commits = []
    for row in data:
        if not isinstance(row, dict):
            continue
        sha = str(row.get("sha") or "")
        commit = row.get("commit") if isinstance(row.get("commit"), dict) else {}
        author = commit.get("author") if isinstance(commit.get("author"), dict) else {}
        msg = str(commit.get("message") or "").splitlines()
        commits.append({
            "sha": sha,
            "short": sha[:7],
            "message": msg[0] if msg else "",
            "author": str(author.get("name") or ""),
            "date": str(author.get("date") or ""),
        })
    return commits, ""


def _needs_restart(paths: list[str]) -> bool:
    for rel in paths:
        norm = str(rel).replace("\\", "/")
        if norm.endswith(".py") or norm.startswith(("src/", "scripts/", "configs/", "bootstrap/")):
            return True
    return False


def _local_dirty_against_manifest(root: Path, local_manifest: dict[str, tuple[str, int]], targets: list[str]) -> list[str]:
    dirty = []
    for rel in targets:
        if rel not in local_manifest:
            continue
        path = _safe_target(root, rel)
        if path is None:
            dirty.append(rel)
            continue
        if not path.is_file():
            dirty.append(rel)
            continue
        digest, size = local_manifest[rel]
        try:
            if path.stat().st_size != size or _sha256_file(path) != digest:
                dirty.append(rel)
        except OSError:
            dirty.append(rel)
    return dirty


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".danlu_tmp_", dir=str(target.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _status_git(root: Path, check_remote: bool) -> dict:
    _, branch, _ = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    branch = branch or DEFAULT_BRANCH
    detached = branch == "HEAD"
    update_branch = DEFAULT_BRANCH if detached else branch
    _, head_sha, _ = _run_git(root, ["rev-parse", "HEAD"])
    _, head_short, _ = _run_git(root, ["rev-parse", "--short", "HEAD"])
    _, origin_url, _ = _run_git(root, ["config", "--get", "remote.origin.url"])
    slug = _parse_github_slug(origin_url)
    repo_url = f"https://github.com/{slug}" if slug else origin_url
    dirty = _git_dirty_files(root)
    pkg = _read_pkg_meta(root)

    out = {
        "ok": True,
        "mode": "git",
        "repo": slug or origin_url or DEFAULT_REPO,
        "repo_url": repo_url or f"https://github.com/{DEFAULT_REPO}",
        "branch": f"HEAD → origin/{update_branch}" if detached else branch,
        "update_branch": update_branch,
        "local_commit": head_sha,
        "local_short": head_short,
        "built_at": pkg.get("built_at") or "",
        "dirty_files": dirty,
        "checked": bool(check_remote),
        "has_update": False,
        "behind": 0,
        "ahead": 0,
        "remote_commit": "",
        "remote_short": "",
        "pending_commits": [],
        "pending_files": [],
        "local_commits": _git_commits(root, "HEAD", limit=15),
        "changelog": _read_changelog(root),
        "can_apply": bool(origin_url) and not dirty,
        "error": "",
    }
    if not check_remote:
        return out
    if not origin_url:
        out["error"] = "当前 Git 仓库没有配置 origin 远端"
        return out

    remote_ref = f"refs/heads/{update_branch}"
    tracking_ref = f"refs/remotes/origin/{update_branch}"
    code, _, err = _run_git(
        root, ["fetch", "origin", f"+{remote_ref}:{tracking_ref}"], timeout=35
    )
    if code != 0:
        out["error"] = f"拉取远端信息失败：{err or '网络不可用或需要认证'}"
        return out

    ref = f"origin/{update_branch}"
    _, remote_sha, _ = _run_git(root, ["rev-parse", ref])
    _, remote_short, _ = _run_git(root, ["rev-parse", "--short", ref])
    code_lr, lr_out, _ = _run_git(root, ["rev-list", "--left-right", "--count", f"HEAD...{ref}"])
    ahead = behind = 0
    if code_lr == 0 and lr_out:
        parts = lr_out.split()
        if len(parts) == 2:
            ahead, behind = int(parts[0]), int(parts[1])
    out.update({
        "remote_commit": remote_sha,
        "remote_short": remote_short,
        "ahead": ahead,
        "behind": behind,
        "has_update": behind > 0,
        "pending_commits": _git_commits(root, f"HEAD..{ref}", limit=30) if behind > 0 else [],
        "pending_files": _git_diff_files(root, f"HEAD..{ref}") if behind > 0 else [],
    })
    return out


def _status_portable(root: Path, check_remote: bool) -> dict:
    repo = _valid_repo(DEFAULT_REPO)
    branch = _valid_branch(DEFAULT_BRANCH)
    pkg = _read_pkg_meta(root)
    local_m_path = root / MANIFEST_NAME
    local_manifest = (
        _parse_manifest(local_m_path.read_text(encoding="utf-8", errors="replace"))
        if local_m_path.is_file() else {}
    )
    out = {
        "ok": True,
        "mode": "portable",
        "repo": repo,
        "repo_url": f"https://github.com/{repo}",
        "branch": branch,
        "local_commit": str(pkg.get("source_commit") or ""),
        "local_short": str(pkg.get("source_commit") or "")[:7],
        "built_at": pkg.get("built_at") or "",
        "dirty_files": [],
        "checked": bool(check_remote),
        "has_update": False,
        "behind": 0,
        "ahead": 0,
        "remote_commit": "",
        "remote_short": "",
        "pending_commits": [],
        "pending_files": [],
        "local_commits": [],
        "changelog": _read_changelog(root),
        "can_apply": bool(local_manifest),
        "commit_error": "",
        "error": "",
    }
    if not check_remote:
        return out

    errors = []
    commits, c_err = _fetch_github_commits(repo, branch, limit=15)
    if c_err:
        out["commit_error"] = c_err
    elif commits:
        out["remote_commit"] = commits[0]["sha"]
        out["remote_short"] = commits[0]["short"]
        out["pending_commits"] = commits

    m_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{MANIFEST_NAME}"
    try:
        remote_raw = _http_get(m_url, timeout=12, max_bytes=2 * 1024 * 1024).decode("utf-8")
        remote_manifest = _parse_manifest(remote_raw)
        pending_files = []
        for rel, (r_hash, r_size) in sorted(remote_manifest.items()):
            loc = local_manifest.get(rel)
            target = _safe_target(root, rel)
            if loc is None:
                if target is None or not target.is_file():
                    pending_files.append({"status": "A", "path": rel})
                else:
                    try:
                        same = target.stat().st_size == r_size and _sha256_file(target) == r_hash
                    except OSError:
                        same = False
                    if not same:
                        pending_files.append({"status": "M", "path": rel})
            elif loc[0] != r_hash or target is None or not target.is_file():
                pending_files.append({"status": "M", "path": rel})
        for rel in sorted(set(local_manifest) - set(remote_manifest)):
            pending_files.append({"status": "D", "path": rel})
        pending_files.sort(key=lambda row: row["path"])
        out["pending_files"] = pending_files
        out["has_update"] = bool(pending_files)
        out["can_apply"] = bool(remote_manifest)
        if out["local_commit"]:
            for i, commit in enumerate(out["pending_commits"]):
                if commit.get("sha") == out["local_commit"]:
                    out["pending_commits"] = out["pending_commits"][:i]
                    break
        if not pending_files:
            out["pending_commits"] = []
    except (OSError, urllib.error.URLError, ValueError) as exc:
        errors.append(f"读取远端校验清单失败：{exc}")

    if errors:
        out["error"] = "；".join(errors)
    return out


def _status_source(root: Path, check_remote: bool) -> dict:
    repo = _valid_repo(DEFAULT_REPO)
    branch = _valid_branch(DEFAULT_BRANCH)
    _, head_sha, _ = _run_git(root, ["rev-parse", "HEAD"])
    _, head_short, _ = _run_git(root, ["rev-parse", "--short", "HEAD"])
    out = {
        "ok": True,
        "mode": "source",
        "repo": repo,
        "repo_url": f"https://github.com/{repo}",
        "branch": branch,
        "local_commit": head_sha,
        "local_short": head_short,
        "built_at": "",
        "dirty_files": [],
        "checked": bool(check_remote),
        "has_update": False,
        "behind": 0,
        "ahead": 0,
        "remote_commit": "",
        "remote_short": "",
        "remote_source_commit": "",
        "remote_source_short": "",
        "pending_commits": [],
        "pending_files": [],
        "local_commits": _git_commits(root, "HEAD", limit=15),
        "changelog": _read_changelog(root),
        "can_apply": False,
        "commit_error": "",
        "error": "",
    }
    if not check_remote:
        return out

    errors = []
    raw_base = f"https://raw.githubusercontent.com/{repo}/{branch}"
    try:
        pkg_data = json.loads(_http_get(raw_base + "/package.json", timeout=12).decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError) as exc:
        pkg_data = None
        errors.append(f"读取 M8 发布信息失败：{exc}")
    if isinstance(pkg_data, dict):
        out["built_at"] = str(pkg_data.get("built_at") or "")
        out["remote_source_commit"] = str(pkg_data.get("source_commit") or "")
        out["remote_source_short"] = out["remote_source_commit"][:7]

    commits, c_err = _fetch_github_commits(repo, branch, limit=15)
    if c_err:
        out["commit_error"] = c_err
    elif commits:
        out["remote_commit"] = commits[0]["sha"]
        out["remote_short"] = commits[0]["short"]
        out["pending_commits"] = commits

    try:
        remote_changelog = _http_get(
            raw_base + "/CHANGELOG.md", timeout=12, max_bytes=MAX_CHANGELOG_BYTES
        ).decode("utf-8", errors="replace")
        if remote_changelog.strip():
            out["changelog"] = remote_changelog
    except (OSError, urllib.error.URLError, ValueError):
        pass

    if errors:
        out["error"] = "；".join(errors)
    return out


def status(repo_root: Path, check_remote: bool = False) -> dict:
    root = Path(repo_root)
    if _has_git(root):
        if _is_release_source_checkout(root):
            return _status_source(root, check_remote)
        return _status_git(root, check_remote)
    return _status_portable(root, check_remote)


def _apply_git(root: Path) -> dict:
    _, branch, _ = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    branch = branch or DEFAULT_BRANCH
    if branch == "HEAD":
        branch = DEFAULT_BRANCH
    dirty = _git_dirty_files(root)
    if dirty:
        return {
            "ok": False,
            "stage": "dirty",
            "modified": dirty[:20],
            "message": f"本地有 {len(dirty)} 个已跟踪文件被改动，已阻止覆盖；请先提交或还原后再同步。",
        }
    _, old_sha, _ = _run_git(root, ["rev-parse", "HEAD"])
    code, pull_out, pull_err = _run_git(root, ["pull", "--ff-only", "origin", branch], timeout=90)
    if code != 0:
        return {
            "ok": False,
            "stage": "pull",
            "message": f"git pull 失败：{pull_err or pull_out or '无法快进合并'}",
        }
    _, new_sha, _ = _run_git(root, ["rev-parse", "HEAD"])
    changed_files = _git_diff_files(root, f"{old_sha}..{new_sha}") if old_sha != new_sha else []
    commits = _git_commits(root, f"{old_sha}..{new_sha}", limit=30) if old_sha != new_sha else []
    paths = [row["path"] for row in changed_files]
    restart = _needs_restart(paths)
    verify_ok = None
    verify_note = ""
    if (root / MANIFEST_NAME).is_file() and (root / "bootstrap" / "verify.py").is_file():
        vcode, vout, verr = _run_verify(root)
        verify_ok = vcode == 0
        verify_note = vout or verr
    msg = (
        f"已拉取 {len(commits)} 个提交、更新 {len(changed_files)} 个文件。"
        + ("请重启面板窗口以加载最新后端/训练器代码。" if restart else "刷新浏览器页面即可生效。")
        if old_sha != new_sha
        else "已经是最新版本，无需更新。"
    )
    return {
        "ok": True,
        "mode": "git",
        "updated": old_sha != new_sha,
        "old_commit": old_sha,
        "new_commit": new_sha,
        "commits": commits,
        "files": changed_files,
        "needs_restart": restart,
        "verify_ok": verify_ok,
        "verify_note": verify_note,
        "message": msg,
    }


def _run_verify(root: Path) -> tuple[int, str, str]:
    py = shutil.which("python") or os.sys.executable
    try:
        proc = subprocess.run(
            [py, "-B", str(root / "bootstrap" / "verify.py")],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", str(exc)


def _apply_portable(root: Path, force_local: bool = False) -> dict:
    repo = _valid_repo(DEFAULT_REPO)
    branch = _valid_branch(DEFAULT_BRANCH)
    local_m_path = root / MANIFEST_NAME
    local_manifest = (
        _parse_manifest(local_m_path.read_text(encoding="utf-8", errors="replace"))
        if local_m_path.is_file() else {}
    )
    urls = (
        f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}",
        f"https://github.com/{repo}/archive/refs/heads/{branch}.zip",
    )
    raw_zip = None
    last_err = ""
    for url in urls:
        try:
            raw_zip = _http_get(url, timeout=90, max_bytes=MAX_ZIP_BYTES)
            break
        except (OSError, urllib.error.URLError, ValueError) as exc:
            last_err = str(exc)
    if raw_zip is None:
        return {"ok": False, "stage": "download", "message": f"下载更新包失败：{last_err}"}

    with tempfile.TemporaryDirectory(prefix="danlu_upd_") as td:
        zpath = Path(td) / "update.zip"
        zpath.write_bytes(raw_zip)
        try:
            zf = zipfile.ZipFile(zpath)
        except zipfile.BadZipFile as exc:
            return {"ok": False, "stage": "zip", "message": f"下载的更新包已损坏：{exc}"}

        with zf:
            names = [n for n in zf.namelist() if n.endswith(f"/{MANIFEST_NAME}") or n == MANIFEST_NAME]
            if not names:
                return {"ok": False, "stage": "manifest", "message": "远端更新包里缺少 MANIFEST.sha256"}
            m_entry = sorted(names, key=len)[0]
            prefix = m_entry[:-len(MANIFEST_NAME)]
            remote_manifest_bytes = zf.read(m_entry)
            remote_manifest = _parse_manifest(remote_manifest_bytes.decode("utf-8", errors="replace"))
            if not remote_manifest:
                return {"ok": False, "stage": "manifest", "message": "远端 MANIFEST.sha256 为空或格式无效"}

            to_write: list[tuple[str, str, bytes]] = []
            for rel, (r_hash, r_size) in sorted(remote_manifest.items()):
                loc = local_manifest.get(rel)
                target = _safe_target(root, rel)
                if target is None:
                    return {"ok": False, "stage": "path", "message": f"更新路径不安全：{rel}"}
                if loc is not None and loc[0] == r_hash and target.is_file():
                    continue
                if loc is None and target.is_file():
                    try:
                        if target.stat().st_size == r_size and _sha256_file(target) == r_hash:
                            continue
                    except OSError:
                        pass
                arc = prefix + rel
                try:
                    data = zf.read(arc)
                except KeyError:
                    return {"ok": False, "stage": "manifest", "message": f"更新包缺少文件：{rel}"}
                if len(data) != r_size or hashlib.sha256(data).hexdigest() != r_hash:
                    return {"ok": False, "stage": "verify", "message": f"远端文件校验未通过：{rel}"}
                status_code = "A" if loc is None and not target.is_file() else "M"
                to_write.append((status_code, rel, data))

            remove_rels = sorted(set(local_manifest) - set(remote_manifest))

            if not to_write and not remove_rels:
                return {
                    "ok": True,
                    "mode": "portable",
                    "updated": False,
                    "files": [],
                    "commits": [],
                    "needs_restart": False,
                    "message": "已经是最新版本，无需更新。",
                }

            target_rels = [rel for _, rel, _ in to_write] + remove_rels
            if not force_local:
                dirty = _local_dirty_against_manifest(root, local_manifest, target_rels) if local_manifest else []
                if dirty:
                    return {
                        "ok": False,
                        "stage": "dirty",
                        "modified": dirty[:20],
                        "message": f"检测到 {len(dirty)} 个将更新文件有本地改动。保存或还原这些改动后再同步。",
                    }

            for _, rel, data in to_write:
                _atomic_write_bytes(root / rel, data)
            for rel in remove_rels:
                target = _safe_target(root, rel)
                if target is None:
                    return {"ok": False, "stage": "path", "message": f"删除路径不安全：{rel}"}
                try:
                    target.unlink(missing_ok=True)
                except OSError as exc:
                    return {"ok": False, "stage": "remove", "message": f"无法删除旧文件 {rel}：{exc}"}
            _atomic_write_bytes(local_m_path, remote_manifest_bytes)

    files = ([{"status": st, "path": rel} for st, rel, _ in to_write]
             + [{"status": "D", "path": rel} for rel in remove_rels])
    restart = _needs_restart([rel for _, rel, _ in to_write] + remove_rels)
    return {
        "ok": True,
        "mode": "portable",
        "updated": True,
        "files": files,
        "commits": [],
        "needs_restart": restart,
        "message": (
            f"已同步 {len(files)} 个文件并更新校验清单。"
            + ("请重启面板窗口以加载最新后端/训练器代码。" if restart else "刷新浏览器页面即可生效。")
        ),
    }


def apply(repo_root: Path, force_local: bool = False) -> dict:
    root = Path(repo_root)
    if _has_git(root):
        if _is_release_source_checkout(root):
            return {
                "ok": False,
                "stage": "source",
                "message": "当前是源码工作区：更新页只跟踪 M8 发布信息，不会把便携包文件写回源码。请在外发包或 M8 仓库副本中同步。",
            }
        return _apply_git(root)
    return _apply_portable(root, force_local=force_local)
