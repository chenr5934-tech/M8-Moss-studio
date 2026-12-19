"""Download the pinned model files (bootstrap/model_manifest.json) into the model root.

Standard library only: this runs before the training environment exists. Each file is
fetched with HTTP range resume into "<name>.part" and renamed only after its size and
SHA-256 match the manifest, so an interrupted or corrupted download is never mistaken
for a finished one.

    python bootstrap/fetch_model.py                 # fetch everything that is missing
    python bootstrap/fetch_model.py --verify         # also re-hash the files already there
    python bootstrap/fetch_model.py --only vae/     # just the files whose target matches
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
DEFAULT_MANIFEST = HERE / "model_manifest.json"
DEFAULT_ENDPOINT = "https://hf-mirror.com"
UA = "kohakumoss-dist/1.0"
CHUNK = 1 << 20


def default_manifest() -> Path:
    """bootstrap/model_manifest.json in the package; scripts/dist/model_manifest.json in the repo."""
    if DEFAULT_MANIFEST.is_file():
        return DEFAULT_MANIFEST
    return HERE.parent / "model_manifest.json"


def load_manifest(path: Path | str | None = None) -> dict:
    """The pinned file list: {"target", "endpoint", "files": [{repo, path, target, size, sha256}]}."""
    return json.loads(Path(path or default_manifest()).read_text(encoding="utf-8"))


def safe_rel(rel: str) -> str:
    """A target must be a plain relative posix path inside the model root."""
    text = str(rel or "").replace("\\", "/")
    parts = PurePosixPath(text).parts
    if not parts or text.startswith("/") or text.endswith("/"):
        raise ValueError(f"not a relative file path: {rel!r}")
    if any(p in ("..", ".") for p in parts) or ":" in parts[0]:
        raise ValueError(f"unsafe target path: {rel!r}")
    return "/".join(parts)


def target_path(root: Path, entry: dict) -> Path:
    """Where one manifest entry lands; refuses anything that would escape the root."""
    rel = safe_rel(entry["target"])
    root = Path(root).resolve()
    dest = (root / rel).resolve()
    if root != dest and root not in dest.parents:
        raise ValueError(f"target escapes the model root: {rel!r}")
    return dest


def url_for(entry: dict, endpoint: str = DEFAULT_ENDPOINT) -> str:
    """The resolve URL of one file on the hub mirror."""
    repo = str(entry["repo"]).strip("/")
    path = safe_rel(entry["path"])
    return f"{str(endpoint).rstrip('/')}/{repo}/resolve/main/{path}"


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    """Hex SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_state(root: Path, entry: dict, verify: bool = False) -> str:
    """'ok', 'missing', 'size' or 'hash' -- why a file does (not) count as present."""
    try:
        dest = target_path(root, entry)
    except ValueError:
        return "unsafe"
    if not dest.is_file():
        return "missing"
    if dest.stat().st_size != int(entry["size"]):
        return "size"
    if verify and sha256_file(dest) != str(entry["sha256"]).lower():
        return "hash"
    return "ok"


def pending(root: Path, files: list[dict], verify: bool = False) -> list[dict]:
    """The entries that still need a download."""
    return [f for f in files if file_state(root, f, verify) != "ok"]


def total_size(files: list[dict]) -> int:
    return sum(int(f["size"]) for f in files)


def have_bytes(root: Path, files: list[dict]) -> int:
    """Bytes already on disk for the given entries (finished files plus .part files)."""
    done = 0
    for entry in files:
        try:
            dest = target_path(root, entry)
        except ValueError:
            continue
        for path in (dest, dest.with_name(dest.name + ".part")):
            if path.is_file():
                done += min(path.stat().st_size, int(entry["size"]))
    return done


def download(entry: dict, root: Path, endpoint: str = DEFAULT_ENDPOINT,
             on_bytes=None, should_stop=None, timeout: int = 60, retries: int = 8) -> None:
    """Fetch one file with resume; raises RuntimeError when it cannot be completed and
    InterruptedError when `should_stop()` turns true (the .part file is kept)."""
    dest = target_path(root, entry)
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    want = int(entry["size"])
    url = url_for(entry, endpoint)
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.is_file() else 0
        if have > want:
            part.unlink()
            have = 0
        if have == want:
            if sha256_file(part) == str(entry["sha256"]).lower():
                os.replace(part, dest)
                return
            part.unlink()
            have = 0
        headers = {"User-Agent": UA}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status not in (200, 206):
                    raise OSError(f"HTTP {resp.status}")
                mode = "ab" if (have and resp.status == 206) else "wb"
                if mode == "wb":
                    have = 0
                with part.open(mode) as fh:
                    while True:
                        if should_stop and should_stop():
                            raise InterruptedError("cancelled")
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        fh.write(block)
                        have += len(block)
                        if on_bytes:
                            on_bytes(len(block))
                        if have > want:
                            break
            if have != want:
                raise OSError(f"got {have} bytes, manifest says {want}")
            if sha256_file(part) != str(entry["sha256"]).lower():
                part.unlink()
                raise OSError("sha256 mismatch")
            os.replace(part, dest)
            return
        except InterruptedError:
            raise
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 416:
                # the .part is longer than the server's file: start over
                if part.is_file():
                    part.unlink()
        except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
            last = exc
        time.sleep(min(60, 3 * attempt))
    raise RuntimeError(f"download failed for {entry['target']}: {last}")


def run(root: Path, manifest_path: Path | str | None = None, endpoint: str | None = None,
        verify: bool = False, only: list[str] | None = None, log=print) -> int:
    """Fetch everything that is missing; returns 0 when the model is complete."""
    manifest = load_manifest(manifest_path)
    files = manifest["files"]
    if only:
        files = [f for f in files if any(s in f["target"] for s in only)]
    endpoint = endpoint or manifest.get("endpoint") or DEFAULT_ENDPOINT
    root = Path(root)
    todo = pending(root, files, verify=verify)
    if not todo:
        log("selected files are complete" if only else "model is complete")
        return 0
    total = total_size(files)
    done = have_bytes(root, files)
    log(f"{len(todo)} of {len(files)} files to fetch, {total / 1024 ** 3:.2f} GiB in total")
    log(f"source: {endpoint}")

    state = {"done": done, "t": time.monotonic(), "shown": time.monotonic()}

    def on_bytes(n: int) -> None:
        state["done"] += n
        now = time.monotonic()
        if now - state["shown"] < 2.0:
            return
        state["shown"] = now
        span = max(1e-6, now - state["t"])
        speed = state["done"] / span
        left = max(0, total - state["done"])
        eta = left / speed if speed > 0 else 0
        log(f"  {state['done'] / 1024 ** 3:6.2f} / {total / 1024 ** 3:.2f} GiB  "
            f"{speed / 1024 ** 2:6.1f} MiB/s  eta {int(eta // 60):02d}:{int(eta % 60):02d}")

    for entry in todo:
        log(f"fetching {entry['target']}  ({int(entry['size']) / 1024 ** 2:.1f} MiB)")
        download(entry, root, endpoint, on_bytes=on_bytes)
    log("model is complete")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the pinned model files")
    parser.add_argument("--root", help="model root (default: <package>/<manifest target>)")
    parser.add_argument("--manifest", help="manifest json (default: bootstrap/model_manifest.json)")
    parser.add_argument("--endpoint", help="hub endpoint (default: the manifest's, hf-mirror)")
    parser.add_argument("--verify", action="store_true", help="re-hash files that are already there")
    parser.add_argument("--only", action="append", help="only targets containing this text (repeatable)")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    root = Path(args.root) if args.root else PACKAGE_ROOT / manifest["target"]
    try:
        return run(root, args.manifest, args.endpoint, args.verify, args.only)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
