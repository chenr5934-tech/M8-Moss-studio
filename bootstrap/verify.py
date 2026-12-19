"""Check the package against MANIFEST.sha256: every listed file present, same size, same hash.

    python bootstrap/verify.py          # exit 0 when the package is intact
    python bootstrap/verify.py --quick  # sizes only, no hashing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path, PurePosixPath

from fetch_model import sha256_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST_NAME = "MANIFEST.sha256"


def parse(text: str) -> list[tuple[str, int, str]]:
    """MANIFEST.sha256 rows as (sha256, size, relative path)."""
    rows: list[tuple[str, int, str]] = []
    for no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("  ", 2)
        if len(parts) != 3:
            raise ValueError(f"{MANIFEST_NAME} line {no} is malformed")
        digest, size, rel = parts
        try:
            rows.append((digest.lower(), int(size), rel))
        except ValueError as exc:
            raise ValueError(f"{MANIFEST_NAME} line {no}: {exc}") from exc
    return rows


def safe_rel(rel: str) -> str | None:
    """The normalized path, or None when it would leave the package."""
    text = str(rel or "").replace("\\", "/")
    parts = PurePosixPath(text).parts
    if not parts or text.startswith("/") or any(p in ("..", ".") for p in parts) or ":" in parts[0]:
        return None
    return "/".join(parts)


def check(root: Path, rows: list[tuple[str, int, str]], hash_files: bool = True) -> list[str]:
    """One line per file that is missing, the wrong size or (when hashing) the wrong content."""
    problems: list[str] = []
    for digest, size, rel in rows:
        norm = safe_rel(rel)
        if norm is None:
            problems.append(f"unsafe path: {rel}")
            continue
        path = Path(root) / norm
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif path.stat().st_size != size:
            problems.append(f"size differs: {rel}")
        elif hash_files and sha256_file(path) != digest:
            problems.append(f"content differs: {rel}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the package against its manifest")
    parser.add_argument("--quick", action="store_true", help="check sizes only")
    args = parser.parse_args(argv)

    manifest = ROOT / MANIFEST_NAME
    if not manifest.is_file():
        print(f"ERROR {MANIFEST_NAME} not found in {ROOT}", file=sys.stderr)
        return 1
    try:
        rows = parse(manifest.read_text(encoding="utf-8"))
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    problems = check(ROOT, rows, hash_files=not args.quick)
    for line in problems:
        print("PROBLEM", line)
    if problems:
        return 1
    print(f"package ok: {len(rows)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
