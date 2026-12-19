"""First-run setup and launcher for the portable package (standard library only).

    verify the package -> make sure a Python environment exists -> install the training
    dependencies for this machine -> offer the model download -> start the panel

Downloads prefer domestic mirrors and fall back to the official sites. Overrides:
KM_PYPI_INDEX, KM_TORCH_INDEX, KM_HF_ENDPOINT, KM_PYTHON, KM_NO_MIRROR=1, KM_ASSUME_YES=1.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import fetch_model
import verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE_DIR = ROOT / ".portable"
STATE_FILE = STATE_DIR / "state.json"
MANIFEST = HERE / "model_manifest.json"
MESSAGES = HERE / "messages.json"
VENV = ROOT / ".venv"
PRIVATE_PYTHON = ROOT / "python"
TORCH_FALLBACK = "torch>=2.13,<2.15"
PYTHON_MIN = (3, 10)
INSTALLER_NAME = "python-3.12.10-amd64.exe"
INSTALLER_URLS = (
    "https://mirrors.huaweicloud.com/python/3.12.10/python-3.12.10-amd64.exe",
    "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe",
)
PYPI_INDEXES = (
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple",
    "https://pypi.org/simple",
)
TORCH_INDEXES = {
    "cu130": ("https://mirror.nju.edu.cn/pytorch/whl/cu130", "https://download.pytorch.org/whl/cu130"),
    "cu128": ("https://mirror.nju.edu.cn/pytorch/whl/cu128", "https://download.pytorch.org/whl/cu128"),
    "cu126": ("https://mirror.nju.edu.cn/pytorch/whl/cu126", "https://download.pytorch.org/whl/cu126"),
    "cpu": ("https://mirror.nju.edu.cn/pytorch/whl/cpu", "https://download.pytorch.org/whl/cpu"),
    "xpu": ("https://download.pytorch.org/whl/xpu",),
}
UA = "kohakumoss-portable/1.0"
GIB = 1024 ** 3

SITECUSTOMIZE = '''"""Keep the WMI probe from hanging interpreter startup.

Some Windows installs never return from platform._wmi_query, which blocks
platform.machine() and therefore every torch import. Raising OSError sends
platform._win32_ver down its registry fallback; the reported version is unchanged.
"""

import platform


def _install():
    if getattr(platform, "_wmi_query_disabled", False):
        return

    def _wmi_query(*keys):
        raise OSError("WMI query skipped")

    platform._wmi_query = _wmi_query
    platform._wmi_query_disabled = True


_install()
'''


def log(text: str) -> None:
    print(text, flush=True)


# ------------------------------------------------------------------ state


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ network


def probe(url: str, timeout: int = 8) -> bool:
    """True when the URL answers; one byte is enough."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read(1)
            return resp.status < 400
    except (OSError, urllib.error.URLError):
        return False


def pick_url(candidates, label: str) -> str | None:
    """The first candidate that answers, in the order given (domestic mirrors first)."""
    for url in candidates:
        if probe(url):
            log(f"{label}: {url}")
            return url
    log(f"{label}: none of the candidates answered")
    return None


def pypi_index() -> str | None:
    override = os.environ.get("KM_PYPI_INDEX")
    if override:
        return override
    if os.environ.get("KM_NO_MIRROR") == "1":
        return PYPI_INDEXES[-1]
    return pick_url(PYPI_INDEXES, "PyPI index")


def torch_index(tag: str) -> str | None:
    override = os.environ.get("KM_TORCH_INDEX")
    if override:
        return override.format(tag=tag)
    if os.environ.get("KM_NO_MIRROR") == "1":
        return TORCH_INDEXES[tag][-1]
    return pick_url(TORCH_INDEXES.get(tag, ()), "torch index")


def download_file(url: str, dest: Path, timeout: int = 120) -> None:
    """Stream a small file (the Python installer) to disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as fh:
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            fh.write(block)


# ------------------------------------------------------------------ GPU


def parse_cuda_version(smi_text: str) -> tuple[int, int] | None:
    """The driver's CUDA version as nvidia-smi prints it ("CUDA Version: 13.0", or
    "CUDA UMD Version: 13.4" on newer drivers)."""
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", smi_text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def torch_tag(cuda: tuple[int, int]) -> str:
    """The PyTorch wheel build for a driver CUDA version."""
    ver = cuda[0] * 100 + cuda[1]
    if ver >= 1300:
        return "cu130"
    if ver >= 1208:
        return "cu128"
    if ver >= 1206:
        return "cu126"
    raise ValueError(f"driver CUDA {cuda[0]}.{cuda[1]} is older than 12.6")


def _run_text(cmd: list[str], timeout: int = 30) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def gpu_names() -> list[str]:
    if os.name == "nt":
        text = _run_text(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_VideoController).Name -join ';'"])
    else:
        text = _run_text(["lspci"])
        text = "\n".join(line for line in (text or "").splitlines() if "VGA" in line or "3D" in line)
    return [part.strip() for part in (text or "").replace("\n", ";").split(";") if part.strip()]


def detect_gpu() -> dict:
    """Which accelerator this machine has and which torch build fits it."""
    smi = _run_text(["nvidia-smi"], timeout=60)
    if smi:
        names = [line.strip() for line in (_run_text(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]) or "").splitlines() if line.strip()]
        cuda = parse_cuda_version(smi)
        if cuda:
            info = {"kind": "nvidia", "names": names or gpu_names(), "cuda": f"{cuda[0]}.{cuda[1]}"}
            try:
                info["tag"] = torch_tag(cuda)
            except ValueError as exc:
                info.update(tag=None, extra="", error=str(exc))
                return info
            info["extra"] = "[cuda]"
            return info
    names = gpu_names()
    if any("Intel" in n and "Arc" in n for n in names):
        return {"kind": "xpu", "names": names, "tag": "xpu", "extra": "[xpu]"}
    return {"kind": "cpu", "names": names, "tag": "cpu", "extra": ""}


# ------------------------------------------------------------------ Python


def venv_python() -> Path:
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def python_version(cmd: list[str]) -> tuple[int, int] | None:
    """(major, minor) of the interpreter behind a command, or None when it cannot run."""
    try:
        out = subprocess.run(cmd + ["-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    try:
        major, minor = out.stdout.split()[:2]
        return (int(major), int(minor))
    except (ValueError, IndexError):
        return None


def system_pythons() -> list[list[str]]:
    if os.name == "nt":
        return [["py", "-3.12"], ["py", "-3.11"], ["py", "-3.10"], ["py", "-3"], ["python3"], ["python"]]
    return [["python3.12"], ["python3.11"], ["python3.10"], ["python3"], ["python"]]


def pick_python() -> list[str] | None:
    """A system interpreter that is new enough, or None."""
    override = os.environ.get("KM_PYTHON")
    candidates = ([[override]] if override else []) + system_pythons()
    for cmd in candidates:
        ver = python_version(cmd)
        if ver and ver >= PYTHON_MIN:
            return cmd
    return None


def authenticode_ok(path: Path) -> bool:
    """True when Windows trusts the file's signature and the signer is the PSF."""
    script = ("$s = Get-AuthenticodeSignature -LiteralPath $env:KM_SIGN_FILE;"
              "if ($s.Status -eq 'Valid' -and $s.SignerCertificate.Subject -like '*Python Software Foundation*')"
              " { 'ok' } else { 'bad' }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                             env={**os.environ, "KM_SIGN_FILE": str(path)},
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.strip() == "ok"


def install_private_python() -> Path | None:
    """Install the official CPython into <package>/python: per user, no PATH, no associations."""
    if os.name != "nt":
        return None
    exe = PRIVATE_PYTHON / "python.exe"
    if exe.is_file() and python_version([str(exe)]):
        return exe
    url = pick_url(INSTALLER_URLS, "Python installer")
    if not url:
        return None
    installer = STATE_DIR / INSTALLER_NAME
    log("downloading the Python installer")
    try:
        download_file(url, installer)
    except (OSError, urllib.error.URLError) as exc:
        log(f"installer download failed: {exc}")
        return None
    if not authenticode_ok(installer):
        log("the installer is not signed by the Python Software Foundation; not running it")
        return None
    cmd = [str(installer), "/quiet", "InstallAllUsers=0", f"TargetDir={PRIVATE_PYTHON}",
           "PrependPath=0", "Include_launcher=0", "AssociateFiles=0", "Shortcuts=0",
           "Include_test=0", "Include_doc=0", "Include_tcltk=0", "Include_pip=1",
           "Include_symbols=0", "Include_debug=0"]
    log("installing Python into the package folder (this machine's own Python is left alone)")
    try:
        subprocess.run(cmd, timeout=1800)
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"installer failed: {exc}")
        return None
    return exe if exe.is_file() and python_version([str(exe)]) else None


def ensure_venv() -> Path:
    """The package's own virtual environment, created on first use."""
    py = venv_python()
    if py.is_file() and python_version([str(py)]):
        return py
    base = pick_python()
    if base is None:
        exe = install_private_python()
        if exe is None:
            raise RuntimeError("no Python 3.10+ found; install Python 3.12 from python.org and run again")
        base = [str(exe)]
    log(f"creating {VENV} with {' '.join(base)}")
    subprocess.run(base + ["-m", "venv", str(VENV)], cwd=str(ROOT), timeout=900)
    if not py.is_file():
        raise RuntimeError("the virtual environment was not created")
    return py


# ------------------------------------------------------------------ dependencies


def torch_spec() -> str:
    """The torch pin from pyproject.toml (one regex, so Python 3.10 can read it too)."""
    try:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return TORCH_FALLBACK
    m = re.search(r'"(torch>=[d.,<>=]+)"', text)
    return m.group(1) if m else TORCH_FALLBACK


def deps_installed(py: Path) -> bool:
    try:
        out = subprocess.run([str(py), "-c", "import kohakumoss, torch; print(torch.__version__)"],
                             cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and bool(out.stdout.strip())


def pip(py: Path, args: list[str], env: dict, timeout: int = 7200) -> int:
    cmd = [str(py), "-m", "pip", "--disable-pip-version-check"] + args
    log("$ " + " ".join(cmd))
    try:
        return subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=timeout).returncode
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"pip failed to start: {exc}")
        return 1


def install_deps(py: Path, gpu: dict, state: dict) -> None:
    """torch from the build that fits this GPU, then the engine with the matching extra."""
    tag = gpu.get("tag")
    if not tag:
        raise RuntimeError(gpu.get("error") or "no usable GPU build for this machine")
    env = dict(os.environ)
    env["PIP_NO_INPUT"] = "1"
    index = pypi_index()
    if index:
        env["PIP_INDEX_URL"] = index
    tindex = torch_index(tag)
    spec = torch_spec()

    # torch first and alone: afterwards pip sees the pin satisfied and cannot swap the build
    step1 = ["install", spec, "torchvision"]
    if tindex:
        step1 += ["--index-url", tindex]
    if pip(py, step1, env) != 0:
        raise RuntimeError(
            f"no torch wheel matching {spec} for Python {python_version([str(py)])} on the {tag} index; "
            "update the NVIDIA driver (CUDA 13) or point KM_TORCH_INDEX at another wheel index")

    step2 = ["install", "-e", f".{gpu.get('extra') or ''}"]
    if tindex:
        step2 += ["--extra-index-url", tindex]
    if pip(py, step2, env) != 0:
        log("the install with the GPU extras failed; retrying with the core engine only")
        if pip(py, ["install", "-e", "."], env) != 0:
            raise RuntimeError("the engine install failed")
        state["extras"] = "core"
    else:
        state["extras"] = gpu.get("extra") or "core"


def write_sitecustomize(py: Path) -> None:
    """Windows only: keep the WMI probe from hanging every torch import."""
    if os.name != "nt":
        return
    site = py.parent.parent / "Lib" / "site-packages"
    try:
        (site / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
    except OSError as exc:
        log(f"could not write sitecustomize.py: {exc}")


# ------------------------------------------------------------------ model


def human(size: int) -> str:
    if size >= GIB:
        return f"{size / GIB:.1f} GiB"
    return f"{size / 1024 ** 2:.0f} MiB"


def ask(text: str, title: str) -> bool:
    """A yes/no question: a message box when there is a desktop, the console otherwise."""
    if os.environ.get("KM_ASSUME_YES") == "1":
        return True
    if os.name == "nt":
        script = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$f = New-Object System.Windows.Forms.Form;"
            "$f.TopMost = $true; $f.ShowInTaskbar = $false; $f.WindowState = 'Minimized'; $f.Show();"
            "$r = [System.Windows.Forms.MessageBox]::Show($f, $env:KM_POPUP_TEXT, $env:KM_POPUP_TITLE,"
            " 'YesNo', 'Question');"
            "$f.Close();"
            "if ($r -eq 'Yes') { 'yes' } else { 'no' }"
        )
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", script],
                env={**os.environ, "KM_POPUP_TEXT": text, "KM_POPUP_TITLE": title},
                capture_output=True, text=True, timeout=900)
            answer = out.stdout.strip().lower()
            if out.returncode == 0 and answer in ("yes", "no"):
                return answer == "yes"
        except (OSError, subprocess.SubprocessError):
            pass
    for tool, args in (("zenity", ["--question", "--text", text]), ("kdialog", ["--yesno", text])):
        if shutil.which(tool):
            try:
                return subprocess.run([tool] + args, timeout=900).returncode == 0
            except (OSError, subprocess.SubprocessError):
                pass
    try:
        return input("Download the model now? [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def ensure_model(state: dict, assume_yes: bool, dry_run: bool) -> bool:
    """Offer the pinned model download when the model root is incomplete."""
    manifest = fetch_model.load_manifest(MANIFEST)
    root = ROOT / manifest["target"]
    files = manifest["files"]
    # hash what is already there only on the first look; a resumed fetch verified its files
    strict = not state.get("model_verified") and not state.get("model_fetching")
    todo = fetch_model.pending(root, files, verify=strict)
    if not todo:
        log(f"model: complete ({len(files)} files)")
        if not dry_run:
            state["model_verified"] = True
            state.pop("model_prompt", None)
            save_state(state)
        return True

    size = fetch_model.total_size(files)
    free = shutil.disk_usage(root if root.exists() else ROOT).free
    log(f"model: {len(todo)} of {len(files)} files missing, {human(size)} in total, {human(free)} free")
    if dry_run:
        log("dry run: would ask, then download from " + str(manifest.get("endpoint")))
        return False
    if state.get("model_prompt") == "declined" and not assume_yes:
        log("model: the download was declined earlier; run with --model-only to fetch it")
        return False
    try:
        text = json.loads(MESSAGES.read_text(encoding="utf-8"))
        question = str(text["model_question"]).format(size=human(size), root=root, free=human(free))
        title = str(text.get("popup_title") or "KohakuMoss")
    except (OSError, ValueError, KeyError):
        question = f"Download the model ({human(size)}) to {root}?"
        title = "KohakuMoss"
    if not (assume_yes or ask(question, title)):
        state["model_prompt"] = "declined"
        save_state(state)
        log("model: skipped")
        return False

    state["model_fetching"] = True
    save_state(state)
    endpoint = os.environ.get("KM_HF_ENDPOINT") or manifest.get("endpoint")
    fetch_model.run(root, MANIFEST, endpoint, verify=False, log=log)
    state["model_verified"] = True
    state.pop("model_fetching", None)
    state.pop("model_prompt", None)
    save_state(state)
    return True


def report_model() -> None:
    """One line about the model without touching it: the panel offers the download."""
    manifest = fetch_model.load_manifest(MANIFEST)
    files = manifest["files"]
    todo = fetch_model.pending(ROOT / manifest["target"], files, verify=False)
    if not todo:
        log(f"model: complete ({len(files)} files)")
        return
    log(f"model: {len(todo)} of {len(files)} files missing, {human(fetch_model.total_size(files))} in total; "
        "the panel offers the download (or run with --model-only)")


# ------------------------------------------------------------------ panel


def start_panel(py: Path, port: str, extra: list[str]) -> int:
    cmd = [str(py), str(ROOT / "webui" / "server.py"), "--port", str(port), "--no-fallback"] + extra
    log("$ " + " ".join(cmd))
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    try:
        return subprocess.call(cmd, cwd=str(ROOT), env=env)
    except KeyboardInterrupt:
        return 0


def verify_package() -> list[str]:
    manifest = ROOT / verify.MANIFEST_NAME
    if not manifest.is_file():
        return [f"missing: {verify.MANIFEST_NAME}"]
    try:
        rows = verify.parse(manifest.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [str(exc)]
    return verify.check(ROOT, rows)


def ensure_layout() -> None:
    """The empty folders a clone may lack: git does not track empty directories."""
    for rel in ("models/MOSS-Image-Base-Heal", "datasets", "runs", "outputs"):
        (ROOT / rel).mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up the portable package and start the panel")
    parser.add_argument("--dry-run", action="store_true", help="report what would be done, change nothing")
    parser.add_argument("--yes", action="store_true", help="answer yes to the model question (with --ask-model)")
    parser.add_argument("--no-model", action="store_true", help="do not touch the model")
    parser.add_argument("--model-only", action="store_true", help="fetch the model on the command line and exit")
    parser.add_argument("--ask-model", action="store_true", help="ask about the model download before the panel starts")
    parser.add_argument("--skip-verify", action="store_true", help="do not check MANIFEST.sha256")
    parser.add_argument("--reinstall", action="store_true", help="reinstall the dependencies")
    parser.add_argument("--port", default="7788", help="panel port (default 7788)")
    args, extra = parser.parse_known_args(argv)

    log(f"package: {ROOT}")
    ensure_layout()
    state = load_state()

    if args.model_only:
        return 0 if ensure_model(state, True, args.dry_run) else 1

    if not args.skip_verify:
        problems = verify_package()
        if problems:
            for line in problems[:40]:
                log("PROBLEM " + line)
            if len(problems) > 40:
                log(f"... and {len(problems) - 40} more")
            log("the package does not match its manifest; re-extract it")
            return 1
        log("package: verified against MANIFEST.sha256")

    gpu = detect_gpu()
    log(f"gpu: {', '.join(gpu.get('names') or []) or 'none found'} -> {gpu.get('kind')}"
        + (f" (driver CUDA {gpu['cuda']})" if gpu.get("cuda") else "")
        + f", torch build {gpu.get('tag') or 'none'}")

    py = venv_python()
    have_venv = py.is_file() and python_version([str(py)]) is not None
    if not have_venv:
        if args.dry_run:
            base = pick_python()
            if base is None:
                log("python: none found; a private Python would be installed into the package")
            else:
                log(f"python: would create {VENV} with {' '.join(base)}")
            if not args.no_model:
                report_model()
            log("dry run: would install torch and the engine, then start the panel")
            return 0
        py = ensure_venv()

    moved = state.get("root") != str(ROOT)
    if args.reinstall or moved or not deps_installed(py):
        if args.dry_run:
            log(f"dry run: would install {torch_spec()} from the {gpu.get('tag')} index and the engine")
        else:
            install_deps(py, gpu, state)
            write_sitecustomize(py)
            state.update(root=str(ROOT), python=str(py), torch_tag=gpu.get("tag"))
            save_state(state)
    else:
        log("environment: ready")

    if not args.no_model:
        if args.ask_model:
            ensure_model(state, args.yes, args.dry_run)
        else:
            report_model()
    if args.dry_run:
        log("dry run: would start the panel on port " + str(args.port))
        return 0
    return start_panel(py, args.port, extra)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as exc:
        log(f"ERROR {exc}")
        sys.exit(1)
