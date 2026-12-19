"""In-panel model download for the portable package (standard library only).

The package copy of the panel imports this; the ordinary tree does not have it. One
download runs at a time in a background thread: the HTTP layer reads a snapshot of its
state and asks it to start or cancel, and every byte lands through
bootstrap/fetch_model.py, so the SHA-256 pinning and the resume are the same as on the
command line.
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "bootstrap" / "model_manifest.json"
FETCHER = ROOT / "bootstrap" / "fetch_model.py"
SPEED_WINDOW = 5.0


def load_fetcher(path: Path = FETCHER):
    """Import bootstrap/fetch_model.py by path; the panel does not put it on sys.path."""
    spec = importlib.util.spec_from_file_location("kohakumoss_portable_fetch", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ModelFetch:
    """The one download this panel offers: start it, cancel it, ask how far it is."""

    def __init__(self, root: Path = ROOT, manifest_path: Path = MANIFEST, endpoint: str | None = None,
                 fetcher=None, clock=time.monotonic):
        self.root = Path(root)
        self.manifest_path = Path(manifest_path)
        self.endpoint = endpoint
        self._fetcher = fetcher
        self._clock = clock
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = "idle"          # idle | running | done | error | cancelled
        self._message = ""
        self._current = ""
        self._samples: list[tuple[float, int]] = []
        self._landed = 0

    def _manifest(self) -> dict | None:
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("files") else None

    def _fm(self):
        with self._lock:
            if self._fetcher is None:
                self._fetcher = load_fetcher()
            return self._fetcher

    @staticmethod
    def _speed(samples: list[tuple[float, int]]) -> float:
        if len(samples) < 2:
            return 0.0
        (t0, b0), (t1, b1) = samples[0], samples[-1]
        return (b1 - b0) / (t1 - t0) if t1 > t0 else 0.0

    def _on_bytes(self, count: int) -> None:
        now = self._clock()
        with self._lock:
            self._landed += count
            if not self._samples or now - self._samples[-1][0] >= 0.5:
                self._samples.append((now, self._landed))
                cut = now - SPEED_WINDOW
                while len(self._samples) > 2 and self._samples[1][0] < cut:
                    self._samples.pop(0)

    def status(self) -> dict:
        """A snapshot for the page: what is missing, how far the download is, its speed."""
        manifest = self._manifest()
        if manifest is None:
            return {"available": False}
        files = manifest["files"]
        root = self.root / manifest["target"]
        fm = self._fm()
        with self._lock:
            state, message, current = self._state, self._message, self._current
            samples = list(self._samples)
            landed = self._landed
        total = fm.total_size(files)
        todo = fm.pending(root, files, verify=False)
        done = min(fm.have_bytes(root, files), total)
        # the first megabyte is connection setup, not a speed
        speed = self._speed(samples) if state == "running" and landed >= 1 << 20 else 0.0
        left = max(0, total - done)
        return {
            "available": True,
            "state": state,
            "message": message,
            "current": current,
            "target": manifest["target"],
            "root": str(root),
            "endpoint": self.endpoint or manifest.get("endpoint") or "",
            "files_total": len(files),
            "files_missing": len(todo),
            "bytes_total": total,
            "bytes_done": done,
            "speed": speed,
            "eta": int(left / speed) if speed > 0 else 0,
        }

    def command(self, action: str) -> dict:
        """The POST body: {"action": "start"} or {"action": "cancel"}."""
        if action == "start":
            return self.start()
        if action == "cancel":
            return self.cancel()
        return {"ok": False, "error": f"unknown action: {action}"}

    def start(self) -> dict:
        manifest = self._manifest()
        if manifest is None:
            return {"ok": False, "error": "this package has no model manifest"}
        with self._lock:
            if self._state == "running":
                return {"ok": False, "error": "a download is already running"}
            self._cancel.clear()
            self._state = "running"
            self._message = ""
            self._current = ""
            self._landed = 0
            self._samples = []
            self._thread = threading.Thread(target=self._run, args=(manifest,),
                                            name="model-fetch", daemon=True)
            self._thread.start()
        return {"ok": True, "state": "running"}

    def cancel(self) -> dict:
        with self._lock:
            if self._state != "running":
                return {"ok": False, "error": "nothing is downloading"}
            self._cancel.set()
        return {"ok": True, "state": "cancelling"}

    def wait(self, timeout: float = 10.0) -> str:
        """Block until the run is over; returns the state."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        with self._lock:
            return self._state

    def _run(self, manifest: dict) -> None:
        fm = self._fm()
        files = manifest["files"]
        root = self.root / manifest["target"]
        endpoint = self.endpoint or manifest.get("endpoint")
        try:
            for entry in fm.pending(root, files, verify=False):
                if self._cancel.is_set():
                    raise InterruptedError("cancelled")
                with self._lock:
                    self._current = str(entry["target"])
                fm.download(entry, root, endpoint, on_bytes=self._on_bytes,
                            should_stop=self._cancel.is_set)
            left = fm.pending(root, files, verify=False)
            if left:
                raise OSError(f"{len(left)} file(s) still missing after the download")
        except InterruptedError:
            self._finish("cancelled", "cancelled")
        except Exception as exc:  # noqa: BLE001
            self._finish("error", f"{type(exc).__name__}: {exc}")
        else:
            self._finish("done", "")

    def _finish(self, state: str, message: str) -> None:
        with self._lock:
            self._state = state
            self._message = message
            self._current = ""


MODEL_FETCH = ModelFetch()
