"""丹炉面板后端：KohakuMoss 训练的启动器与监视服务。

零第三方依赖（只用标准库），不要往训练 venv 里装任何包 —— 这个 venv 的依赖
必须和 kohakumoss 自己的约束保持一致。用法：

    .venv\\Scripts\\python.exe webui\\server.py          # 默认 127.0.0.1:7788
    .venv\\Scripts\\python.exe webui\\server.py --port 7800 --no-browser

接口（全部同源，GET 读、POST 写）。参数 schema / 配置生成 / 校验 / 权重探测在
`panel/` 包里（纯标准库、可单测），server.py 只负责 HTTP 与进程：

    GET  / /monitor /history /outputs   同一个 SPA 外壳（static/index.html）
    GET  /api/schema?algo=&precision=&memory=&variant=   字段表 + 按栈解析的默认值
    POST /api/preview         {schema_hash, changes} -> 配置文本 + diff + 生效值 + 校验
    GET  /api/weights/probe?path=   权重形态探测
    GET  /api/outputs        导出清单汇总
    POST /api/outputs/copy   {rel[], dir?} 复制到统一目录
    POST /api/outputs/reveal {rel[]} 在文件管理器里打开导出文件所在的文件夹
    GET  /api/bootstrap       运行列表 + 环境自检 + 默认参数
    GET  /api/ping            面板身份（app/repo/pid/port），单实例判断用
    GET  /api/run?rel=        单个 run 的配置摘要 + 指标行
    GET  /api/samples?rel=    采样图目录清单
    GET  /api/log?rel=&off=   训练日志（增量）
    GET  /api/progress?rel=   细粒度进度（采样第几步 / 编码第几层 / 多久没动静）
    GET  /api/img?rel=&p=     采样图字节
    GET  /api/gpu            实时显卡读数（利用率/显存/温度/功耗，缓存 1.2 秒）
    GET  /api/probe?weights=&dataset=  路径探测
    GET  /history             历史页
    GET  /api/history         历史 run 列表（只读尾部指标）
    GET  /api/history-run?rel= 单个 run 详情（快照 + 回填参数 + 曲线 + 采样 + 日志）
    GET  /api/queue           队列快照（顺手推进队列）
    POST /api/queue/add       入队
    POST /api/queue/clear     清掉已结束的条目
    POST /api/train           完整参数 -> 算 effective -> 写配置 -> check -> 起训练
    POST /api/stop            杀掉训练进程树
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

# 面板后端（panel/）以**顶层包**导入：server.py 是按脚本启动的，`sys.path[0]` 已经
# 是 `webui/`，所以是 `panel.xxx` 而不是 `webui.panel.xxx`（后者会把同一份代码加载
# 成两个模块对象，schema 缓存与 schema_hash 就各说各话）。这里兜一次底，
# 让 `python -m webui.server` 与测试里的 import 也落到同一个包上。
_WEBUI_DIR = Path(__file__).resolve().parent
if str(_WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(_WEBUI_DIR))

import console as panel_console  # noqa: E402  窗口里那套单键命令
from panel import backfill, config_builder, pylit  # noqa: E402
from panel import checks as panel_checks  # noqa: E402
from panel import outputs as panel_outputs  # noqa: E402
from panel import schema as panel_schema  # noqa: E402
from panel import slider_editor as panel_slider_editor  # noqa: E402
from panel import updater as panel_updater  # noqa: E402
from panel import weights as panel_weights  # noqa: E402
from panel.model_fetch import MODEL_FETCH  # noqa: E402  portable package: in-panel model download


class ApiError(Exception):
    """结构化错误：HTTP 语义码 + `{ok:false, stage, output}`（沿用现网约定）。"""

    def __init__(self, stage: str, output: str, status: int = 400):
        super().__init__(output)
        self.payload = {"ok": False, "stage": stage, "output": output}
        self.status = status


class PanelServer(ThreadingHTTPServer):
    """HTTP 服务。

    `allow_reuse_address` 必须关掉：Windows 上 SO_REUSEADDR 允许第二个进程也绑同一
    端口，两个面板会“都起来了”，请求却全被先绑的那个拿走 —— 表现为新代码生效不了、
    改完还是旧行为。关掉之后后来者 bind 会直接失败，能正常顺延或报错。
    """

    daemon_threads = True
    allow_reuse_address = False

    def handle_error(self, request, client_address) -> None:
        """被浏览器掐断的连接不算错误。

        参数页有缓存任务时每 1.5 秒轮询一次队列，关页面或刷新时那条连接会被对端
        直接 reset，`socketserver` 默认把整条栈打到 stderr —— 一晚上能刷满几十屏，
        真正该看的报错被埋在中间。其余异常照常交给父类。
        """
        if isinstance(
            sys.exc_info()[1],
            (ConnectionResetError, ConnectionAbortedError, BrokenPipeError),
        ):
            return
        super().handle_error(request, client_address)


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """这个端口上是不是已经有东西在应答。

    只靠 bind 失败判断不够（见 PanelServer 的注释），所以先连一下：连得上就是有人。
    TIME_WAIT 残留连不上，交给 bind 去处理。
    """
    with socket.socket() as s:
        s.settimeout(0.35)
        return s.connect_ex((host, port)) == 0


def panel_ping(host: str = "127.0.0.1", port: int = 7788, timeout: float = 0.8):
    """问一下这个端口上是不是「同一个仓库的丹炉面板」。是就返回它的 ping，否则 None。

    用来做单实例判断：占着端口的不一定是面板（可能是别的服务），所以不看端口号，
    看它自己报的 app / repo。
    """
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.request("GET", "/api/ping")
            resp = conn.getresponse()
            raw = resp.read(4096)
        finally:
            conn.close()
        if resp.status != 200:
            return None
        info = json.loads(raw.decode("utf-8", "replace"))
        return info if isinstance(info, dict) and info.get("app") == "danlu-panel" else None
    except (OSError, ValueError):
        return None


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUNS = REPO / "runs"
DEFAULT_OUT = RUNS / "webui"
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
# kogine.exe is a uv trampoline: it embeds this venv's absolute path, so it
# breaks the moment the folder is renamed or moved ("uv trampoline failed to
# canonicalize script path"). Run the same CLI as a module instead - a module
# import has no path baked into it.
KOGINE_CLI = REPO / ".venv" / "Lib" / "site-packages" / "kohakuengine" / "cli.py"
TRAIN_SCRIPT = REPO / "scripts" / "train" / "moss.py"
SLIDER_SCRIPT = REPO / "scripts" / "train" / "slider.py"
CFG_ROOT = REPO / "configs" / "moss"
STATIC = HERE / "static"
LOGS = HERE / "logs"
ROOTS_FILE = RUNS / ".roots.json"

# 训练器自检要起一个完整的 Python：导入 torch、读配置、查路径。
# 正常 15 到 30 秒。超过这个数说明环境卡住了（torch 导入、WMI、杀软扫盘），
# 不是配置写错，所以要快速失败并说清原因，别让页面干等五分钟。
CHECK_TIMEOUT = 120

# 点火后盯多久看它会不会秒退：显存规划拒绝、权重读不到都在权重加载之后立刻抛，
# 实测 2 到 6 秒内现形，取 8 秒留余量。更慢的失败交给监控页（那里有心跳判定）。
START_PROBE = 8.0

DEFAULT_WEIGHTS = REPO / "models" / "MOSS-Image-Base-Heal"
DATASETS_ROOT = REPO / "datasets"
DEFAULT_DATASET = DATASETS_ROOT / "myset"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
# 控制台里「值得标红」的特征词。规划器的拒绝语不一定带 error，所以另加几个语气词。
_ALERT_HINTS = (
    "error",
    "traceback",
    "exception",
    "fatal",
    "abort",
    "refus",
    "denied",
    "out of memory",
    "could not",
    "cannot",
    "not supported",
    "places",
    "unsupported",
)

# tqdm / 进度条也是「控制台独有」的行（写 stderr，不进 log.txt），
# 但它们不是报错。命中这些形状的行不参与告警挑选。
_PROGRESS_HINTS = ("%|", "it/s]", "s/it]", "batch ")


def _tail_text(path: Path, limit: int) -> str:
    """读文件末尾 limit 字节并按 utf-8 解码。日志动辄几十 MB，不能整份读。"""
    with path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        if size > limit:
            fh.seek(size - limit)
        else:
            # 文件比 limit 还小：指针刚才被 seek 到末尾了，不回到开头读出来就是空串。
            # （原来这里没回退，所有「小日志」都被当成空文件，控制台告警横幅因此
            # 永远不亮 —— 训练刚起来就崩的那种 run 恰好全是小日志。）
            fh.seek(0)
        return fh.read().decode("utf-8", "replace")

# loguru 的文件 sink 不带颜色，控制台带。同一句话在两边的字节不同，
# 直接比对会把每条彩色行都当成「控制台独有」→ 误报成告警；前端也会看到乱码。
_ANSI = re.compile(chr(27) + r"\[[0-9;]*[A-Za-z]")
# 面板刚打开时给一个「确实有图」的目录，省得默认值指着一个空壳还报错。
DATASET_CANDIDATES = (
    DEFAULT_DATASET,
    REPO / "datasets",
)


def first_image(root: Path, limit: int = 3000) -> str:
    """目录里第一张图的相对路径；没有就是空串。"""
    if not root.is_dir():
        return ""
    seen = 0
    try:
        for f in root.rglob("*"):
            if f.suffix.lower() in IMAGE_EXT and f.is_file():
                return f.relative_to(root).as_posix()
            seen += 1
            if seen > limit:
                break
    except OSError:
        return ""
    return ""


def best_dataset() -> Path:
    for c in DATASET_CANDIDATES:
        if first_image(c):
            return c
    for c in DATASET_CANDIDATES:
        if c.is_dir():
            return c
    return DATASETS_ROOT

# 面板起的训练进程：rel -> Popen
_PROCS: dict[str, subprocess.Popen] = {}

# 面板重启后 _PROCS 就空了，但训练还在跑。落一个 pid 文件在 run 目录里，
# 这样「停止」按钮在面板重启后依然能找到人。
PANEL_PID = ".panel.pid"


# 训练进程挂在面板进程的 Job Object 上：面板一退出（关掉 cmd 窗口、任务管理器结束、
# 崩溃都一样），作业句柄随之关闭，JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE 会把组里所有
# 进程一起收走。Windows 本身不会级联杀子进程，所以必须显式绑。
_JOB = None


def _job_handle():
    """进程退出时连带杀掉成员的作业对象；拿不到就返回 None（退化成旧行为）。"""
    global _JOB
    if os.name != "nt":
        return None
    if _JOB is not None:
        return _JOB or None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        job = k32.CreateJobObjectW(None, None)
        if not job:
            _JOB = 0
            return None

        class _Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
                ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoC(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class _Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _Basic),
                ("IoInfo", _IoC),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)  # ExtendedLimitInformation
        ):
            k32.CloseHandle(job)
            _JOB = 0
            return None
        _JOB = job
        return job
    except Exception:
        _JOB = 0
        return None


def bind_to_job(proc) -> bool:
    """把刚起的训练进程挂进作业；失败不影响训练本身，只是关面板时不会连带收走。"""
    job = _job_handle()
    if not job:
        return False
    try:
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        return bool(k32.AssignProcessToJobObject(job, int(proc._handle)))
    except Exception:
        return False


def terminate_job() -> None:
    """一次性杀掉作业里的全部进程（含 taskkill 漏掉的孙进程）。"""
    job = _JOB
    if not job:
        return
    try:
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.TerminateJobObject(job, 1)
    except Exception:
        pass


def note_stop(rel: str, why: str) -> None:
    """在 run 的 log.txt 尾巴上留一句「谁、为什么停的」。

    面板这里是唯一知道「训练为什么突然没了」的一方：进程被 TerminateProcess
    硬杀时自己写不了任何东西，事后只能靠这一行把原因锚住。
    """
    d = run_dir_of(rel)
    if d is None:
        return
    try:
        with (d / "log.txt").open("a", encoding="utf-8", errors="replace") as fh:
            fh.write("\n[面板] " + why + "\n")
    except OSError:
        pass


def kill_all_training() -> int:
    """停掉所有在跑的训练，返回停掉几个。关窗口/按 q/Ctrl+C 都走这里。"""
    with _LOCK:
        procs = list(_PROCS.items())
    stopped = 0
    for _rel, proc in procs:
        try:
            if proc.poll() is not None:
                continue
            note_stop(_rel, "面板正在退出（关窗口 / Ctrl+C / 输入 q），这次训练按设计一并停止。"
                            "想让它跑完就别关这个窗口——只按 s 是停训练、不退出面板。")
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True, text=True, encoding="mbcs", errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            else:
                proc.terminate()
            stopped += 1
        except Exception:
            pass
    terminate_job()
    return stopped


def last_metric(run_dir: Path) -> dict:
    """只读文件尾巴取最后一行指标 —— 控制台每几秒要看一眼，不能全量解析。"""
    f = run_dir / "metrics.jsonl"
    if not f.is_file():
        return {}
    try:
        with f.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 4096))
            tail = fh.read().decode("utf-8", "replace")
    except OSError:
        return {}
    for line in reversed(tail.splitlines()):
        line = line.strip()
        if not line or not line.endswith("}"):
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if isinstance(row, dict):
            return row
    return {}


# 控制台状态行用；main() 起来后填真实地址
PANEL_URL = ""

# SetConsoleCtrlHandler 的回调必须有人引用，否则被 GC 后 Windows 调到野指针上
_CTRL_HANDLER = None


def wait_key(prompt: str) -> None:
    """在控制台里停住等一个回车；没有 TTY 就立刻返回（别卡住脚本调用）。"""
    try:
        if not (sys.stdin and sys.stdin.isatty()):
            return
        input(prompt + " ")
    except (EOFError, KeyboardInterrupt, OSError):
        pass


def console_status() -> str:
    """一行话：面板地址 + 正在跑的训练现在到第几步。"""
    parts = [f"面板 {PANEL_URL}" if PANEL_URL else "面板（未起）"]
    live = [(rel, p) for rel, p in list(_PROCS.items()) if p.poll() is None]
    if not live:
        parts.append("空闲 —— 去面板里点火")
        return " · ".join(parts)
    for rel, _p in live[:2]:
        row = last_metric(RUNS / rel)
        step = row.get("step")
        total = row.get("steps") or row.get("total_steps")
        loss = row.get("loss")
        bits = [rel]
        if step is not None:
            bits.append(f"{int(step)}/{int(total)} 步" if total else f"{int(step)} 步")
        if isinstance(loss, (int, float)):
            bits.append(f"loss {loss:.4f}")
        parts.append("训练中 " + " ".join(bits))
    if len(live) > 2:
        parts.append(f"还有 {len(live) - 2} 个在跑")
    return " · ".join(parts)


def read_panel_pid(rel: str) -> int | None:
    # rel 是 run_rel() 产出的相对路径（webui/<name>），直接钉在 RUNS 下面解析，
    # 不走 abs_run_dir：那条路只放行登记过的外部根目录。
    try:
        d = safe_join(RUNS, rel)
    except ValueError:
        return None
    if d is None:
        return None
    try:
        return int((d / PANEL_PID).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
# 手动停止的 run：监控页据此区分「你让它停」和「它自己崩了」。
_STOPPED: set[str] = set()
_LOCK = threading.Lock()
ERROR_LOG = LOGS / "server-errors.log"


def log_server_error(where: str, detail: str) -> None:
    """把处理请求时抛的真异常记下来 —— 回写响应失败会再抛一次，那样根因就丢了。"""
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        with ERROR_LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {where}\n{detail}\n")
    except OSError:
        pass



# --------------------------------------------------------------------------- 工具


_EXPORT_STEP = re.compile(r"--step(\d{8})-")


def safe_join(root: Path, rel: str) -> Path:
    """把前端给的相对路径钉在 root 里，挡住 ../ 穿越。"""
    rel = (rel or "").replace("\\", "/").strip("/")
    target = (root / rel).resolve()
    if root.resolve() not in target.parents and target != root.resolve():
        raise ValueError(f"path outside {root.name}: {rel}")
    return target


def jsonify(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")


# ---------------------------------------------------------------- 外观 · 背景图
# 用户自己挑一张图当页面背景，虚化/压暗在前端用 CSS 变量调，这里只管「存哪张」。
# 存进 static/bg/ 是因为静态服务已经能发这个目录，不用再开一条读图路由；
# 文件名带内容哈希，换图就换 URL，浏览器缓存不会拿旧的糊上来。

LOOK_DIR = STATIC / "bg"
LOOK_MAX = 12 * 1024 * 1024          # 12 MB：4K 图够用，再大就是拖慢首屏
LOOK_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"GIF87a", ".gif"),
    (b"GIF89a", ".gif"),
)


def look_ext(raw: bytes, name: str) -> str | None:
    """认图片格式：先看文件头，认不出再看扩展名。宁可不收，也别存个坏文件。"""
    for magic, ext in LOOK_MAGIC:
        if raw.startswith(magic):
            return ext
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ".webp"
    if raw[4:8] == b"ftyp" and raw[8:12] in (b"avif", b"avis"):
        return ".avif"
    ext = Path(str(name or "")).suffix.lower()
    return ext if ext in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif") else None


def look_state() -> dict:
    """当前背景：url + 原始文件名 + 体积。没设过就全是 None。"""
    try:
        LOOK_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in LOOK_DIR.iterdir() if p.is_file() and p.name.startswith("bg-"))
    except OSError:
        return {"url": None, "name": None, "bytes": None}
    if not files:
        return {"url": None, "name": None, "bytes": None}
    p = files[-1]
    meta = {}
    try:
        side = LOOK_DIR / "bg.json"
        if side.is_file():
            meta = json.loads(side.read_text("utf-8"))
    except (OSError, ValueError):
        meta = {}
    return {
        "url": f"/static/bg/{p.name}",
        "name": meta.get("name") or p.name,
        "bytes": p.stat().st_size,
    }


def look_store(raw: bytes, name: str, ext: str) -> dict:
    LOOK_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(raw).hexdigest()[:10]
    target = LOOK_DIR / f"bg-{digest}{ext}"
    target.write_bytes(raw)
    for old in LOOK_DIR.iterdir():
        if old.is_file() and old.name.startswith("bg-") and old != target:
            try:
                old.unlink()
            except OSError:
                pass
    (LOOK_DIR / "bg.json").write_text(
        json.dumps({"name": str(name or target.name), "bytes": len(raw)}, ensure_ascii=False),
        "utf-8",
    )
    return look_state()


def look_clear() -> dict:
    try:
        LOOK_DIR.mkdir(parents=True, exist_ok=True)
        for old in LOOK_DIR.iterdir():
            if old.is_file():
                old.unlink()
    except OSError:
        pass
    return look_state()


def pid_alive(pid: int) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def load_extra_roots() -> list[Path]:
    """登记过的外部输出目录（面板只允许读这些目录里的 run）。"""
    raw = read_json(ROOTS_FILE, {}) or {}
    out: list[Path] = []
    for item in raw.get("roots", []):
        try:
            p = Path(str(item)).resolve()
        except OSError:
            continue
        if p.is_dir() and p not in out:
            out.append(p)
    return out


def remember_root(path: Path) -> None:
    """把外部输出目录记下来，下次面板启动还能看见里面的 run。"""
    try:
        p = path.resolve()
    except OSError:
        return
    if RUNS.resolve() in p.parents or p == RUNS.resolve():
        return
    roots = [str(x) for x in load_extra_roots()]
    text = p.as_posix()
    if text in roots:
        roots.remove(text)
    roots.insert(0, text)
    try:
        RUNS.mkdir(parents=True, exist_ok=True)
        ROOTS_FILE.write_text(
            json.dumps({"roots": roots[:8]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass  # 登记失败不影响训练本身


def resolve_out_dir(text: str) -> Path:
    """面板上的「输出目录」：留空=默认、相对=runs 下、绝对=原样。

    用户填 `runs/moss` 这种已经带 runs 前缀的相对路径时，不能再拼一层
    （否则落成 runs/runs/moss，run 目录整个错位）。"""
    t = (text or "").strip().strip('"')
    if not t:
        return DEFAULT_OUT
    p = Path(t)
    if p.is_absolute():
        return p.resolve()
    parts = [x for x in p.parts if x not in (".", "")]
    if parts and parts[0].lower() == "runs":
        return (REPO / p).resolve() if len(parts) > 1 else RUNS
    return safe_join(RUNS, t)


def is_run_dir(p: Path) -> bool:
    """一个目录算不算 run：有 config.json（完整快照）或 metrics.jsonl（已经在跑）都算。

    只看 config.json 会把命令行手动起的训练漏掉 —— 那种 run 有指标有日志，
    偏偏没有面板写的那份快照，界面里就找不到它。
    """
    return (p / "config.json").is_file() or (p / "metrics.jsonl").is_file()


def abs_run_dir(raw: str) -> Path:
    """abs: 前缀的 run 只有在登记的根目录里、且确实是 run 时才放行。"""
    try:
        p = Path(raw).resolve()
    except OSError as exc:
        raise FileNotFoundError(f"路径不可读：{raw}") from exc
    for root in load_extra_roots():
        if root == p or root in p.parents:
            if is_run_dir(p):
                return p
    raise ValueError(f"不在已登记的输出目录里：{raw}")


def find_run_dirs() -> list[Path]:
    """runs 下（两层以内）所有像 run 的目录。

    判定见 is_run_dir：config.json 或 metrics.jsonl 有一个就算。
    刚点火的 run 还没落任何文件，靠 _PROCS 补进来，
    否则面板会把它当成不存在、退回上一条 run。
    """
    found: list[Path] = []
    seen: set[str] = set()

    def scan(root: Path, depth: int = 2) -> None:
        if not root.is_dir():
            return
        try:
            level1 = sorted(root.iterdir())
        except OSError:
            return
        for item in level1:
            if not item.is_dir():
                continue
            if is_run_dir(item):
                if str(item) not in seen:
                    found.append(item)
                    seen.add(str(item))
                continue
            if depth > 1:
                try:
                    level2 = sorted(item.iterdir())
                except OSError:
                    continue
                for sub in level2:
                    if sub.is_dir() and is_run_dir(sub) and str(sub) not in seen:
                        found.append(sub)
                        seen.add(str(sub))

    scan(RUNS)
    for root in load_extra_roots():
        scan(root, depth=1)
    for rel in list(_PROCS.keys()):
        cand = run_dir_of(rel)
        if cand and cand.is_dir() and str(cand) not in seen:
            found.append(cand)
            seen.add(str(cand))
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return found


class _MEMSTATUS(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


_RAM_GB: list[float] = []
_VRAM_MB: list[int] = []


def total_ram_gb() -> float:
    """物理内存总量（GiB），查不到返回 0。"""
    if _RAM_GB:
        return _RAM_GB[0]
    gb = 0.0
    try:
        st = _MEMSTATUS()
        st.dwLength = ctypes.sizeof(_MEMSTATUS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            gb = round(st.ullTotalPhys / 1024 ** 3, 1)
    except Exception:
        gb = 0.0
    _RAM_GB.append(gb)
    return gb


def gpu_vram_mb() -> int:
    """显卡总显存（MiB），查不到返回 0。"""
    if _VRAM_MB:
        return _VRAM_MB[0]
    mb = 0
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        mb = int(float(out.stdout.strip().splitlines()[0]))
    except Exception:
        mb = 0
    _VRAM_MB.append(mb)
    return mb


_GPU_SNAP: list = []

# 别的进程占了 GPU 就别点火 —— 在 WDDM 上这不是「显存够不够」的问题：
# 实测开着 ComfyUI 时训练报 `Tried to allocate 115 MiB ... free: 4277141504`
# （4 GB 看着空），关掉 ComfyUI 后同样配置 2 步跑通、显存峰值只 2.79 GiB。
# 驱动不会把别的进程的 context 让出来，pytorch 报的 free 是虚的。
GPU_SHARE_HINT = "GPU 上还有 {} 在用（约 {} MiB）。8 GB 卡上它和训练抢显存，训练会在分配权重的阶段 OOM —— 报错里还会写着「显存还剩好几 GB」。先把它们关掉再点火。"


def gpu_others() -> list[dict]:
    """占着 GPU 的其他 CUDA 进程，排除自己这一支。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return []
    mine = {os.getpid()}
    try:
        mine.add(os.getppid())
    except Exception:
        pass
    rows = []
    for line in out.stdout.splitlines():
        parts = [c.strip() for c in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in mine:
            continue
        name = os.path.basename(parts[1].replace("\\", "/"))
        mem = 0
        if len(parts) >= 3:
            try:
                mem = int(float(parts[2]))
            except ValueError:
                mem = 0
        rows.append({"pid": pid, "name": name, "mb": mem})
    return rows


def gpu_busy_note() -> str:
    """点火前的 GPU 占用提示，没有别的进程就返回空串。"""
    others = gpu_others()
    if not others:
        return ""
    shown = "、".join(f"{r['name']}（pid {r['pid']}）" for r in others[:3])
    total = sum(r["mb"] for r in others)
    return GPU_SHARE_HINT.format(shown, total or "若干")



def gpu_stats(limit_s: float = 1.2) -> dict:
    """实时显卡读数。nvidia-smi 进程启动约 60ms，缓存 1.2 秒足够监控页 2 秒一次的轮询。"""
    now = time.time()
    if _GPU_SNAP and now - _GPU_SNAP[0][0] < limit_s:
        return _GPU_SNAP[0][1]
    query = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,name"
    out = {
        "ok": False, "name": "", "util": None, "mem_used": None, "mem_total": None,
        "mem_pct": None, "temp": None, "power": None, "power_limit": None,
    }
    try:
        res = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        line = res.stdout.strip().splitlines()[0]
        parts = [x.strip() for x in line.rsplit(",", 6)]
        if len(parts) == 7:
            def num(text):
                try:
                    return float(text)
                except (TypeError, ValueError):
                    return None
            out.update(
                ok=True,
                util=num(parts[0]),
                mem_used=num(parts[1]),
                mem_total=num(parts[2]),
                temp=num(parts[3]),
                power=num(parts[4]),
                power_limit=num(parts[5]),
                name=parts[6],
            )
            if out["mem_used"] and out["mem_total"]:
                out["mem_pct"] = round(out["mem_used"] / out["mem_total"] * 100, 1)
    except Exception as exc:
        out["error"] = str(exc)[:120]
    _GPU_SNAP[:] = [(now, out)]
    return out


def pinned_default() -> bool:
    """文本编码器要不要锁页内存。15.6 GiB 全 pin 需要主机内存留出足够余量，
    否则 cuMemHostAlloc 失败，而报错长得像显存不足 —— 宁可走可分页内存，慢一点也不炸。"""
    ram = total_ram_gb()
    return bool(ram and ram >= 40)


def run_rel(path: Path) -> str:
    """run 的稳定标识：runs/ 之下用相对路径，外面用 abs: 前缀的绝对路径。"""
    p = path.resolve()
    try:
        return p.relative_to(RUNS.resolve()).as_posix()
    except ValueError:
        return "abs:" + p.as_posix()


def run_dir_of(rel: str) -> Path | None:
    """把标识还原成目录；越界或未登记返回 None（不抛异常，给列表类调用用）。"""
    rel = (rel or "").strip()
    if not rel:
        return None
    try:
        if rel.startswith("abs:"):
            return abs_run_dir(rel[4:])
        return safe_join(RUNS, rel)
    except (ValueError, OSError, FileNotFoundError):
        return None


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


# run 目录 -> {"total": 已读到的行数, "pos": 对应字节偏移}
# 前端每次带上次的 `total` 回来，于是这里能直接 seek 到上次读到的位置，
# 只 parse 新追加的那几行（A13：两千步的 run 有十几 MB，整份解析每秒一次会卡死）。
_METRICS_POS: dict[str, dict] = {}


def read_metrics(run_dir: Path, after: int = 0) -> tuple[list[dict], int]:
    """`metrics.jsonl` 按**行数**偏移增量读：返回 `(新行, 总行数)`。

    `after` 是「已经拿过多少行」；`after <= 0` 时从头读。总行数就是下一次的 `after`。
    半行（正在写）不计数也不解析，下次请求会重新读到它。
    """
    f = run_dir / "metrics.jsonl"
    if not f.is_file():
        return [], 0
    key = str(f)
    rows: list[dict] = []
    total = 0
    pos = 0
    try:
        size = f.stat().st_size
        cached = _METRICS_POS.get(key)
        with f.open("rb") as fh:
            start = 0
            if after > 0 and cached and cached.get("total") == after and cached.get("pos", 0) <= size:
                # 快路径：上次正好读到第 after 行，直接从那个字节位置续读
                start = cached["pos"]
                total = after
                fh.seek(start)
            elif after > 0:
                # 慢路径：只跳过前 after 行的 JSON 解析（逐行数，不 json.loads）
                while total < after:
                    line = fh.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    total += 1
                start = fh.tell()
            for raw in fh:
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw.decode("utf-8", "replace"))
                except Exception:
                    # 正在写的半行：不计数，下次请求还从这一行读
                    break
                rows.append(obj)
                total += 1
            pos = fh.tell()
    except OSError:
        return [], 0
    # 只有「完整读到最后」才缓存位置，否则半行会让偏移错位
    if pos:
        if len(_METRICS_POS) > 256:
            _METRICS_POS.clear()
        _METRICS_POS[key] = {"total": total, "pos": pos}
    return rows, total


def tail_jsonl(path: Path, count: int = 1) -> list[dict]:
    """只读文件尾部若干行：列表页用它，避免把整份 metrics 读进来。"""
    if not path.is_file():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            window = min(size, 64 * 1024)
            fh.seek(max(0, size - window))
            chunk = fh.read().decode("utf-8", "replace")
    except OSError:
        return []
    rows = []
    for line in chunk.splitlines()[-(count + 1):]:
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows[-count:]


def tail_text(path: Path, lines: int = 80) -> str:
    """日志尾巴（面板只给最近的几十行，不整份读）。"""
    if not path.is_file():
        return ""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-lines:])
    except OSError:
        return ""


def tail_bytes(path: Path, size: int = 65536) -> str:
    """日志末尾的 size 个字节。

    tqdm 用 `\\r` 原地刷新，整段进度会粘成一行超长文本；按行读既吃内存又切不开，
    所以这里按字节从尾部取。
    """
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            start = max(0, fh.tell() - size)
            fh.seek(start)
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def run_activity(run_dir: Path) -> dict:
    """训练是否还活着。进程句柄是快路径，心跳是兜底：kogine 退出后 Python 训练可能还在写盘。"""
    rel = run_rel(run_dir)
    proc = _PROCS.get(rel)
    managed = proc is not None
    alive = bool(proc and proc.poll() is None)
    pid = proc.pid if alive else (read_panel_pid(rel) or 0)
    stamp = 0.0
    for name in ("log.txt", "metrics.jsonl"):
        p = run_dir / name
        if p.is_file():
            stamp = max(stamp, p.stat().st_mtime)
    idle = time.time() - stamp if stamp else 1e9
    # 训练器收尾时导出权重。现在每次保存也会导出一份（文件名带 --step00000800），
    # 所以「有导出文件」不再等于「跑完了」—— 只有无步数后缀的旧式文件，
    # 或者步数已经到配置里的 STEPS，才算收尾。
    exported = False
    exp = run_dir / "export"
    if exp.is_dir():
        try:
            final = int(
                json.loads((run_dir / "config.json").read_text(encoding="utf-8")).get(
                    "STEPS"
                )
                or 0
            )
        except (OSError, ValueError, TypeError):
            final = 0
        for f in exp.glob("*.safetensors"):
            m = _EXPORT_STEP.search(f.name)
            if m is None or (final and int(m.group(1)) >= final):
                exported = True
                break
    if managed:
        # 进程句柄只是快路径，不是真相：kogine 是 launcher，它退出之后
        # Python 训练进程可能还在写 metrics（用户实测「进程还在，面板说已结束」）。
        # 所以句柄死了还要看心跳 —— 两条都断才算停。
        active = (alive or idle < 90) and not exported
    else:
        active = idle < 90 and not exported
    return {
        "active": active,
        "pid": pid,
        "managed": managed,
        "idle_s": round(idle, 1),
        "heartbeat": stamp,
    }


def scan_samples(run_dir: Path) -> dict:
    root = run_dir / "samples"
    steps = []
    if root.is_dir():
        for folder in sorted(root.glob("step_*")):
            files = sorted(p.name for p in folder.glob("*.png"))
            if not files:
                continue
            try:
                step = int(folder.name.split("_")[1])
            except (IndexError, ValueError):
                continue
            steps.append({"step": step, "dir": f"samples/{folder.name}", "files": files})
    grid = "samples/grid.png" if (root / "grid.png").is_file() else ""
    return {"steps": steps, "grid": grid}


SCAN_SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", ".cache",
    "site-packages", ".mypy_cache", ".pytest_cache", "models",
}
SCAN_LIMIT = 20000
_KOHYA_PREFIX = re.compile(r"^((?:\d+_)+)(.*)$")
_DS_SCAN_CACHE: dict[tuple, tuple[float, dict]] = {}
_DS_SCAN_TTL = 60.0
_CATALOG_LOG_RE = re.compile(r"catalog:\s*(\d+)\s*images")


def count_dataset_images(root: Path, limit: int = SCAN_LIMIT) -> dict:
    """统计图片与同名 txt。递归但有预算，目录填大了不会把面板拖死。

    顺手累加字幕文件的字节数（只 stat 不读内容），面板拿它估每张图的文字 token，
    算「每步看几张」时才有依据 —— 光看 MAX_TEXT_TOKENS 会把批大小压到 1 张。
    同时也按 kohya 一级子目录的 `<repeats>_<name>` 前缀统计加权图数。
    """
    total = tagged = kohya_images = kohya_unique = 0
    cap_bytes = 0
    by_ext: dict[str, int] = {}
    seen = 0
    truncated = False
    if not root.exists():
        return {"kind": "missing", "exists": False, "images": 0, "tagged": 0,
                "kohya_images": 0, "kohya_unique": 0, "by_ext": {}, "cap_avg": 0}
    if not root.is_dir():
        return {"kind": "file", "exists": False, "images": 0, "tagged": 0,
                "kohya_images": 0, "kohya_unique": 0, "by_ext": {}, "cap_avg": 0}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d.lower() not in SCAN_SKIP_DIRS]
        rel_dir = os.path.relpath(dirpath, root)
        kohya_repeat = 0
        if rel_dir != "." and os.sep not in rel_dir:
            m = _KOHYA_PREFIX.match(rel_dir)
            kohya_repeat = int(m.group(1).strip("_").split("_")[0]) if m else 1
        for name in filenames:
            seen += 1
            if seen > limit:
                truncated = True
                break
            stem, ext = os.path.splitext(name)
            ext = ext.lower()
            if ext in IMAGE_EXT:
                total += 1
                by_ext[ext] = by_ext.get(ext, 0) + 1
                if rel_dir != "." and os.sep not in rel_dir:
                    kohya_unique += 1
                    kohya_images += kohya_repeat
                txt = os.path.join(dirpath, stem + ".txt")
                if os.path.isfile(txt):
                    tagged += 1
                    try:
                        cap_bytes += os.path.getsize(txt)
                    except OSError:
                        pass
        if truncated:
            break
    return {
        "kind": "dir", "exists": True, "images": total, "tagged": tagged,
        "kohya_images": kohya_images, "kohya_unique": kohya_unique,
        "by_ext": by_ext, "truncated": truncated,
        "cap_avg": round(cap_bytes / tagged, 1) if tagged else 0,
    }


def _cached_dataset_totals(datasets: list) -> dict:
    """带 60s 缓存的 DATASETS 图数统计，避免监控页每秒轮询重扫目录。"""
    key = tuple(
        (str(d.get("source") or "folder"), str(d.get("path") or ""))
        for d in datasets if isinstance(d, dict) and d.get("path")
    )
    if not key:
        return {"images": 0, "kohya_images": 0}
    now = time.time()
    hit = _DS_SCAN_CACHE.get(key)
    if hit and now - hit[0] < _DS_SCAN_TTL:
        return hit[1]
    images = 0
    kohya_images = 0
    for source, path_text in key:
        info = count_dataset_images(Path(path_text))
        n = int(info.get("images") or 0)
        if source == "kohya" and int(info.get("kohya_unique") or 0) > 0:
            images += int(info["kohya_unique"])
            kohya_images += int(info.get("kohya_images") or 0)
        else:
            images += n
            kohya_images += n
    out = {"images": images, "kohya_images": kohya_images}
    _DS_SCAN_CACHE[key] = (now, out)
    return out


def run_dataset_info(run_dir: Path, cfg: dict) -> dict:
    """监控页用：优先从 log.txt 首部读取训练器实际加载的 catalog 图数。"""
    datasets = cfg.get("DATASETS") if isinstance(cfg.get("DATASETS"), list) else []
    has_kohya = any(
        isinstance(d, dict) and str(d.get("source") or "") == "kohya" for d in datasets
    )
    images = 0
    source = ""
    log_path = run_dir / "log.txt"
    if log_path.is_file():
        try:
            with log_path.open("rb") as fh:
                head = fh.read(16384).decode("utf-8", errors="ignore")
            m = _CATALOG_LOG_RE.search(head)
            if m:
                images = int(m.group(1))
                source = "log"
        except (OSError, ValueError):
            pass
    kohya_images = 0
    if not images or has_kohya:
        scanned = _cached_dataset_totals(datasets)
        if not images and scanned["images"]:
            images = scanned["images"]
            source = "scan"
        if has_kohya and scanned["kohya_images"] > images:
            kohya_images = scanned["kohya_images"]
    return {"images": images, "kohya_images": kohya_images, "source": source}


FAIL_HINTS = (
    "Traceback (most recent call last)",
    "Error:", "error:", "RuntimeError", "ValueError", "TypeError",
    "CUDA error", "out of memory", "OUT_OF_MEMORY", "OOM",
    "invalid", "no profile fits", "Killed", "assert",
)


def failure_hint(run_dir: Path) -> str:
    """训练非正常退出时，从日志尾部捞最后一条像错误现场的行。"""
    console = LOGS / f"{run_dir.name}.console.log"
    for f in (console, run_dir / "log.txt"):
        if not f.is_file():
            continue
        text = tail_text(f, 600)
        for line in reversed(text.splitlines()):
            stripped = line.strip()
            if len(stripped) < 12:
                continue
            if any(h in stripped for h in FAIL_HINTS):
                return stripped[:400]
    return ""


RUN_HEAD = re.compile(r"run\s+[^:]+:\s+(\w+)\s+(\w+)\s+on\s+([^,]+),\s+(\d+)\s+steps")


def log_meta(run_dir: Path) -> dict:
    """config.json 丢了（命令行起的 run）时，从 log.txt 首行把能确定的参数捞回来。

    首行长这样：`[training.entry] [INFO] run gzc2-12: lora bf16 on cuda:0, 1000 steps`。
    捞不到就返回空字典，前端继续显示「还没落 config.json」。
    """
    f = run_dir / "log.txt"
    if not f.is_file():
        return {}
    try:
        head = f.read_text("utf-8", errors="replace")[:2000]
    except OSError:
        return {}
    m = RUN_HEAD.search(head)
    if not m:
        return {}
    return {
        "ALGO": m.group(1),
        "PRECISION": m.group(2),
        "DEVICE": m.group(3).strip(),
        "STEPS": int(m.group(4)),
    }


PICK_TITLE = "选择路径"
PICK_TIMEOUT = 300
PICK_MAX_TITLE = 80

# 服务器进程起的对话框抢不到前台，无 owner 的 ShowDialog 会开在浏览器背后，
# 用户以为点了没反应。一个 1px、无边框、全透明、TopMost 的窗口承载 Z 序：
# TopMost 是 Z 序带，被它 own 的窗口自然画在上面，不需要前台权限。
_PS_OWNER = (
    "$owner = New-Object System.Windows.Forms.Form;"
    "$owner.TopMost = $true;"
    "$owner.ShowInTaskbar = $false;"
    "$owner.FormBorderStyle = 'None';"
    "$owner.Opacity = 0;"
    "$owner.Width = 1; $owner.Height = 1;"
    "$owner.StartPosition = 'CenterScreen';"
    "$owner.Show(); $owner.Activate();"
)


def to_int(text: str, default: int = 0) -> int:
    """把查询参数转成 int。坏值退回 default —— 一个手改的 URL 不该让整页数据消失。"""
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return default


def _ps_quote(s: str) -> str:
    return "'" + str(s or "").replace("'", "''") + "'"


def _start_dir(initial: str) -> str:
    """把字段里当前的值折成一个存在的起始目录，折不出来就返回空串。"""
    raw = (initial or "").strip().strip('"')
    if not raw:
        return ""
    p = Path(raw)
    if p.is_file():
        p = p.parent
    return str(p) if p.is_dir() else ""


def _pick_argv(kind: str, title: str, initial: str) -> list[str] | None:
    """这台机器上能用的选择器命令，没有就返回 None。"""
    if os.name != "nt":
        return None
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if not ps:
        return None
    t = "".join(c for c in str(title or PICK_TITLE) if c.isprintable())[:PICK_MAX_TITLE]
    t = t or PICK_TITLE
    start = _start_dir(initial)
    sel = f"$d.SelectedPath = {_ps_quote(start)};" if start else ""
    ini = f"$d.InitialDirectory = {_ps_quote(start)};" if start else ""
    if kind == "file":
        body = (
            "$d = New-Object System.Windows.Forms.OpenFileDialog;"
            f"$d.Title = {_ps_quote(t)};"
            "$d.Filter = 'safetensors (*.safetensors)|*.safetensors|所有文件 (*.*)|*.*';"
            "$d.CheckFileExists = $false;$d.ValidateNames = $false;"
            + ini
            + "if ($d.ShowDialog($owner) -eq 'OK') { [Console]::Out.Write($d.FileName) }"
        )
    else:
        body = (
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog;"
            f"$d.Description = {_ps_quote(t)};"
            + sel
            + "if ($d.ShowDialog($owner) -eq 'OK') { [Console]::Out.Write($d.SelectedPath) }"
        )
    return [
        ps,
        "-NoProfile",
        "-STA",
        "-Command",
        # 控制台编码默认是代码页（中文 Windows 是 cp936），中文路径会变乱码或
        # 直接解码失败；先说清楚输出用 UTF-8。
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8;"
        "Add-Type -AssemblyName System.Windows.Forms;"
        + _PS_OWNER + body + ";$owner.Close()",
    ]


def pick_available() -> bool:
    """这台机器上有没有可用的系统选择器（只探测，不弹窗）。"""
    return _pick_argv("dir", "", "") is not None


def pick_path(kind: str, title: str, initial: str) -> dict:
    """开系统对话框挑一个路径，返回 {"path": str, "available": bool}。

    path 为空表示取消；available 为假表示这台机器根本没有选择器（非 Windows、
    没有 powershell），前端据此把按钮藏掉，而不是让用户点了没反应。
    """
    argv = _pick_argv(kind, title, initial)
    if argv is None:
        return {"path": "", "available": False}
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            # 每个后端都被要求以 UTF-8 回答；按平台代码页解码会在第一个中文路径上崩。
            encoding="utf-8",
            errors="replace",
            timeout=PICK_TIMEOUT,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return {"path": "", "available": True}
    except OSError:
        return {"path": "", "available": False}
    if proc.returncode != 0:
        return {"path": "", "available": True}
    chosen = proc.stdout.splitlines()[0].strip() if proc.stdout.strip() else ""
    return {"path": chosen, "available": True}


def probe_weights(root: Path) -> dict:
    """底模完整性：HF 布局要 transformer / text_encoder / vae 里真有 safetensors。

    单文件（Comfy 导出的 DiT .safetensors）进来时只说明「这一个是齐的」，
    文本编码器与 VAE 得另外给，由 probe_file 单独看。
    """
    parts = {}
    if not root.exists():
        return {"kind": "missing", "exists": False, "ready": False, "parts": {}}
    if root.is_file():
        ok = root.suffix.lower() == ".safetensors"
        return {"kind": "safetensors", "exists": True, "ready": ok, "parts": {}}
    if not root.is_dir():
        return {"kind": "file", "exists": False, "ready": False, "parts": {}}
    for name in ("transformer", "text_encoder", "vae"):
        folder = root / name
        files = [p for p in folder.glob("*.safetensors")] if folder.is_dir() else []
        if not files and folder.is_dir():
            files = list(folder.rglob("*.safetensors"))
        parts[name] = {"exists": folder.is_dir(), "files": len(files)}
    ready = all(v["files"] > 0 for v in parts.values())
    return {"kind": "dir", "exists": True, "ready": ready, "parts": parts}


def probe_file(path: Path) -> dict:
    """单个权重路径：文件要看后缀，目录要里面有 safetensors。"""
    if not path or str(path) in ("", "."):
        return {"kind": "empty", "exists": False, "ready": False, "files": 0}
    if path.is_file():
        return {"kind": "safetensors", "exists": True,
                "ready": path.suffix.lower() == ".safetensors", "files": 1}
    if path.is_dir():
        files = list(path.glob("*.safetensors")) or list(path.rglob("*.safetensors"))
        return {"kind": "dir", "exists": True, "ready": bool(files), "files": len(files)}
    return {"kind": "missing", "exists": False, "ready": False, "files": 0}


# The package downloads its model into models/, so both candidates are the same folder.
# 不写不改；用户自己那份删掉之后还能直接拿它训，不用再下一份 26 GB。
NEXT_WEIGHTS = REPO / "models" / "MOSS-Image-Base-Heal"


def pick_default_weights() -> Path:
    """Pick a model directory that really has weights in it."""
    candidates: list[Path] = [DEFAULT_WEIGHTS]
    models_dir = REPO / "models"
    try:
        if models_dir.is_dir():
            dirs = sorted(p for p in models_dir.iterdir() if p.is_dir())
            dirs.sort(key=lambda p: (
                0 if p.name in ("MOSS-Image-Base", "MOSS-Image-Base-Heal") else 1,
                p.name,
            ))
            candidates.extend(dirs)
    except OSError:
        pass
    candidates.append(NEXT_WEIGHTS)
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        try:
            if probe_weights(cand)["ready"]:
                return cand
        except OSError:
            continue
    return DEFAULT_WEIGHTS


def list_children(root: Path, limit: int = 60) -> list[str]:
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.iterdir()):
        if p.is_dir():
            out.append(str(p))
        if len(out) >= limit:
            break
    return out


 # --------------------------------------------------- 配置生成（v2 起在 panel/）
#
# `build_config` / `build_toml` / `run_to_params` 连同它们的一串辅助函数原来在这里，
# v2 起搬到 `panel/` 包（纯标准库、可单测、能被预览/点火/回填三处共用）：
#
#   panel/config_builder.py  config.py 文本 + 行号级 diff + effective（I2/I3）
#   panel/backfill.py        config.json -> 表单参数（替 run_to_params）
#   panel/checks.py          三级本地校验 + deep_check（让训练器自己再判一遍）
#   panel/weights.py         三形态探测（前端「探测」与点火前拦截同一实现）
#
# server.py 只留：收参数 -> 调纯函数 -> 落盘 -> 起进程。


def cfg_num(cfg: dict, key: str, default: float) -> float:
    """config.json 里的数值（老 run 里可能是字符串）。"""
    try:
        return float(cfg.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def cfg_int(cfg: dict, key: str, default: int) -> int:
    return int(cfg_num(cfg, key, default))


def cfg_str(cfg: dict, key: str, default: str) -> str:
    value = cfg.get(key)
    return default if value is None or value == "" else str(value)


# ----------------------------------------------------------------------- 服务


def _auto_memory_fallback(params: dict, explicit, vram_mb=None) -> tuple[dict, object, str]:
    """显存档没人动过 + 本机显存 < 10 GB → 用 8 GB 档，并把它当成显式选择写进配置。

    面板的默认层栈不含 vram 档，`MEMORY_PROFILE` 会落回脚本默认 "balanced"（24 GB 那一档）；
    8 GB 卡按这套配置加载底模就 OOM。用户显式选过（`memory` 在 changes 里）就完全尊重他。
    """
    if vram_mb is None:
        vram_mb = gpu_vram_mb()
    wanted = pylit.as_text(params.get("memory"))
    if explicit is None:
        untouched = wanted in ("", "auto")
        keys = None
    else:
        untouched = "memory" not in explicit
        keys = set(explicit)
    if not untouched or not vram_mb or vram_mb >= 10 * 1024:
        return params, explicit, ""
    note = (f"显存档没选，按本机 {vram_mb / 1024:.1f} GB 显存自动用 8 GB 档（minimal）；"
            "要换就在面板里明确选一档")
    return {**params, "memory": "minimal"}, (None if keys is None else keys | {"memory"}), note


def _rec_memory(vram_mb=None) -> str:
    """本机显存对应的推荐显存档（<7 GB 走 6 GB 档，<10 GB 走 8 GB 档）。

    和 `panel_schema.build_schema` 用的是同一个 `recommended()`：面板显示的默认
    层栈与真点火生成的配置必须来自同一处判断，否则会出现「面板写 768²、配置里
    却是 vram_24g 的 1024²」。
    """
    try:
        rec = panel_schema.recommended({"vram_mb": int(vram_mb or 0)})
    except (TypeError, ValueError):
        rec = None
    return str((rec or {}).get("memory") or "")


def _apply_rec_memory(params: dict, vram_mb=None) -> str:
    """没人指定显存档时，把它补成推荐值；返回补上的档名（没补就是空串）。"""
    if str(params.get("memory") or "").strip():
        return ""
    pick = _rec_memory(vram_mb)
    if pick:
        params["memory"] = pick
    return pick


# ---------------------------------------------------------------- 自动建缓存
#
# offline 缓存是 per-dataset 的：<数据集>/cache/latents.db 不在，第一个 step 就
# CacheMiss，而训练器把原因只写进 console.log，log.txt 里一个字都没有 —— 用户
# 看到的现象就是「训练从第 0 步开始，然后没了」。面板点火前会拦住，队列则自己
# 跑一遍缓存 pass 再点火，这样「换数据集 → 加入队列」就够了。
#
# 缓存脚本吃训练配置，但它不像训练器那样自己推 <WEIGHTS>/vae 与
# <WEIGHTS>/text_encoder（encoders/specs.py 直接读 IMAGE_ENCODER_KWARGS），所以
# 这里复制一份训练配置、在末尾补两行赋值：模块级赋值最后执行，压过 use_config。

CACHE_PASSES = (
    ("latents", "scripts/data/cache_latents.py", "latents.db", "潜变量"),
    ("text", "scripts/data/cache_text.py", "text.db", "文本向量"),
)


def cache_cfg_text(cfg_text: str, weights: Path) -> str:
    """训练配置 + 缓存脚本要的两行 encoder 根目录（cfg 里写过就不动）。"""
    add = []
    if "IMAGE_ENCODER_KWARGS" not in cfg_text:
        add.append("IMAGE_ENCODER_KWARGS = {'path': %s, 'device': 'cuda'}"
                   % pylit.py_path(weights / "vae"))
    if "TEXT_ENCODER_KWARGS" not in cfg_text:
        add.append(
            "TEXT_ENCODER_KWARGS = "
            "{'path': %s, 'device': 'cuda', 'plan': {'solo': True, 'pinned': False}}"
            % pylit.py_path(weights / "text_encoder")
        )
    if not add:
        return cfg_text
    return (cfg_text + "\n# panel: cache passes need explicit encoder roots\n"
            + "\n".join(add) + "\n")


def cache_passes_for(errors: list) -> list:
    """把 kind=cache 的 error 映射成要跑的 pass（顺序固定：先 VAE 后文本）。"""
    fields = {str(c.get("field") or "") for c in errors if c.get("kind") == "cache"}
    out = []
    for key, script, db, label in CACHE_PASSES:
        need = "latentCache" if key == "latents" else "textCache"
        if need in fields:
            out.append({"key": key, "script": script, "db": db, "label": label})
    return out


# 队列里正在建缓存的条目：qid -> {passes, index, proc, log, cfg, dir, dataset}
_CACHE_JOBS: dict[str, dict] = {}


def _ds_key(path) -> str:
    """数据集比较键：Windows 上大小写、斜杠、尾分隔符都不该算成两个数据集。"""
    try:
        text = os.path.realpath(str(Path(str(path))))
    except (OSError, ValueError):
        text = str(path)
    return os.path.normcase(os.path.normpath(text))


def cache_busy(dataset) -> dict | None:
    """同一个数据集上还活着的缓存 pass（没有就返回 None）。

    两个 pass 会写同一个 <数据集>/cache/*.db，还抢同一批 CPU 核：实测单个 pass
    9.3 秒/条，两个并行变 11.9 秒/条，等于白花一半时间。所以按数据集互斥，不分
    pass 类型 —— 一个编 latent 一个编 text 也不该同时跑。
    """
    want = _ds_key(dataset)
    for qid, job in list(_CACHE_JOBS.items()):
        if _ds_key(job.get("dataset")) != want:
            continue
        proc = job.get("proc")
        if proc is not None and proc.poll() is None:
            return {"qid": qid, "job": job}
    return None


def _is_slider_params(params: dict | None) -> bool:
    """表单 / changes 是否处于滑块炼制模式。"""
    return str((params or {}).get("trainMode") or "").strip() == "slider"


def _reusable_run_dir(run_dir: Path) -> bool:
    """上一次点火停在缓存阶段留下的空壳可以复用（只有配置，没有训练痕迹）。

    不复用的话每次重试都往下加一个 -2、-3，runs/ 里攒一串什么都不干的目录。
    """
    for name in ("metrics.jsonl", "log.txt", "config.json", PANEL_PID):
        if (run_dir / name).exists():
            return False
    return True


def cache_estimate(dataset: Path, effective: dict) -> str:
    """这一遍要编多少条、大概多久 —— 点完按钮唯一想知道的事。

    文本编码器在 8~10 GB 卡上会被 `default_auto_memory` 挪到 host（同卡还要放
    DiT），host 上实测约 10 秒一条；条目数是 图数 × CAPTION_VARIANTS + 1 条空提示。
    """
    info = count_dataset_images(dataset)
    images = int(info.get("images") or 0)
    if not images:
        return ""
    try:
        variants = max(1, int(effective.get("CAPTION_VARIANTS") or 1))
    except (TypeError, ValueError):
        variants = 1
    n_text = images * variants + 1
    minutes = max(1, round(n_text * 10 / 60))
    return (f"{images} 张图 × {variants} 个变体 = 约 {n_text} 条文本，"
            f"host 上编码约 {minutes} 分钟")


def start_cache_pass(job: dict, index: int) -> str:
    """起第 index 个缓存 pass，日志落在 run 目录的 cache-<key>.log。失败返回原因。"""
    spec = job["passes"][index]
    env = dict(os.environ)
    env.update({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(job.get("gpu", 0)),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        # tqdm redraws with \r and a block-buffered pipe would hold those lines
        # back until the process exits - which is exactly the "no progress" the
        # panel has to show.
        "PYTHONUNBUFFERED": "1",
    })
    log = Path(job["dir"]) / f"cache-{spec['key']}.log"
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    try:
        with log.open("w", encoding="utf-8", errors="replace") as handle:
            proc = subprocess.Popen(
                [str(PYTHON), "-m", "kohakuengine.cli", "run", str(REPO / spec["script"]),
                 "--config", str(job["cfg"])],
                cwd=str(REPO), env=env, stdout=handle, stderr=subprocess.STDOUT,
                creationflags=flags,
            )
    except OSError as exc:
        return f"起不来{spec['label']}缓存进程：{exc}"
    bind_to_job(proc)
    job.update({"index": index, "proc": proc, "log": log})
    return ""


_CACHE_TQDM = re.compile(
    r"(?P<done>\d+)/(?P<total>\d+)\s*\[\s*(?P<elapsed>[0-9:]+)\s*<\s*(?P<remain>[0-9:?]+)"
)


def cache_progress_note(job: dict) -> str:
    """队列条目上那一行：正在编什么、编到第几条、还剩多久。

    读不到 tqdm 段就只报阶段 —— 总比一个不动的「正在编文本向量」强。
    """
    spec = job["passes"][job["index"]]
    head = f"缓存 {job['index'] + 1}/{len(job['passes'])}：正在编{spec['label']}"
    segs = list(_CACHE_TQDM.finditer(tail_bytes(job["log"])))
    if not segs:
        return head
    seg = segs[-1]
    note = f"{head} {seg.group('done')}/{seg.group('total')}"
    remain = seg.group("remain")
    if remain and remain != "?":
        note += f"，剩 {remain}"
    return note


def advance_cache(it: dict) -> str:
    """推进一条正在建缓存的队列条目。

    返回 "wait"（还在编）、"changed"（状态变了，存盘）、"ready"（全部建好，该点火）。
    """
    qid = str(it.get("id") or "")
    job = _CACHE_JOBS.get(qid)
    if job is None:
        it["status"] = "failed"
        it["note"] = "建缓存的记录不见了（面板重启过），把这条重新加一次队列"
        it["ended"] = time.time()
        return "changed"
    proc = job.get("proc")
    code = proc.poll() if proc is not None else None
    if code is None:
        note = cache_progress_note(job)
        if note != it.get("note"):
            it["note"] = note
            return "changed"
        return "wait"
    spec = job["passes"][job["index"]]
    db = Path(job["dataset"]) / "cache" / spec["db"]
    if code != 0 or not (db.is_file() and db.stat().st_size > 4096):
        tail = tail_text(job["log"], 24).strip()[-500:]
        it["status"] = "failed"
        it["note"] = (f"建{spec['label']}缓存失败（exit {code}）：{tail}" if code
                      else f"建{spec['label']}缓存跑完了，但没写出 {spec['db']}：{tail}")
        it["ended"] = time.time()
        _CACHE_JOBS.pop(qid, None)
        return "changed"
    nxt = job["index"] + 1
    if nxt < len(job["passes"]):
        err = start_cache_pass(job, nxt)
        if err:
            it["status"] = "failed"
            it["note"] = err
            it["ended"] = time.time()
            _CACHE_JOBS.pop(qid, None)
            return "changed"
        it["note"] = f"缓存 {nxt + 1}/{len(job['passes'])}：正在编{job['passes'][nxt]['label']}"
        return "changed"
    _CACHE_JOBS.pop(qid, None)
    it["note"] = "缓存建好了，接着点火"
    return "ready"


def start_run(body: dict, from_queue: bool = False,
              allow_cache: bool = False, reuse: Path | None = None) -> dict:
    """校验并点火一次训练。api_train 与队列都走这里，逻辑只留一份。

    `from_queue` 为真时跳过「有没有训练在跑」的检查：队列推进时上一条刚结束，
    心跳还在 90 秒窗口里，这里若拦就会把整条队列卡住。

    `allow_cache` 为真时，只有缓存缺失这一种 error（kind=cache）不当失败，而是
    返回 stage=cache 让队列先跑缓存 pass —— 用户排进去，缓存和训练自己接上。

    `reuse` 给一个已经建好的 run 目录：缓存 pass 跑完之后重新点火时要落在同一个
    目录，否则会新建一个 -2 出来，缓存白建。
    """
    if not from_queue and any_training_alive():
        return {
            "ok": False,
            "stage": "busy",
            "output": (
                "已经有一个训练在跑了。同一张卡上再起一个，两边都会因为显存不够中途死掉 —— "
                "等它跑完，或者先去监控页把它停下。想连排请用「加入队列」。"
            ),
        }
    # 队列条目兼容两种形态：v2 存完整 body（含 params/changes），旧条目直接是 params
    params = body.get("params") if isinstance(body.get("params"), dict) else dict(body or {})
    slider = _is_slider_params(params)
    keys = ("weights",) if slider else ("weights", "dataset")
    for key in keys:
        if not params.get(key):
            return {"ok": False, "stage": "input", "output": f"缺少 {key}"}
    weights = Path(str(params["weights"]))
    dataset = Path(str(params["dataset"])) if params.get("dataset") else None
    # Comfy 单文件形态：WEIGHTS 是一个 .safetensors，不是目录。
    single_weights = weights.is_file() and weights.suffix.lower() == ".safetensors"
    if not (weights.is_dir() or single_weights):
        return {"ok": False, "stage": "input", "output": f"底模不存在：{weights}"}
    if slider:
        if not weights.is_dir():
            return {"ok": False, "stage": "input",
                    "output": "滑块炼制需要完整 pipeline 目录（含 transformer/ text_encoder/ vae/）"}
        if not SLIDER_SCRIPT.is_file():
            return {"ok": False, "stage": "env",
                    "output": f"找不到滑块训练脚本：{SLIDER_SCRIPT}"}
    elif dataset is None or not dataset.is_dir():
        return {"ok": False, "stage": "input", "output": f"数据集目录不存在：{dataset}"}

    if allow_cache and not slider:
        # 这个数据集已经在编缓存：别再起第二个 pass，也别再建一个 -2 目录。
        # 后端这道闸是上一版缺的 —— 界面停在参数页、用户以为没反应又点一次
        # （或改点「加入队列」），两条路径各起一个 pass，两个进程同写一个 db。
        busy = cache_busy(dataset)
        if busy is not None:
            return {
                "ok": False,
                "stage": "busy",
                "output": (
                    f"这个数据集正在建缓存（队列 {busy['qid']}，"
                    f"{cache_progress_note(busy['job'])}）—— 编完它会自己接着开跑。"
                    "现在再点一次只会多起一个缓存进程，两个抢同一批 CPU 核，更慢。"
                ),
                "busy_qid": busy["qid"],
                "queue": queue_pub(),
            }

    if not PYTHON.is_file() or not KOGINE_CLI.is_file():
        return {"ok": False, "stage": "env", "output": "venv 里找不到 python.exe / kohakuengine"}

    out_raw = str(params.get("sliderOutDir") or "runs/slider") if slider else str(params.get("outDir") or "")
    try:
        out_root = resolve_out_dir(out_raw)
    except ValueError as exc:
        return {"ok": False, "stage": "input", "output": f"输出目录不合法：{exc}"}
    if not out_root.is_dir():
        try:
            out_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return {"ok": False, "stage": "input", "output": f"建不出输出目录 {out_root}：{exc}"}
    name_key = "sliderRunName" if slider else "runName"
    raw_name = re.sub(r'[\/:*?"<>|]+', "-", str(params.get(name_key) or "").strip()).strip("-.")
    algo = "slider" if slider else pylit.as_text(params.get("algo"), "lora")
    tag = raw_name or time.strftime("%Y%m%d-%H%M%S") + "-" + algo + "-web"
    if reuse is not None:
        # 缓存 pass 跑完后再点火：必须落在同一个目录，否则会新建一个 -2，
        # 缓存白编一遍，用户还得多占一份盘。
        run_dir, tag = reuse, reuse.name
    else:
        run_dir = out_root / tag
        base, n = tag, 1
        # 上一次停在缓存阶段的空壳直接复用：每重试一次就多一个 -2/-3 的目录，
        # 是把「缓存没编完」这个状态记到了目录名上。
        while run_dir.exists() and not _reusable_run_dir(run_dir):
            n += 1
            tag = f"{base}-{n}"
            run_dir = out_root / tag
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"ok": False, "stage": "input", "output": f"建不出 run 目录 {run_dir}：{exc}"}
    remember_root(out_root)
    cfg_path = run_dir / "config.py"
    # 生成：schema 驱动（层栈 + 用户改动），纯函数，和预览走同一条路。
    # explicit 取 changes 的键集：表单是完整值，不能按「键存在」判改动。
    changes = body.get("changes") if isinstance(body.get("changes"), dict) else None
    explicit = set(changes) if changes is not None else None
    if slider:
        mem_note = ""
        try:
            built = config_builder.build(params, tag, out_root, explicit)
        except Exception:
            return {"ok": False, "stage": "config", "output": traceback.format_exc(limit=3)}
    else:
        params, explicit, mem_note = _auto_memory_fallback(params, explicit)
        try:
            _apply_rec_memory(params, gpu_vram_mb())
            built = config_builder.build(params, tag, out_root, explicit)
        except Exception:
            return {"ok": False, "stage": "config", "output": traceback.format_exc(limit=3)}
    try:
        cfg_path.write_text(built["text"], encoding="utf-8")
    except OSError as exc:
        return {"ok": False, "stage": "fs", "output": f"配置写不进去：{exc}"}

    # 先本地判一遍（比等训练器快，提示也更具体），error 直接拦
    panel_checks.set_vram_hint(gpu_vram_mb())
    local = panel_checks.local_checks(params, built["effective"])
    errors = [c for c in local if c["level"] == "error"]
    if errors:
        passes = cache_passes_for(errors) if (allow_cache and not slider) else []
        # 只有「缓存没建」这一类可以自动补；别的 error（路径不存在、显存不够）
        # 照样拦。混着来的时候先把别的说清楚，不然用户以为建完缓存就能跑。
        blocked = [c for c in errors if c.get("kind") != "cache"]
        if passes and not blocked:
            cache_cfg = cfg_path.with_name("cache_config.py")
            try:
                cache_cfg.write_text(cache_cfg_text(built["text"], weights), encoding="utf-8")
            except OSError as exc:
                return {"ok": False, "stage": "fs", "output": f"缓存配置写不进去：{exc}"}
            estimate = cache_estimate(dataset, built["effective"])
            return {
                "ok": False, "stage": "cache",
                "output": "缓存还没建，先编一遍：" + "、".join(p["label"] for p in passes),
                "estimate": estimate,
                "dir": str(run_dir), "run": tag, "rel": run_rel(run_dir),
                "config_path": str(cfg_path), "cache_config": str(cache_cfg),
                "cache_passes": passes, "checks": local,
            }
        return {
            "ok": False, "stage": "check",
            "output": "\n".join(f"- {c['text']}（{c['fix']}）" if c.get("fix") else f"- {c['text']}"
                                for c in errors),
            "config_path": str(cfg_path), "checks": local,
        }
    # 再让训练器自己校验一遍旋钮与路径（判据的唯一真相）
    deep = panel_checks.deep_check(built["text"], timeout=CHECK_TIMEOUT)
    deep_errors = [c for c in deep if c["level"] == "error"]
    if deep_errors:
        return {
            "ok": False, "stage": "check",
            "output": "\n".join(c["text"] for c in deep_errors),
            "config_path": str(cfg_path), "checks": local + deep,
        }

    env = dict(os.environ)
    env.update({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(params.get("gpu", 0)),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    # 8 GB 卡上默认分配器会因为碎片报 OOM（实测「Tried to allocate 96.00 MiB,
    # 4.38 GiB is free」）。这里用 max_split_size_mb 而不是 expandable_segments：
    # 后者在 Windows WDDM 上走 CUDA VMM 映射，实测反而报
    # 「expandable_segments: memory mapping failed with OOM ... trying to map
    # 20971520 bytes (free: 4237295616)」——显存明明够却映射不出来。
    # max_split_size_mb 只影响本地池的切分粒度，不碰 VMM，WDDM 下安全。
    # 用户自己设过就不覆盖。
    # PYTORCH_CUDA_ALLOC_CONF 故意不设：max_split_size_mb 会把大分配切成固定
    # 尺寸的段，reserved 反而涨（实测 6.5 vs 默认 5.5 GiB）。让 torch 用默认策略。
    LOGS.mkdir(parents=True, exist_ok=True)
    console = LOGS / f"{tag}.console.log"
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    # 句柄只活到子进程接手这一行：父进程留着这份写端会一直占着控制台日志
    # （Windows 上文件被锁、每次点火漏一个句柄），而且关了也读不到 EOF。
    with console.open("w", encoding="utf-8", errors="replace") as handle:
        script = SLIDER_SCRIPT if slider else TRAIN_SCRIPT
        proc = subprocess.Popen(
            [str(PYTHON), "-m", "kohakuengine.cli", "run", str(script),
             "--config", str(cfg_path)],
            cwd=str(REPO), env=env, stdout=handle, stderr=subprocess.STDOUT,
            creationflags=flags,
        )
    rel = run_rel(run_dir)
    with _LOCK:
        _PROCS[rel] = proc
    bind_to_job(proc)
    try:
        (run_dir / PANEL_PID).write_text(str(proc.pid), encoding="utf-8")
    except OSError:
        pass

    # 秒退类错误（显存规划拒绝、权重读不到）会在这里现形，别让前端以为跑起来了。
    # 时间窗见 START_PROBE：权重加载完才判显存，2 到 6 秒内出结果。
    deadline = time.time() + START_PROBE
    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.2)
    code = proc.poll()
    if code is not None:
        with _LOCK:
            _PROCS.pop(rel, None)
        tail = tail_text(console, 60).strip()
        if not tail:
            tail = f"训练进程启动后立即退出（exit {code}），没有任何输出。"
        elif "no profile fits" in tail:
            tail += (
                "\n\n显存不够，auto 拒绝启动。把「显存策略」改成 minimal、"
                "「底模精度」改成 int8、采样间隔设 0 再点火；"
                "确认能跑后再逐步加回来。"
            )
        return {
            "ok": False, "stage": "start", "rel": rel, "run": tag,
            "dir": str(run_dir),
            "config_path": str(cfg_path), "console": str(console),
            "output": tail,
        }
    return {
        "ok": True, "rel": rel, "run": tag, "pid": proc.pid,
        # GPU 上还有别的 CUDA 进程时把话说在前面：训练可能 OOM，而报错会说显存还够。
        "warning": gpu_busy_note(),
        "dir": str(run_dir),
        "config_path": str(cfg_path), "console": str(console),
        "checked": "训练器校验通过（config check）" + (f"；{mem_note}" if mem_note else ""),
    }


# ---------------------------------------------------------------- 训练队列
#
# 一次可以排多条，一条跑完自动接下一条。队列落盘在 webui/queue.json，
# 面板重启不丢；进程仍然挂在 Job Object 上，关掉面板整条链跟着停。

QUEUE_FILE = HERE / "queue.json"
QUEUE_MAX = 50
_QLOCK = threading.Lock()
# 刚点火的一条在这段时间内不判生死：加载底模要两三分钟，这段时间 run 目录里
# 一个字都还没有，按心跳判活必然判死。
QUEUE_START_GRACE = 180.0
# start_run 在锁外跑（写配置 + 校验 6-16 秒），这期间不能允许再点下一条。
_QLAUNCHING = False


def queue_load() -> dict:
    """读队列。文件缺了或坏了都当空队列，不让面板因为一个 json 起不来。"""
    try:
        data = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    items = data.get("items")
    if not isinstance(items, list):
        items = []
    try:
        seq = int(data.get("seq") or 0)
    except (TypeError, ValueError):
        seq = 0
    return {"items": [i for i in items if isinstance(i, dict)], "seq": seq}


def queue_save(q: dict) -> None:
    tmp = QUEUE_FILE.with_suffix(".json.tmp")
    try:
        tmp.write_text(
            json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp, QUEUE_FILE)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def queue_recover() -> None:
    """面板重启后把「建缓存中」的条目退回待跑。

    `_CACHE_JOBS` 只活在内存里，面板一退就没了：重启后这些条目既没有进程可推进，
    也会被 queue_tick 判成「建缓存的记录不见了」直接 failed。退回 waiting 让它重新
    走一遍点火 —— 缓存已经建好就正常开跑，没建好就再编一次。
    """
    q = queue_load()
    changed = False
    for it in q["items"]:
        if it.get("status") != "caching" or it.get("id") in _CACHE_JOBS:
            continue
        it["status"] = "waiting"
        it.pop("note", None)
        it.pop("started", None)
        changed = True
    if changed:
        queue_save(q)


def queue_rel_dir(rel: str) -> Path | None:
    rel = (rel or "").strip()
    if not rel:
        return None
    if rel.startswith("abs:"):
        return abs_run_dir(rel[4:])
    try:
        return safe_join(RUNS, rel)
    except ValueError:
        return None


def queue_label(body: dict) -> str:
    """列表上一行能认出来的摘要（兼容 {params, changes} 与扁平 params）。"""
    params = body.get("params") if isinstance(body.get("params"), dict) else (body or {})
    if _is_slider_params(params):
        name = str(params.get("sliderRunName") or "滑块").strip()
        raw_mode = str(params.get("sliderDataMode") or "custom")
        mode = {"custom": "自定义样本", "pairs": "配对缓存"}.get(raw_mode, raw_mode)
        return (
            f"{name} · 滑块({mode}) · {params.get('sliderEpochs') or 12} 轮 · "
            f"DIM {params.get('sliderRank') or 16}"
        )
    algo = str(params.get("algo") or "lora")
    head = "LoKr" if algo == "lokr" else algo.upper()
    if algo == "full":
        spec = ""
    elif algo == "lokr":
        spec = f" · factor {params.get('factor')}"
    else:
        spec = f" · DIM {params.get('dim') or 16}"
    ds = Path(str(params.get("dataset") or "")).name or "?"
    name = str(params.get("runName") or "").strip()
    parts = []
    if name:
        parts.append(name)
    parts.append(f"{head}{spec}")
    parts.append(f"{params.get('steps') or 0} 步")
    if ds and ds != name:
        parts.append(ds)
    return " · ".join(parts)


def queue_pub() -> dict:
    q = queue_load()
    # running 永远在最前，其余按数组里的先后 —— 调序就是交换数组元素，
    # 所以这里不能按 added 之类的时间戳重排，否则前端的上下箭白按。
    items = sorted(q["items"], key=lambda i: 0 if i.get("status") in ("running", "caching") else 1)
    active = running_rel()
    return {
        "items": items,
        "busy": bool(active) or any(i.get("status") in ("running", "caching") for i in items),
        "active": active,
        "max": QUEUE_MAX,
    }


def running_rel() -> str:
    """现在正在跑哪一个 run。面板重启过就只能靠心跳判断，此时返回空串。"""
    with _LOCK:
        for rel, proc in _PROCS.items():
            if proc.poll() is None:
                return rel
    return ""


def any_training_alive() -> bool:
    """有没有训练在跑。先看内存里的句柄，再退回心跳判断（面板重启过的情况）。"""
    with _LOCK:
        procs = list(_PROCS.values())
    if any(p.poll() is None for p in procs):
        return True
    for d in find_run_dirs():
        # 用户点过「停止」的那条：心跳文件可能还要凉 90 秒才判死，这段时间不能
        # 挡住队列的下一条（连排时按停止就是想让下一条马上接上）。
        if run_rel(d) in _STOPPED:
            continue
        if run_activity(d)["active"]:
            return True
    return False


def queue_adopt_orphan(ts: float, taken: set[str]) -> Path | None:
    """认领一条「没人认领的 run」：队列里记着 running，但 rel 是空的。

    面板被关掉/崩过一次之后就会留下这种条目——旧版是让它永远跳过，代价是
    队列从此卡死：后面排着的 waiting 一条都不会动，界面上还一直显示「正在跑」。
    这里按「正在跑的优先，其次 started 之后才出现的最新一条」去猜，猜不到就返回 None，
    由调用方决定写进 note 里告诉用户。
    """
    best: Path | None = None
    best_key = float("-inf")
    for d in find_run_dirs():
        rel = run_rel(d)
        if rel in taken or rel in _STOPPED:
            continue
        try:
            mf = d / "metrics.jsonl"
            stamp = (mf if mf.is_file() else d).stat().st_mtime
        except OSError:
            continue
        if stamp + 90.0 < ts:      # 比这条队列任务还早就存在的目录，不是它
            continue
        key = stamp + (1e9 if run_activity(d)["active"] else 0.0)
        if key > best_key:
            best_key, best = key, d
    return best


def queue_mark_stopped(rel: str, note: str = "手动停止") -> None:
    """把正在跑的那条队列任务立刻收尾，别让队列干等宽限期和心跳超时。"""
    if not rel:
        return
    with _QLOCK:
        q = queue_load()
        hit = False
        for it in q["items"]:
            if it.get("status") == "running" and (it.get("rel") or "").strip() == rel:
                it["status"] = "failed"
                it["note"] = note
                it["ended"] = time.time()
                hit = True
        if hit:
            queue_save(q)


def queue_tick() -> dict:
    """推进一步：在跑的那条收尾，空闲时点火队首。返回队列快照。

    `start_run` 要花几秒（写配置、跑校验、等进程起来），放在锁外做，
    否则 `/api/queue` 会被一次点火卡住。
    """
    global _QLAUNCHING
    if not QUEUE_FILE.is_file():
        return {"items": [], "busy": False, "max": QUEUE_MAX}

    launch: dict | None = None
    with _QLOCK:
        q = queue_load()
        items = q["items"]
        changed = False

        taken = {(i.get("rel") or "").strip() for i in items if (i.get("rel") or "").strip()}
        # 建缓存的条目单独走一条状态机：它没有训练进程，按 running 去判心跳会被
        # run_activity 立刻判死（run 目录里除了缓存日志什么都没有）。
        ready: dict | None = None
        for it in items:
            if it.get("status") != "caching":
                continue
            state = advance_cache(it)
            if state == "wait":
                continue
            changed = True
            if state == "ready":
                ready = dict(it)
        for it in items:
            if it.get("status") != "running":
                continue
            # rel 还是空的，说明 start_run 正在跑（写配置 + 校验要 6-16 秒）。
            # 这时 run 目录都还没建，queue_rel_dir("") 会把 runs/ 根目录当成
            # 这条 run，run_activity 一看没心跳就判它失败，于是队列一条接一条
            # 全点起来（实测四条同时跑、抢 8 GB 显存全崩）。
            if not (it.get("rel") or "").strip():
                started_at = float(it.get("started") or 0)
                if _QLAUNCHING or time.time() - started_at < QUEUE_START_GRACE:
                    continue
                # 过了点火窗口还空着：面板重启过（或 queue.json 被手工改过）。
                # 认领得到就当它正常在跑；认领不到就收尾，让队列继续往下走。
                ad = queue_adopt_orphan(started_at, taken)
                if ad is None:
                    it["status"] = "failed"
                    it["note"] = "队列记录里没留下目录，找不到这次 run（面板应该重启过）"
                    it["ended"] = time.time()
                    changed = True
                    continue
                it["rel"] = run_rel(ad)
                taken.add(it["rel"])
                it["note"] = "面板重启过，已重新认领这次 run"
                changed = True
                print(f"[queue] 认领 orphan run {it['rel']}", flush=True)
            if time.time() - float(it.get("started") or 0) < QUEUE_START_GRACE:
                continue
            try:
                d = queue_rel_dir(it.get("rel") or "")
            except (ValueError, OSError):
                # 登记过的输出根被搬走/删掉了：别让一条坏记录把整个队列线程带崩。
                it["status"] = "failed"
                it["note"] = "这条 run 的目录已经找不到了（输出目录被移动或删除？）"
                it["ended"] = time.time()
                changed = True
                continue
            act = run_activity(d) if (d and d.is_dir()) else {"active": False}
            if act.get("active"):
                break
            rows = read_metrics(d)[0] if (d and d.is_dir()) else []
            done = int(rows[-1].get("step") or 0) if rows else 0
            total = 0
            if d and d.is_dir():
                try:
                    total = int((read_json(d / "config.json", {}) or {}).get("STEPS") or 0)
                except (TypeError, ValueError, OSError):
                    total = 0
            finished = bool(total and done >= total)
            it["status"] = "done" if finished else "failed"
            it["done_step"] = done
            it["total"] = total
            it["ended"] = time.time()
            if finished:
                # 收尾文案要盖掉中途可能写上的「认领过」「重启过」之类，不然跑完了还挂着一句历史消息。
                it["note"] = f"跑完了：{done}/{total} 步"
            else:
                it["note"] = "训练进程提前退出，点开这条能看到它自己的日志末尾"
            changed = True

        if ready is None and not any(i.get("status") in ("running", "caching") for i in items):
            nxt = next((i for i in items if i.get("status") == "waiting"), None)
            if nxt is not None and not _QLAUNCHING and not any_training_alive():
                nxt["status"] = "running"
                nxt["started"] = time.time()
                launch = dict(nxt)
                _QLAUNCHING = True
                changed = True

        if changed:
            queue_save(q)

    if ready is not None:
        relaunch_after_cache(ready)

    if launch is not None:
        try:
            res = start_run(launch.get("body") or {}, from_queue=True, allow_cache=True)
            if res.get("stage") == "cache":
                _start_cache_job(launch, res)
                return queue_pub()
            if res.get("stage") == "busy":
                # 同一个数据集已经在编缓存（另一条路起的 pass）：这条退回 waiting，
                # 下一拍再看。判成 failed 会把它扔出队列 —— 它只是还没轮到。
                with _QLOCK:
                    q = queue_load()
                    it = next((i for i in q["items"] if i.get("id") == launch.get("id")), None)
                    if it is not None:
                        it["status"] = "waiting"
                        it.pop("started", None)
                        it["note"] = str(res.get("output") or "")[-300:]
                        queue_save(q)
                return queue_pub()
            with _QLOCK:
                q = queue_load()
                it = next((i for i in q["items"] if i.get("id") == launch.get("id")), None)
                if it is not None:
                    if res.get("ok"):
                        it["rel"] = res.get("rel") or ""
                        it["run"] = res.get("run") or ""
                        it["pid"] = res.get("pid")
                        it["started"] = time.time()
                    else:
                        it["status"] = "failed"
                        it["note"] = str(res.get("output") or "启动失败")[-800:]
                        it["ended"] = time.time()
                    queue_save(q)
        finally:
            with _QLOCK:
                _QLAUNCHING = False

    return queue_pub()


def _start_cache_job(launch: dict, res: dict) -> None:
    """把一条刚判成「缺缓存」的队列任务切到 caching，并起第一个缓存 pass。"""
    body = launch.get("body") or {}
    params = body.get("params") if isinstance(body.get("params"), dict) else body
    passes = res.get("cache_passes") or []
    if not passes:
        with _QLOCK:
            q = queue_load()
            it = next((i for i in q["items"] if i.get("id") == launch.get("id")), None)
            if it is not None:
                it["status"] = "failed"
                it["note"] = "缓存缺失但不知道要编哪一个"
                it["ended"] = time.time()
                queue_save(q)
        return
    job = {
        "passes": passes,
        "dir": str(res.get("dir") or ""),
        "cfg": str(res.get("cache_config") or ""),
        "dataset": str((params or {}).get("dataset") or ""),
        "gpu": (params or {}).get("gpu", 0),
    }
    qid = str(launch.get("id"))
    # 先登记再起进程：cache_busy 靠 _CACHE_JOBS 去重，反过来会留一个「进程已经在
    # 跑、表里却还没有它」的窗口，第二次点火正好能钻进去。
    _CACHE_JOBS[qid] = job
    err = start_cache_pass(job, 0)
    with _QLOCK:
        q = queue_load()
        it = next((i for i in q["items"] if i.get("id") == launch.get("id")), None)
        if it is not None:
            if err:
                it["status"] = "failed"
                it["note"] = err
                it["ended"] = time.time()
            else:
                it["status"] = "caching"
                it["rel"] = res.get("rel") or ""
                it["run"] = res.get("run") or ""
                it["dir"] = res.get("dir") or ""
                it["started"] = time.time()
                it["note"] = f"缓存 1/{len(passes)}：正在编{passes[0]['label']}"
            queue_save(q)
    if err:
        _CACHE_JOBS.pop(str(launch.get("id")), None)
        return
    print(f"[queue] {launch.get('id')} 缺缓存，先建：{'、'.join(p['label'] for p in passes)}",
          flush=True)


def relaunch_after_cache(it: dict) -> None:
    """缓存建好后接着点火。start_run 要几秒，所以放在锁外。"""
    global _QLAUNCHING
    _QLAUNCHING = True
    try:
        res = start_run(it.get("body") or {}, from_queue=True, reuse=Path(str(it.get("dir") or "")))
        with _QLOCK:
            q = queue_load()
            cur = next((i for i in q["items"] if i.get("id") == it.get("id")), None)
            if cur is not None:
                if res.get("ok"):
                    cur.update({
                        "status": "running",
                        "rel": res.get("rel") or cur.get("rel") or "",
                        "run": res.get("run") or "",
                        "pid": res.get("pid"),
                        "started": time.time(),
                        "note": "缓存建好了，训练已开始",
                    })
                else:
                    cur["status"] = "failed"
                    cur["note"] = str(res.get("output") or "启动失败")[-800:]
                    cur["ended"] = time.time()
                queue_save(q)
    finally:
        with _QLOCK:
            _QLAUNCHING = False


# 后台推进队列的节拍。队列的意义是「一次排好几条、人去干别的」，所以不能
# 靠页面轮询来驱动 —— 原来只有 /api/run / /api/queue / 加队列这三个请求会
# 顺手 tick，浏览器一关（或者只开着历史页）队列就停在下一条 waiting 上，
# 隔夜连排根本接不上。这里用常驻 daemon 线程自己推。
QUEUE_TICK_INTERVAL = 5.0


def queue_loop() -> None:
    """常驻线程：每 5 秒推一次队列。

    和 HTTP 侧的 tick 并存是安全的：状态读写都在 _QLOCK 里，点火判断还有
    _QLAUNCHING 兜底，两个 tick 撞上只会有一个真的去 start_run。
    """
    try:
        queue_recover()
    except Exception:
        log_server_error("queue_recover", traceback.format_exc(limit=8))
    while True:
        time.sleep(QUEUE_TICK_INTERVAL)
        try:
            queue_tick()
        except Exception:
            log_server_error("queue_loop", traceback.format_exc(limit=8))


# ---- 细粒度进度：采样、文本编码、底模载入 ---------------------------------------
#
# 训练器把 tqdm 画在 stderr 上，用 \r 原地刷新。这些刷新落进文件以后被粘成
# 一整行（实测一次 30 步采样就一行、几 KB，`grep -c $'\r'` 是 0），所以没法
# 按行读——只能在这条巨行里按 tqdm 自己的分段格式找**最后一段**，那就是此刻
# 真正跑到哪儿了：
#     batch 1/1:  47%|████▋  | 14/30 [00:39<00:45,  2.86s/step, sigma=0.861]
#     text encode:  25%|██▌  | 8/32 [00:00<00:02,  9.70layer/s, 1 packs, 182 tokens]
# 面板拿它画「采样到第几步 / 编码到第几层」，再用日志文件的修改时间判断是不是卡了。
PROGRESS_TAIL = 131072

_TQDM_SEG = re.compile(
    r"(?P<desc>[^\r\n|\[\]]{1,40}?):\s*(?P<pct>\d{1,3})%\|[^|]*\|\s*"
    r"(?P<done>\d+)/(?P<total>\d+)\s*\[\s*(?P<elapsed>[0-9:]+)\s*<(?P<remain>[0-9:?]+)"
    r"(?P<rest>[^\]]*)\]"
)
_SAMPLING_START = re.compile(
    r"\[inference\.pipeline\]\s*\[INFO\]\s*sampling\s+(\d+)\s+image\(s\)\s+in\s+(\d+)\s+batch\(es\)"
    r"[^\r\n]*?\[steps=(\d+)"
)
_LOADING = re.compile(r"\[model\.io\.load\]\s*\[INFO\]\s*loading\s+(\S+)")
_LOADED = re.compile(r"\[model\.io\.load\]\s*\[INFO\]\s*(\S+)\s+loaded\b")
_MONITOR_STEP = re.compile(r"\[training\.callbacks\.monitor\]\s*\[INFO\]\s*step\s+(\d+)")
_RATE_STEP = re.compile(r"([\d.]+)\s*s/step")
_RATE_LAYER = re.compile(r"([\d.]+)\s*layer/s")
_RATE_IMG = re.compile(r"([\d.]+)\s*s/img|([\d.]+)\s*img/s")
_SIGMA = re.compile(r"sigma=([\d.]+)")
_PACKS = re.compile(r"(\d+)\s*packs?")
_TOKENS = re.compile(r"(\d+)\s*tokens?")

# 每个阶段「一个单位大概几秒」，用来判断多久没动静才算卡。取不到速率时用它。
_PHASE_PER = {"sample": 3.0, "encode": 1.0, "decode": 2.0, "load": 30.0, "train": 5.0}


def _tqdm_secs(text: str) -> float:
    """把 tqdm 的 `01:22` / `1:02:03` / `?` 换算成秒。"""
    bits = [b for b in text.strip().split(":") if b != ""]
    if not bits or any(not b.replace(".", "", 1).isdigit() for b in bits):
        return float("nan")
    secs = 0.0
    for b in bits:
        secs = secs * 60.0 + float(b)
    return secs


def _seg_info(seg: re.Match | None, unit: str) -> dict:
    """把一段 tqdm 折成前端要的字段。没有段就全给空值。"""
    info = {"desc": "", "kind": "", "done": 0, "total": 0, "pct": 0.0,
            "rate": "", "per": 0.0, "eta_s": None, "extra": ""}
    if seg is None:
        return info
    desc = seg.group("desc").strip()
    info["desc"] = desc
    try:
        info["done"] = int(seg.group("done"))
        info["total"] = int(seg.group("total"))
        info["pct"] = float(seg.group("pct"))
    except (TypeError, ValueError):
        pass
    rest = seg.group("rest") or ""
    eta = _tqdm_secs(seg.group("remain"))
    if eta == eta:                      # 不是 NaN
        info["eta_s"] = round(eta, 1)
    if desc.startswith("text encode"):
        info["kind"] = "encode"
    elif desc.startswith("decode"):
        info["kind"] = "decode"
    elif desc.startswith("batch"):
        info["kind"] = "sample"
    elif desc.startswith("train"):
        info["kind"] = "train"
    m = _RATE_STEP.search(rest)
    if m:
        info["per"] = float(m.group(1))
        info["rate"] = f"{info['per']:.2f} 秒/{unit}"
    else:
        m = _RATE_LAYER.search(rest)
        if m:
            info["per"] = 1.0 / max(float(m.group(1)), 1e-6)
            info["rate"] = f"{float(m.group(1)):.1f} 层/秒"
        else:
            m = _RATE_IMG.search(rest)
            if m:
                info["per"] = float(m.group(1)) if m.group(1) else 1.0 / max(float(m.group(2)), 1e-6)
                info["rate"] = f"{info['per']:.2f} 秒/张"
    bits = []
    ms = _SIGMA.search(rest)
    # 最后一步的 sigma 落在 0，写出来只是噪声
    if ms and float(ms.group(1)) > 0:
        bits.append("sigma=" + ms.group(1))
    mp = _PACKS.search(rest)
    mt = _TOKENS.search(rest)
    if mp:
        bits.append(mp.group(1) + " 段")
    if mt:
        bits.append(mt.group(1) + " token")
    info["extra"] = " · ".join(bits)
    return info


UNIT_OF = {"sample": "步", "encode": "层", "decode": "张", "train": "步", "load": "个组件"}
TITLE_OF = {"sample": "采样出图", "encode": "文本编码", "decode": "VAE 解码",
            "train": "训练中", "load": "载入底模", "idle": "没有在跑"}


def sample_progress(run_dir: Path) -> dict:
    """此刻在干什么、跑到第几单位、多久没动静。

    判定「是不是在采样」只能靠位置：训练循环每 8 步打一行 monitor，采样回调
    在跑的那一分多钟里一行 monitor 都不会打。所以「最后一次 sampling 开始」比
    「最后一行 monitor」更靠后，就等于人正卡在采样里 —— 这正是要看的那段。
    其余时间算训练中，另带一段「最近一段进度」当副标题。
    """
    console = LOGS / f"{run_dir.name}.console.log"
    f = console if console.is_file() else (run_dir / "log.txt")
    idle = {
        "phase": "idle", "title": TITLE_OF["idle"], "unit": "",
        "done": 0, "total": 0, "pct": 0.0, "rate": "", "per": 0.0, "eta_s": None,
        "extra": "", "detail": "", "stalled_s": 0.0, "level": "ok", "log_size": 0,
        "batches": None, "in_sample": False, "last": _seg_info(None, "步"),
    }
    try:
        size = f.stat().st_size
        mtime = f.stat().st_mtime
        text = _ANSI.sub("", _tail_text(f, PROGRESS_TAIL))
    except OSError:
        return idle

    now = time.time()
    stalled = max(0.0, now - mtime)
    segs = list(_TQDM_SEG.finditer(text))
    starts = list(_SAMPLING_START.finditer(text))
    steps = list(_MONITOR_STEP.finditer(text))
    loads = list(_LOADING.finditer(text))
    loaded = list(_LOADED.finditer(text))

    seg = segs[-1] if segs else None
    at_seg = seg.start() if seg else -1
    at_step = steps[-1].start() if steps else -1
    at_sampling = starts[-1].start() if starts else -1

    in_sample = at_sampling > at_step and at_seg > at_sampling
    loading = bool(loads) and (not loaded or loads[-1].start() > loaded[-1].start())

    if in_sample:
        kind = _seg_info(seg, "步")["kind"] or "sample"
        phase = kind if kind in TITLE_OF else "sample"
        info = _seg_info(seg, UNIT_OF.get(phase, "步"))
    else:
        info = _seg_info(seg, "步")
        phase = "load" if loading else "train"

    unit = UNIT_OF.get(phase, "步")
    detail = ""
    if phase == "load":
        detail = loads[-1].group(1) if loads else "底模"

    per = info["per"] or _PHASE_PER.get(phase, 3.0)
    tol_slow = max(8.0, per * 4.0)
    tol_stuck = max(25.0, per * 12.0)
    level = "ok"
    if stalled > tol_slow:
        level = "slow"
    if stalled > tol_stuck:
        level = "stuck"

    batches = None
    if in_sample and starts:
        k = re.match(r"batch\s+(\d+)/(\d+)", info["desc"] or "")
        if k:
            batches = {"done": int(k.group(1)), "total": int(k.group(2))}
        else:
            try:
                batches = {"done": 0, "total": int(starts[-1].group(2))}
            except (TypeError, ValueError):
                batches = None

    out = dict(idle)
    out.update({
        "phase": phase,
        "title": TITLE_OF.get(phase, phase),
        "unit": unit,
        "done": info["done"] if in_sample else 0,
        "total": info["total"] if in_sample else 0,
        "pct": info["pct"] if in_sample else 0.0,
        "rate": info["rate"],
        "per": round(per, 2),
        "eta_s": info["eta_s"],
        "extra": info["extra"],
        "detail": detail,
        "stalled_s": round(stalled, 1),
        "level": level,
        "log_size": size,
        "batches": batches,
        "in_sample": bool(in_sample),
        "last": info,
    })
    # 采样刚开始、进度条还没刷出来：用 sampling 入口那句里的 steps 兜底，
    # 否则卡片停在 0/0，看着像没开始。
    if in_sample and not out["total"] and starts:
        try:
            out["total"] = int(starts[-1].group(3))
        except (TypeError, ValueError):
            pass
    return out


def _effective_sources(diff: list[dict]) -> dict:
    """`effective` 的来源旁路：`{KNOB: {from, origin}}`（不嵌进值里，否则没法逐键比）。"""
    out: dict = {}
    for item in diff or []:
        knob = str(item.get("knob") or "")
        if not knob:
            continue
        out[knob] = {"from": item.get("source") or "", "origin": item.get("origin") or ""}
    return out


_EXC_HINTS = ("traceback", "cachemiss", "runtimeerror", "valueerror", "keyerror",
              "oserror", "typeerror", "attributeerror", "importerror", "assertionerror",
              "cuda error", "out of memory", "outofmemory", "nonfinite")


# 这些话不是异常：Python 的 UserWarning / DeprecationWarning 也会带一段栈，
# 里面还有源码行（`super(AnySchedule, self).step()`）。以前把它们当异常抓，
# 训练跑得好好的，横幅却一片红。
_WARN_HINT = ("warning", "deprecat", "futurewarning")
# 「像异常的一行」：Traceback 头，或 `xxxError: ...` 这种带冒号的异常行。
_EXC_LINE = re.compile(r"(Traceback \(most recent call last\)|^\s*[A-Za-z_.]*(?:Error|Exception)\b)")


def _exception_block(lines: list[str], limit: int = 8) -> list[str]:
    """从「控制台里有、log.txt 里没有」的行里，捞出一段能读的异常现场。

    只给一行没用：`CacheMiss` 真正有用的信息在它后面（`Key knobs that differ` /
    `TARGET_AREA: 589824 vs 1048576` / `Rebuild with ...`）。所以从最后一条异常行
    开始，往下带最多 `limit` 行，前端按多行显示。
    """
    idx = -1
    for i in range(len(lines) - 1, -1, -1):
        low = lines[i].lower()
        if any(h in low for h in _EXC_HINTS) and not any(w in low for w in _WARN_HINT):
            idx = i
            break
    if idx < 0:
        return []
    block: list[str] = []
    for ln in lines[idx: idx + limit]:
        text = ln.rstrip()
        if text.strip():
            block.append(text)
    return block


_STATIC_ASSET_RE = re.compile(r'(?P<attr>src|href)="/static/(?P<rel>[^"?#]+\.(?:js|css))"')


def _index_html_bytes() -> bytes:
    """给 index.html 里的本地 JS/CSS 自动挂上 ?v=<mtime>，更新前端后不用手动 Ctrl+F5。"""
    html = (STATIC / "index.html").read_text(encoding="utf-8")

    def _stamp(m: re.Match) -> str:
        rel = m.group("rel")
        try:
            target = safe_join(STATIC, rel)
            ver = int(target.stat().st_mtime)
        except (ValueError, OSError):
            return m.group(0)
        return f'{m.group("attr")}="/static/{rel}?v={ver}"'

    return _STATIC_ASSET_RE.sub(_stamp, html).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "DanluPanel/1.0"
    protocol_version = "HTTP/1.1"

    # -- 输出 -------------------------------------------------------------

    def _send(self, status: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # 客户端先断（刷新、跳页、关标签）不是服务端错误，静默丢弃这个连接
            self.close_connection = True

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, jsonify(obj), "application/json; charset=utf-8")

    def _file(self, path: Path) -> None:
        if not path.is_file():
            self._json({"error": "not found", "path": str(path)}, 404)
            return
        suffix = path.suffix.lower()
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".avif": "image/avif",
            ".svg": "image/svg+xml",
            ".json": "application/json; charset=utf-8",
        }.get(suffix, "application/octet-stream")
        # 背景图每次开页都要读，而且文件名带内容哈希 —— 可以放心长缓存，
        # 换图自然换 URL，不存在拿旧图的问题。
        cache = "public, max-age=31536000, immutable" if LOOK_DIR in path.parents else "no-store"
        self._send(200, path.read_bytes(), ctype, cache)

    def log_message(self, fmt, *args):  # 静音：训练日志已经够吵
        pass

    def request_path(self) -> str:
        """请求行按字节还原成 UTF-8。

        `http.server` 用 latin-1 解请求行，所以 `?path=<drive>:/模型/…` 进到这里时是
        `<drive>:/ä¸¹ç…`：路径探测、数据集、权重目录全都带中文，不还原就等于所有中文路径失效。
        """
        raw = self.path or "/"
        try:
            return raw.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return raw

    def api_look_bg(self, body: dict) -> dict:
        """收背景图（base64）或清空。虚化/压暗不在服务端，前端 localStorage 管。

        走 JSON 而不是 multipart：面板本来就只吃 JSON，多写一个解析器只为传一张图
        不划算；12 MB 上限下 base64 膨胀到 16 MB 也只是慢一瞬。
        """
        if body.get("clear"):
            return {"ok": True, **look_clear()}
        raw_text = str(body.get("data") or "")
        if raw_text.startswith("data:"):
            raw_text = raw_text.split(",", 1)[-1]
        if not raw_text:
            return {"ok": False, "error": "没收到图片数据"}
        try:
            raw = base64.b64decode(raw_text, validate=False)
        except (ValueError, TypeError):
            return {"ok": False, "error": "图片数据不是合法 base64"}
        if not raw:
            return {"ok": False, "error": "图片是空的"}
        if len(raw) > LOOK_MAX:
            return {"ok": False, "error": f"图片 {len(raw) / 1048576:.1f} MB，超过 12 MB 上限"}
        ext = look_ext(raw, str(body.get("name") or ""))
        if not ext:
            return {"ok": False, "error": "只认 png / jpg / webp / gif / avif"}
        try:
            state = look_store(raw, str(body.get("name") or ""), ext)
        except OSError as e:
            return {"ok": False, "error": f"存不下：{e}"}
        return {"ok": True, **state}

    # -- 路由 -------------------------------------------------------------

    def do_GET(self):  # noqa: N802
        try:
            url = urlparse(self.request_path())
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            path = url.path

            if path in ("/", "/index.html", "/params", "/params.html", "/monitor",
                        "/monitor.html", "/history", "/history.html",
                        "/outputs", "/outputs.html", "/updates", "/updates.html"):
                # 五视图共用一个 SPA 外壳：路由在前端做（pathname -> hash），
                # query 原样透传（?rel=… 之类的旧书签也还能用）。
                self._send(200, _index_html_bytes(), "text/html; charset=utf-8", "no-store")
            elif path.startswith("/static/"):
                # 必须过 safe_join：直接拼 STATIC / ".." 会把整个 server.py
                # 发出去（实测 /static/../server.py 返回 200 + 源码）。
                try:
                    self._file(safe_join(STATIC, unquote(path[len("/static/"):])))
                except ValueError:
                    self._json({"error": "not found", "path": path}, 404)
            elif path == "/api/ping":
                self._json({
                    "app": "danlu-panel",
                    "repo": str(REPO),
                    "pid": os.getpid(),
                    "port": self.server.server_address[1],
                })
            elif path == "/api/bootstrap":
                self._json(self.api_bootstrap())
            elif path == "/api/look/bg":
                self._json(look_state())
            elif path == "/api/queue":
                self._json(self.api_queue())
            elif path == "/api/updates":
                want_check = str(q.get("check", "")).lower() in ("1", "true", "yes")
                self._json(panel_updater.status(REPO, check_remote=want_check))
            elif path == "/api/run":
                self._json(self.api_run(q.get("rel", ""), to_int(q.get("after", "0"))))
                # 响应已经发出去了，再推进队列；这里慢几秒不影响页面
                try:
                    queue_tick()
                except Exception:
                    traceback.print_exc()
            elif path == "/api/samples":
                self._json(self.api_samples(q.get("rel", "")))
            elif path == "/api/progress":
                self._json(sample_progress(self._run_dir(q.get("rel", ""))))
            elif path == "/api/log":
                self._json(self.api_log(q.get("rel", ""), to_int(q.get("off", "0"))))
            elif path == "/api/img":
                self._file(self.api_img(q.get("rel", ""), q.get("p", "")))
            elif path == "/api/slider/scenes":
                self._json(self.api_slider_load(q.get("scene", ""), q.get("work", "")))
            elif path == "/api/slider/images":
                self._json(self.api_slider_images(
                    q.get("dir", ""), q.get("scene", ""), q.get("work", ""),
                ))
            elif path == "/api/slider/image":
                self._file(panel_slider_editor.image_path(q.get("path", "")))
            elif path == "/api/gpu":
                self._json({"gpu": gpu_stats()})
            elif path == "/api/schema":
                try:
                    self._json(self.api_schema(q))
                except ValueError as exc:
                    self._json({"ok": False, "stage": "schema", "output": str(exc)}, 400)
            elif path == "/api/weights/probe":
                # 探测永远 200：结论（含 problems[]）就是响应体，前端拿它画红字
                self._json(self.api_weights_probe(q.get("path", "")))
            elif path == "/api/outputs":
                self._json(self.api_outputs(q.get("dir", "")))
            elif path == "/api/probe":
                self._json(self.api_probe(
                    q.get("weights", ""), q.get("dataset", ""), q.get("val", ""),
                    q.get("te", ""), q.get("vae", ""),
                ))
            elif path == "/api/model/status":
                self._json(MODEL_FETCH.status())
            elif path == "/api/history":
                self._json(self.api_history())
            elif path == "/api/history-run":
                self._json(self.api_history_run(q.get("rel", "")))
            else:
                self._json({"ok": False, "error": "unknown route", "path": path}, 404)
        except (ValueError, OSError) as e:
            # run 被删、rel 越界、路径不存在都算「这条数据不在了」，不是服务端故障
            self._json({"ok": False, "error": str(e) or "找不到这条记录"}, 200)
        except Exception:
            detail = traceback.format_exc(limit=8)
            log_server_error(f"GET {self.path}", detail)
            self._json({"ok": False, "error": "server error", "detail": detail}, 500)

    def do_POST(self):  # noqa: N802
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) or b"{}"
            try:
                body = json.loads(raw)
            except json.JSONDecodeError as e:
                self._json({"ok": False, "error": f"请求体不是合法 JSON：{e}"}, 400)
                return
            if not isinstance(body, dict):
                self._json({"ok": False, "error": "请求体要是一个 JSON 对象"}, 400)
                return
            url = urlparse(self.request_path())
            payload = body.get("params") if isinstance(body.get("params"), dict) else body
            if url.path == "/api/train":
                # train 收完整 body：params=完整表单，changes=显式改动（行号/diff 与
                # 「改了才写」都以 changes 为准，避免 schema 默认盖掉层默认）
                self._json(self.api_train(body))
            elif url.path == "/api/preview":
                self._json(self.api_preview(body))
            elif url.path == "/api/slider/scenes":
                self._json(self.api_slider_save(body))
            elif url.path == "/api/slider/parse_pairs":
                self._json(self.api_slider_parse_pairs(body))
            elif url.path == "/api/outputs/copy":
                self._json(self.api_outputs_copy(body))
            elif url.path == "/api/outputs/reveal":
                self._json(self.api_outputs_reveal(body))
            elif url.path == "/api/stop":
                self._json(self.api_stop(body.get("rel", "")))
            elif url.path == "/api/model/download":
                self._json(MODEL_FETCH.command(str(body.get("action") or "start")))
            elif url.path == "/api/pick":
                self._json(self.api_pick(payload))
            elif url.path == "/api/queue/add":
                self._json(self.api_queue_add(body))
            elif url.path == "/api/queue/remove":
                self._json(self.api_queue_remove(str(payload.get("id") or "")))
            elif url.path == "/api/queue/move":
                self._json(self.api_queue_move(
                    str(payload.get("id") or ""), int(payload.get("delta") or 1)
                ))
            elif url.path == "/api/queue/clear":
                self._json(self.api_queue_clear())
            elif url.path == "/api/look/bg":
                self._json(self.api_look_bg(body))
            elif url.path == "/api/updates/apply":
                if any_training_alive():
                    self._json({
                        "ok": False,
                        "stage": "busy",
                        "message": "当前有训练任务正在运行，请先等它结束或停止后再拉取更新。",
                    })
                else:
                    self._json(panel_updater.apply(REPO, force_local=bool(body.get("force"))))
            else:
                self._json({"ok": False, "error": "unknown route", "path": url.path}, 404)
        except ApiError as exc:
            self._json(exc.payload, exc.status)
        except Exception:
            detail = traceback.format_exc(limit=8)
            log_server_error(f"POST {self.path}", detail)
            self._json({"ok": False, "error": "server error", "detail": detail}, 500)

    # -- 实现 -------------------------------------------------------------

    def api_bootstrap(self) -> dict:
        runs = []
        for d in find_run_dirs():
            cfg = read_json(d / "config.json", {}) or {}
            act = run_activity(d)
            steps = cfg.get("STEPS") or 0
            rows, row_count = read_metrics(d)
            runs.append({
                "rel": run_rel(d),
                "name": cfg.get("RUN_NAME") or d.name,
                "mtime": d.stat().st_mtime,
                "steps": steps,
                "done": rows[-1]["step"] if rows else 0,
                "rows": row_count,
                "algo": cfg.get("ALGO", ""),
                "dim": cfg.get("DIM", ""),
                "lr": cfg.get("LR", 0),
                "precision": cfg.get("PRECISION", ""),
                "samples": bool(cfg.get("SAMPLE_EVERY")),
                "active": act["active"],
            })
        env = {
            "repo": str(REPO),
            "vram_mb": gpu_vram_mb(),
            "ram_gb": total_ram_gb(),
            "pinned_default": pinned_default(),
            "python": PYTHON.is_file(),
            "kogine": KOGINE_CLI.is_file(),
            "train_script": TRAIN_SCRIPT.is_file(),
            "default_weights": str(DEFAULT_WEIGHTS),
            "default_dataset": str(best_dataset()),
            "models_root": str(DEFAULT_WEIGHTS.parent),
            "datasets_root": str(DEFAULT_DATASET.parent),
        }
        return {"runs": runs, "env": env, "host": os.environ.get("COMPUTERNAME", ""),
                "pick": pick_available(), "queue": queue_pub()}

    def _run_dir(self, rel: str) -> Path:
        rel = (rel or "").strip()
        if rel.startswith("abs:"):
            target = abs_run_dir(rel[4:])
        else:
            target = safe_join(RUNS, rel)
        if not target.is_dir():
            raise FileNotFoundError(f"找不到这条训练记录：{rel or '（空）'}")
        return target

    def api_run(self, rel: str, after: int = 0) -> dict:
        d = self._run_dir(rel)
        cfg = read_json(d / "config.json", {}) or {}
        keep = (
            "RUN_NAME", "STEPS", "LR", "ALGO", "DIM", "PRESET", "PRECISION",
            "BASE_PRECISION", "MEMORY_PROFILE", "SAMPLE_EVERY", "SAMPLE_PROMPTS",
            "SAVE_EVERY", "TARGET_AREA", "MAX_TOKENS", "DATASETS", "WEIGHTS",
            "OUTPUT_DIR", "SCHEDULE", "SEED", "LATENT_CACHE", "TEXT_CACHE",
            "EXPORT_FORMATS", "VARIANT", "ALPHA", "ALGO_KWARGS", "BATCHING",
            "BATCH_SIZE", "MAX_SAMPLES", "GRAD_ACC", "LOSS", "TIMESTEP", "WEIGHTING",
            "OPTIMIZER", "RESOLUTION_MODE", "CROP", "FLIP", "TEXT_DROP",
            "CAPTION_VARIANTS", "TRAIN_TEXT_REFINER", "LOG_EVERY", "METRICS_EVERY",
            "DEVICE",
        )
        thin = {k: cfg.get(k) for k in keep if k in cfg}
        if "STEPS" not in thin:
            # 命令行起的 run 没有 config.json，至少把 log.txt 首行里的算法/精度/步数补上，
            # 否则监控页连「跑多少步」都显示不出来。
            for k, v in log_meta(d).items():
                if k in keep and k not in thin:
                    thin[k] = v
        if after < 0:
            after = 0
        rows, total = read_metrics(d, after)
        act = run_activity(d)
        proc = _PROCS.get(rel)
        act["exit_code"] = proc.returncode if (proc and proc.poll() is not None) else None
        act["stopped"] = rel in _STOPPED
        return {
            "rel": rel,
            "config": thin,
            "metrics": rows,
            "total": total,
            "from": after,
            "activity": act,
            "failure": failure_hint(d) if not act["active"] else "",
            "samples": scan_samples(d),
            "dataset_info": run_dataset_info(d, cfg),
        }

    def api_samples(self, rel: str) -> dict:
        return scan_samples(self._run_dir(rel))

    def api_log(self, rel: str, off: int) -> dict:
        d = self._run_dir(rel)
        console = LOGS / f"{d.name}.console.log"
        f = d / "log.txt"
        if not f.is_file():
            # 训练器还没写 log.txt（进程在导入/加载阶段就退出了）：退回控制台日志，
            # 否则监控页只能干瞪眼，看不到 MEMORY_PROFILE 那句真正的报错。
            if not console.is_file():
                return {"text": "", "offset": 0, "alert": ""}
            f = console
        try:
            size = f.stat().st_size
        except OSError:
            return {"text": "", "offset": 0, "alert": ""}
        # off < 0 会让 chunk 从尾巴上切，前端还当成新日志拼上去。
        if off < 0 or off > size:
            off = 0
        # 只读增量。以前是 read_bytes() 读全文件再切片，一步一行跑两千步后
        # log.txt 十几 MB，监控页每秒读一遍就把 CPU 吃满了。
        try:
            with f.open("rb") as fh:
                fh.seek(off)
                chunk = fh.read()
        except OSError:
            return {"text": "", "offset": off, "alert": ""}
        out = {"text": _ANSI.sub("", chunk.decode("utf-8", "replace")), "offset": size, "alert": ""}
        # log.txt 是 loguru 的文件 sink，规划器直接写 stderr 的那几句不会进去。
        # 把控制台里多出来的行挑最后一行带出去，前端用红色横幅显示。
        if console.is_file() and f.name == "log.txt":
            try:
                # 两份都只读尾巴：告警只取最后一条，没必要整份读。
                tail_plain = _ANSI.sub("", _tail_text(console, 262144))
                # kogine 正常收尾时会往控制台补打脚本返回值，那几行天生不在 log.txt 里，
                # 但它恰恰是「训练成功」的标志，不能拿去当报错横幅。
                if "Script executed successfully" in tail_plain[-800:]:
                    return out
                # 行集合做精确比对。原来是 `ln not in body` 在整个文件里做子串
                # 搜索，行数乘长度，十万行时单次请求就卡住了。
                body_lines = {
                    s.strip()
                    for s in _ANSI.sub("", _tail_text(f, 262144)).splitlines()
                    if s.strip()
                }
                extra = [
                    ln.strip()
                    for ln in tail_plain.splitlines()
                    if ln.strip()
                    and ln.strip() not in body_lines
                    and not ln.startswith(("[W1", "Return value:", "Script executed"))
                    and "[INFO]" not in ln
                    and "[DEBUG]" not in ln
                    and "INFO:" not in ln
                    and "DEBUG:" not in ln
                    and not any(h in ln for h in _PROGRESS_HINTS)
                ]
                if extra:
                    block = _exception_block(extra)
                    if block:
                        # 多行：异常行 + 它后面那几行关键上下文（差在哪个旋钮、怎么重建）。
                        out["alert"] = "\n".join(block)
                    else:
                        low = [ln.lower() for ln in extra]
                        hits = [ln for ln, s in zip(extra, low) if any(h in s for h in _ALERT_HINTS)]
                        # 有像报错的行就带它；都没有时只剩规划器那类不带 error 字样的拒绝语，
                        # 退回最后一行。
                        errs = [ln for ln in extra if _EXC_LINE.search(ln)]
                        # 都没有时只有「真像异常的最后一行」才值得占用横幅；
                        # 否则训练正常也会因为最后一行是段代码/进度条而飘红。
                        last = (hits or errs or [""])[-1]
                        out["alert"] = last if _EXC_LINE.search(last or "") else ""
            except OSError:
                pass
        return out

    def api_img(self, rel: str, p: str) -> Path:
        d = self._run_dir(rel)
        return safe_join(d, p)

    def api_history(self) -> dict:
        """历史列表：每个 run 只读尾部指标，保证几百次训练也不卡。"""
        items = []
        for d in find_run_dirs():
            cfg = read_json(d / "config.json", {}) or {}
            tail = tail_jsonl(d / "metrics.jsonl", 1)
            last = tail[-1] if tail else {}
            act = run_activity(d)
            groups = 0
            root = d / "samples"
            if root.is_dir():
                groups = sum(1 for _ in root.glob("step_*"))
            total = cfg_int(cfg, "STEPS", 0)
            step = int(last.get("step", 0) or 0)
            items.append(
                {
                    "rel": run_rel(d),
                    "name": d.name,
                    "mtime": d.stat().st_mtime,
                    "step": step,
                    "total": total,
                    "algo": cfg_str(cfg, "ALGO", ""),
                    "dim": cfg_int(cfg, "DIM", 0),
                    "precision": cfg_str(cfg, "PRECISION", ""),
                    "lr": cfg_num(cfg, "LR", 0.0),
                    "loss": last.get("loss"),
                    "samples": groups,
                    "active": act["active"],
                    "done": bool(total) and step >= total,
                }
            )
        return {"runs": items}

    def api_history_run(self, rel: str) -> dict:
        """单个 run 的完整详情：原始快照 + 面板回填参数 + 抽稀曲线 + 采样 + 日志。"""
        if not rel:
            return {"error": "缺 rel"}
        try:
            d = self._run_dir(rel)
        except (FileNotFoundError, ValueError, OSError):
            return {"error": f"找不到 run：{rel}"}
        cfg = read_json(d / "config.json", {}) or {}
        rows = read_metrics(d)[0]
        pts = rows
        if len(pts) > 400:
            stride = len(pts) / 400.0
            pts = [pts[int(i * stride)] for i in range(400)]
        # 第 5 列是 Prodigy 一类优化器的自适应系数 d（真实步长 = lr * d）；
        # 普通优化器没有这一列，前端按 1 处理。
        series = [
            [
                r.get("step"),
                r.get("loss"),
                r.get("lr"),
                r.get("grad_norm"),
                r.get("opt_d"),
            ]
            for r in pts
        ]
        exports = []
        edir = d / "export"
        if edir.is_dir():
            exports = [
                {"name": f.name, "size": f.stat().st_size}
                for f in sorted(edir.glob("*.safetensors"))
            ]
        return {
            "rel": rel,
            "name": d.name,
            "config": cfg,
            "params": backfill.config_to_params(cfg, (d / "config.py").read_text(encoding="utf-8")
                                     if (d / "config.py").exists() else ""),
            "series": series,
            "count": len(rows),
            "first": rows[0] if rows else {},
            "last": rows[-1] if rows else {},
            "samples": scan_samples(d),
            "exports": exports,
            "log": tail_text(d / "log.txt", 120),
            "activity": run_activity(d),
        }

    def api_pick(self, body: dict) -> dict:
        """参数页的「浏览…」按钮：开系统对话框拿绝对路径。

        `root`：对话框从哪个目录开始（comfy 形态的底模给 `comfymodels/`）；当前值不在
        它下面时就以它为起点，目录不存在顺手建出来。
        """
        kind = "file" if str(body.get("kind", "dir")).lower() == "file" else "dir"
        initial = str(body.get("initial", ""))
        root = str(body.get("root") or "").strip()
        if root:
            base = Path(root)
            try:
                base.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            start = _start_dir(initial)
            inside = bool(start) and os.path.normcase(os.path.abspath(start)).startswith(
                os.path.normcase(os.path.abspath(str(base))) + os.sep
            )
            if not inside:
                initial = str(base)
        return pick_path(kind, str(body.get("title", "")), initial)

    def api_probe(self, weights: str, dataset: str, val: str = "",
                  te: str = "", vae: str = "") -> dict:
        w = probe_weights(Path(weights)) if weights else {"exists": False, "ready": False, "parts": {}}
        ds = count_dataset_images(Path(dataset)) if dataset else {"exists": False, "images": 0, "tagged": 0}
        vs = count_dataset_images(Path(val)) if val else {"exists": False, "images": 0, "tagged": 0}
        return {
            "weights": w,
            # 单文件模式才用得上：文本编码器与 VAE 各自是不是齐的
            "text_encoder": probe_file(Path(te)) if te else probe_file(Path("")),
            "vae_file": probe_file(Path(vae)) if vae else probe_file(Path("")),
            "dataset": ds,
            "val": vs,
            "weights_siblings": list_children(Path(weights).parent if weights else DEFAULT_WEIGHTS.parent),
            "dataset_siblings": list_children(Path(dataset).parent if dataset else DEFAULT_DATASET.parent),
        }

    # -- 滑块样本编辑器 -------------------------------------------------

    def api_slider_load(self, scene: str = "", work_dir: str = "") -> dict:
        """Load saved sample descriptions without needing an image directory."""
        try:
            scene_path = panel_slider_editor.scene_path_for(scene, work_dir or "datasets/slider")
            items = panel_slider_editor.load_saved_items(scene_path)
        except (ValueError, OSError) as exc:
            return {
                "ok": False,
                "error": str(exc) or "failed to load samples",
                "stage": "samples",
            }
        return {
            "ok": True,
            "items": items,
            "scene_path": panel_slider_editor.display_path(scene_path),
            "scene_exists": scene_path.is_file(),
        }

    def api_slider_parse_pairs(self, body: dict) -> dict:
        """Parse imported text pairs into sample rows for the editor."""
        try:
            report = panel_slider_editor.parse_text_pairs_report(
                str(body.get("text") or ""),
                str(body.get("filename") or ""),
                str(body.get("default_content") or ""),
            )
        except (ValueError, TypeError, OSError) as exc:
            return {"ok": False, "error": str(exc) or "failed to parse text pairs"}
        return {"ok": True, **report}

    def api_slider_images(self, folder: str, scene: str = "", work_dir: str = "") -> dict:
        """列出图片目录，并合并已有场景文件里的 content/positive/negative。"""
        try:
            images, total = panel_slider_editor.scan_images(folder)
        except (ValueError, OSError) as exc:
            return {"ok": False, "error": str(exc) or "failed to scan images", "stage": "images"}
        try:
            scene_path = panel_slider_editor.scene_path_for(scene, work_dir or "datasets/slider")
            items = panel_slider_editor.load_items(scene_path, images)
        except (ValueError, OSError) as exc:
            return {"ok": False, "error": str(exc) or "failed to load samples", "stage": "samples"}
        return {
            "ok": True,
            "dir": str(folder),
            "images": images,
            "items": items,
            "total": total,
            "truncated": total > len(images),
            "scene_path": panel_slider_editor.display_path(scene_path),
            "scene_exists": scene_path.is_file(),
        }

    def api_slider_save(self, body: dict) -> dict:
        """保存样本描述文件（content / positive / negative + image + landscape）。"""
        try:
            work_dir = str(body.get("work_dir") or "datasets/slider")
            scene_text = str(body.get("path") or "").strip()
            target = (
                panel_slider_editor.resolve_path(scene_text)
                if scene_text
                else panel_slider_editor.default_scene_path(work_dir)
            )
            result = panel_slider_editor.save_items(target, body.get("items"))
        except (ValueError, OSError) as exc:
            return {"ok": False, "error": str(exc) or "failed to save samples"}
        return {"ok": True, **result}

    # -- 参数 schema / 预览 / 输出 ---------------------------------------

    def api_schema(self, q: dict) -> dict:
        """`GET /api/schema?algo=&precision=&memory=&variant=`（DESIGN §2）。

        显存/内存**实测值在这里注入**：`recommended` 不进缓存（否则预热时没拿到显卡
        就永久冻成 null），也不进 `schema_hash`（显卡状态变了不该作废前端存档）。
        """
        env = {"vram_mb": gpu_vram_mb(), "ram_gb": total_ram_gb()}
        return panel_schema.build_schema(
            env=env,
            algo=(q.get("algo") or "lora").strip(),
            memory=(q.get("memory") or "").strip(),
            precision=(q.get("precision") or "bf16").strip(),
            variant=(q.get("variant") or "base").strip(),
        )

    def api_weights_probe(self, path: str) -> dict:
        """`GET /api/weights/probe?path=`：形态探测（与点火前拦截同一实现）。"""
        return panel_weights.probe(path)

    def api_outputs(self, dir_text: str = "") -> dict:
        """`GET /api/outputs`：所有 run 的导出清单 + 统一目录现状。"""
        return panel_outputs.list_exports(find_run_dirs(), unified=dir_text or "")

    def api_outputs_copy(self, body: dict) -> dict:
        """`POST /api/outputs/copy`：复制到统一目录（只复制文件，不改训练配置）。"""
        rels = body.get("rel") or body.get("rels") or []
        if isinstance(rels, str):
            rels = [rels]
        if not isinstance(rels, (list, tuple)) or not rels:
            raise ApiError("input", "没有选中任何文件（rel 是空数组）")
        paths: list[str] = []
        for raw in rels:
            text = str(raw or "").strip()
            if not text:
                continue
            candidate = Path(text)
            if not candidate.is_absolute():
                # 前端给的是 run 相对路径：钉在 RUNS 里，挡住 ../ 穿越
                try:
                    candidate = safe_join(RUNS, text)
                except ValueError:
                    raise ApiError("input", f"路径越界，只接受 runs/ 下的文件：{text}") from None
            paths.append(str(candidate))
        roots = [RUNS, *load_extra_roots()]
        return panel_outputs.copy_exports(
            paths, str(body.get("dir") or ""), roots=roots,
            export_dirs=panel_outputs.export_dirs(find_run_dirs()),
        )

    def api_outputs_reveal(self, body: dict) -> dict:
        """`POST /api/outputs/reveal`：在系统文件管理器里打开选中导出文件所在的文件夹。"""
        rels = body.get("rel") or body.get("rels") or []
        if isinstance(rels, str):
            rels = [rels]
        if not isinstance(rels, (list, tuple)) or not rels:
            raise ApiError("input", "没有选中任何文件（rel 是空数组）")
        plan = panel_outputs.reveal_targets(
            [str(r) for r in rels], export_dirs=panel_outputs.export_dirs(find_run_dirs())
        )
        opened = [t["dir"] for t in plan["targets"] if panel_outputs.reveal_path(Path(t["path"]))]
        if not opened:
            why = plan["skipped"][0]["reason"] if plan["skipped"] else "这个系统上没有可用的文件管理器"
            return {"ok": False, "error": why, "opened": [], "skipped": plan["skipped"]}
        return {"ok": True, "opened": opened, "skipped": plan["skipped"]}

    def api_preview(self, body: dict) -> dict:
        """`POST /api/preview`：`(schema_hash, changes)` 的纯函数（DESIGN §5 / I3）。

        返回 `config` / `diff` / `effective` 只依赖入参；`checks` 里依赖环境（磁盘、
        显存、权重探测）的条目由 `checks.py` 标 `pure: false`。
        """
        changes = body.get("changes")
        if changes is None:
            changes = body.get("params")
        if not isinstance(changes, dict):
            raise ApiError("input", "changes 必须是一个对象：{字段键: 值}")
        changes = dict(changes)
        current = panel_schema.build_schema()["schema_hash"]
        want = str(body.get("schema_hash") or "").strip()
        if want and want != current:
            raise ApiError(
                "schema",
                f"前端这份 schema 已经过期（{want} ≠ {current}）：刷新页面再改，"
                "否则你看到的默认值和生成出来的会对不上。",
            )

        slider = _is_slider_params(changes)
        name_key = "sliderRunName" if slider else "runName"
        tag = str(changes.get(name_key) or body.get("tag") or "preview")
        if slider:
            try:
                out_root = resolve_out_dir(str(changes.get("sliderOutDir") or "runs/slider"))
            except ValueError:
                out_root = DEFAULT_OUT
        else:
            out_root = DEFAULT_OUT
            _apply_rec_memory(changes, gpu_vram_mb())
        built = config_builder.build(changes, tag, out_root)

        panel_checks.set_vram_hint(gpu_vram_mb())
        checks = panel_checks.local_checks(changes, built["effective"])
        suppressed = config_builder.hidden_fields(changes)
        hidden = {item["field"] for item in suppressed}
        # 硬口径：checks 只对**可见**字段报（隐藏字段的错误整条挪进 suppressed）
        checks = [c for c in checks if not (c.get("field") and c["field"] in hidden)]

        deep = bool(body.get("deep", changes.get("deep")))
        if deep and not any(c["level"] == "error" for c in checks):
            checks = checks + panel_checks.deep_check(built["text"], timeout=CHECK_TIMEOUT)
        elif not deep and not any(c["level"] == "error" for c in checks):
            checks = checks + [{
                "level": "ok", "field": "", "pure": False,
                "text": "本地检查通过；点火时训练器还会再判一遍。",
                "fix": "",
            }]
        return {
            "ok": True,
            "schema_hash": current,
            "config": built["text"],
            "diff": built["diff"],
            "effective": built["effective"],
            "effective_sources": _effective_sources(built["diff"]),
            "checks": checks,
            "suppressed": suppressed,
            "stack": built["stack"],
            "unknown": built["unknown"],
            "deep": deep,
        }

    # -- 训练队列 ---------------------------------------------------------

    def api_queue(self) -> dict:
        return queue_tick()

    def _queue_push(self, body: dict, status: str = "waiting") -> dict | None:
        """往队列尾部放一条。满员返回 None，调用方自己决定怎么报。

        `status` 由调用方给：`api_train` 进来的那条马上要起缓存 pass，直接写成
        caching —— 中间留一个 waiting 的窗口，queue_tick 就会把它当成「轮到它了」
        再点一次火。
        """
        with _QLOCK:
            q = queue_load()
            live = [i for i in q["items"] if i.get("status") in ("waiting", "running", "caching")]
            if len(live) >= QUEUE_MAX:
                return None
            q["seq"] = int(q.get("seq") or 0) + 1
            item = {
                "id": f"q{q['seq']}",
                "added": time.time(),
                "status": status,
                "label": queue_label(body),
                "body": body,
            }
            q["items"].append(item)
            queue_save(q)
        return item

    def api_queue_add(self, body: dict) -> dict:
        params = body.get("params") if isinstance(body.get("params"), dict) else body
        keys = ("weights",) if _is_slider_params(params) else ("weights", "dataset")
        for key in keys:
            if not params.get(key):
                return {"ok": False, "output": f"缺少 {key}，这一条排不进去"}
        item = self._queue_push(body)
        if item is None:
            return {"ok": False, "output": f"队列最多排 {QUEUE_MAX} 条，先清一清"}
        return {"ok": True, "id": item["id"], "queue": queue_tick()}

    def api_queue_remove(self, qid: str) -> dict:
        with _QLOCK:
            q = queue_load()
            target = next((i for i in q["items"] if i.get("id") == qid), None)
            if target is None:
                return {"ok": False, "output": "队列里没有这一条"}
            if target.get("status") in ("running", "caching"):
                return {"ok": False, "output": "这条正在跑（或在建缓存），先去监控页点「停止」"}
            q["items"] = [i for i in q["items"] if i.get("id") != qid]
            queue_save(q)
        return {"ok": True, "queue": queue_pub()}

    def api_queue_move(self, qid: str, delta: int) -> dict:
        with _QLOCK:
            q = queue_load()
            items = q["items"]
            idx = next((n for n, i in enumerate(items) if i.get("id") == qid), -1)
            if idx < 0:
                return {"ok": False, "output": "队列里没有这一条"}
            if items[idx].get("status") != "waiting":
                return {"ok": False, "output": "只有还在等的任务能调顺序"}
            j = idx + (1 if delta > 0 else -1)
            if not (0 <= j < len(items)) or items[j].get("status") != "waiting":
                return {"ok": False, "output": "已经到这一侧的头了，或者旁边那条不在等待"}
            items[idx], items[j] = items[j], items[idx]
            queue_save(q)
        return {"ok": True, "queue": queue_pub()}

    def api_queue_clear(self) -> dict:
        with _QLOCK:
            q = queue_load()
            before = len(q["items"])
            q["items"] = [i for i in q["items"] if i.get("status") in ("running", "caching")]
            queue_save(q)
        return {"ok": True, "cleared": before - len(q["items"]), "queue": queue_pub()}

    def api_train(self, body: dict) -> dict:
        # 数据集还没缓存时不在门口拦人：塞一条队列条目、起缓存，建完由 queue_loop
        # 自动重新点火。用户看到的是「正在建缓存」，不用自己跑脚本。
        params = body.get("params") if isinstance(body.get("params"), dict) else body
        res = start_run(body, allow_cache=not _is_slider_params(params))
        if res.get("stage") != "cache":
            return res
        item = self._queue_push(body, status="caching")
        if item is None:
            return res
        _start_cache_job({"id": item["id"], "body": body}, res)
        with _QLOCK:
            q = queue_load()
        done = next((i for i in q["items"] if i.get("id") == item["id"]), None)
        if done and done.get("status") == "failed":
            return {"ok": False, "stage": "cache",
                    "output": done.get("note") or "缓存进程起不来"}
        return {
            "ok": True,
            "run": res.get("run"),
            "rel": res.get("rel"),
            "dir": res.get("dir"),
            "estimate": res.get("estimate") or "",
            "note": "数据集还没缓存，先编一遍，编完自动开跑（进度在右侧队列里）",
            "queue": queue_pub(),
        }

    def api_stop(self, rel: str) -> dict:
        _STOPPED.add(rel)
        proc = _PROCS.get(rel)
        if not proc:
            # 面板重启过：内存句柄没了，但 run 目录里的 pid 文件还在。
            pid = read_panel_pid(rel)
            if pid is None:
                return {
                    "ok": False,
                    "output": "这个 run 没有进程句柄，也没留下 pid 文件。"
                              "只能用任务管理器或 taskkill 手动结束。",
                }
            if not pid_alive(pid):
                return {"ok": True, "output": f"进程 {pid} 已经退出了"}
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                               capture_output=True, text=True)
            else:
                os.kill(pid, 15)
            queue_mark_stopped(rel, "手动停止，队列接着排下一条")
            return {"ok": True, "output": f"已停止 {pid}（按 run 目录里的 pid 文件找到的）"}
        if proc.poll() is not None:
            return {"ok": True, "output": f"已经退出（code {proc.returncode}）"}
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, text=True)
        else:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        # 确认真的死了再放队列走，别在旧进程还占着显存时点下一条
        if proc.poll() is not None:
            queue_mark_stopped(rel, "手动停止，队列接着排下一条")
        return {"ok": True, "output": f"已停止 {proc.pid}"}


def refresh_default_weights() -> None:
    """启动时把 DEFAULT_WEIGHTS 指向本机真实可用的那份底模。

    """
    global DEFAULT_WEIGHTS
    picked = pick_default_weights()
    if picked != DEFAULT_WEIGHTS:
        DEFAULT_WEIGHTS = picked


def main() -> int:
    # 控制台代码页不是 UTF-8 时，下面那些中文 print 会抛 UnicodeEncodeError
    # （实测 cp1252 下起不来）。不换编码，只把编不出来的字符换成 ?，保证能起来。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass
    refresh_default_weights()
    ap = argparse.ArgumentParser(description="丹炉面板")
    ap.add_argument("--port", type=int, default=7788)
    ap.add_argument("--no-fallback", action="store_true",
                    help="端口被占就直接退出，不顺延（固定 origin，本地设置不会丢）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    if not (STATIC / "index.html").is_file():
        print(f"缺前端文件：{STATIC / 'index.html'}", file=sys.stderr)
        return 2

    httpd = None
    port = args.port
    span = 1 if args.no_fallback else 20
    foreign: list[int] = []
    for candidate in range(args.port, args.port + span):
        if port_in_use(candidate):
            # 已经有一个同仓库的面板在应答：别再起第二个。换端口 = 换 origin，
            # localStorage 里的参数全丢；两套 _PROCS/_STOPPED 还会互相看不见对方
            # 的训练，queue.json 两头并发写。直接把浏览器指过去就行。
            info = panel_ping(args.host, candidate)
            if info and info.get("repo") == str(REPO):
                url = f"http://{args.host}:{candidate}/"
                print(f"面板已经开着了：{url}（pid {info.get('pid')}）")
                print("同一份仓库只跑一个面板。这个窗口留着只是提示，关掉不影响面板。")
                if not args.no_browser:
                    webbrowser.open(url)
                # 别让窗口自己消失：双击一次就闪退，人会以为面板也挂了。
                wait_key("按回车关掉这个提示窗口（面板继续在后台跑）")
                return 0
            foreign.append(candidate)
            continue
        try:
            httpd = PanelServer((args.host, candidate), Handler)
            port = candidate
            break
        except OSError:
            continue
    if httpd is None:
        if foreign:
            # 最常见的其实是「上一个面板没关」——旧版没有 /api/ping，答不上来，只能靠人看提示。
            print(f"端口 {foreign[0]} 被占着，而它不应答面板的 /api/ping。", file=sys.stderr)
            print("多半是上一个面板窗口还开着：关掉那个窗口（或它里面的 python）再启动。", file=sys.stderr)
            print("如果不是：换个端口 丹炉面板.bat --port 7799，或者先关掉占端口的程序。", file=sys.stderr)
        else:
            print(f"端口 {args.port}-{args.port + 19} 都被占用", file=sys.stderr)
        return 3

    httpd.daemon_threads = True
    url = f"http://{args.host}:{port}/"
    global PANEL_URL
    PANEL_URL = url
    print(f"丹炉面板: {url}")
    print(f"仓库: {REPO}")

    # 关窗口 / Ctrl+C / 注销 / 关机：先把训练收走，再让面板退出。
    # 句柄存在模块级，丢了引用 Windows 会调到已释放的回调上。
    global _CTRL_HANDLER
    _CTRL_HANDLER = panel_console.install_ctrl_handler(lambda _event: kill_all_training())

    def _quit_panel(_reason: str = "控制台") -> int:
        print(f"\n{_reason}退出：先停训练…", flush=True)
        stopped = kill_all_training()
        print(f"已停 {stopped} 个训练进程" if stopped else "没有在跑的训练", flush=True)
        threading.Thread(target=httpd.shutdown, name="shutdown", daemon=True).start()
        return stopped

    console = panel_console.Console(
        status=console_status,
        stop_training=lambda: (lambda n: f"已停 {n} 个训练进程" if n else "现在没有在跑的训练")(kill_all_training()),
        quit_panel=_quit_panel,
    )
    if console.start():
        print("（这个窗口就是总开关：挂着 = 一直跑，关掉 = 面板和训练一起停）")

    threading.Thread(target=queue_loop, name="queue-tick", daemon=True).start()
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    finally:
        # 不管怎么走到这（q 键、Ctrl+C 已被 handler 接管、异常），都别留孤儿训练
        left = kill_all_training()
        if left:
            print(f"收尾：停掉 {left} 个训练进程", flush=True)
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
