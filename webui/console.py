"""面板的常驻控制台：双击 丹炉面板.bat 弹出的那个窗口就是总开关。

为什么需要它：
  · 面板是后台 HTTP 服务。窗口要是自己退了，人就分不清「面板还活着吗」，
    更糟的是训练还在占显存、下一次点火直接 OOM —— 8 GB 卡上必踩。
  · 关窗口 / Ctrl+C 必须立刻把面板和它起的训练一起收走，不留孤儿进程。

所以这个窗口的语义就三条：
    挂着   → 面板和训练都活着
    关掉   → 一键全收（面板 + 训练进程树 + 队列里正在跑的那条）
    敲键   → 不切浏览器也能控制训练

非 TTY（被脚本、服务、测试调用）时自动退化成「只装信号处理」，不读键盘，
不然会卡在一个永远没有输入的 readline 上。
"""

from __future__ import annotations

import os
import sys
import threading
import time

HELP = """窗口里可以直接控制训练（敲一个字母就生效，不用回车）：
  s   停止正在跑的训练，等价面板上的「停止」按钮
  q   退出面板：训练一并收走，等同于关窗口
  i   马上刷新一次状态
  h   再看一遍这段说明
关掉窗口 / Ctrl+C 同样会先停训练再退出。"""


def _log(text: str) -> None:
    print(text, flush=True)


def _is_tty() -> bool:
    try:
        return bool(sys.stdin) and sys.stdin.isatty()
    except Exception:
        return False


def install_ctrl_handler(on_kill) -> object:
    """Ctrl+C / Ctrl+Break / 关窗口 / 注销 / 关机 全部接到 on_kill 上。

    返回的回调必须由调用方持有引用 —— 交出去就没人引用，Python 会把 thunk
    回收掉，Windows 随后调用到一个已释放的地址，表现是关窗口时进程直接崩。
    """
    if os.name != "nt":
        return None
    import ctypes

    handler_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)

    def _handler(event: int) -> bool:
        # 0=CTRL_C 1=CTRL_BREAK 2=CTRL_CLOSE 5=LOGOFF 6=SHUTDOWN
        try:
            on_kill(event)
        except Exception:
            pass
        # 关窗口时系统只给 5 秒，收完就立刻走，不留收尾的余地
        os._exit(0)
        return False  # 走不到，占个形

    cb = handler_type(_handler)
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.SetConsoleCtrlHandler(cb, True)
    except Exception:
        return None
    return cb


class Console:
    """状态行定时打印 + 单键命令。没有 TTY 就什么都不做。"""

    def __init__(self, *, status, stop_training, quit_panel, every: float = 5.0):
        self.status = status
        self.stop_training = stop_training
        self.quit_panel = quit_panel
        self.every = every
        self._stop = False

    def start(self) -> bool:
        if not _is_tty():
            return False
        _log("")
        _log(HELP)
        _log("当前：" + self._safe_status())
        _log("")
        threading.Thread(target=self._tick, name="console-status", daemon=True).start()
        threading.Thread(target=self._keys, name="console-keys", daemon=True).start()
        return True

    def _safe_status(self) -> str:
        try:
            return self.status()
        except Exception as exc:  # 状态读挂了不该拖垮控制台
            return f"读状态失败：{exc}"

    def _tick(self) -> None:
        while not self._stop:
            time.sleep(self.every)
            if self._stop:
                break
            _log(time.strftime("[%H:%M:%S] ") + self._safe_status())

    def _keys(self) -> None:
        try:
            import msvcrt
        except Exception:
            return
        while not self._stop:
            try:
                if not msvcrt.kbhit():
                    time.sleep(0.08)
                    continue
                ch = msvcrt.getwch()
            except Exception:
                return
            if ch in ("\x00", "\xe0"):  # 方向键/功能键是两字节，吞掉第二个
                try:
                    msvcrt.getwch()
                except Exception:
                    pass
                continue
            key = ch.lower()
            if key == "s":
                _log("> 停训练…")
                _log("> " + str(self.stop_training()))
            elif key == "q":
                _log("> 退出面板（训练一并停掉）")
                self._stop = True
                try:
                    self.quit_panel()
                finally:
                    return
            elif key == "h":
                _log(HELP)
            elif key == "i":
                _log(self._safe_status())
            elif key in ("\r", "\n"):
                _log(self._safe_status())
