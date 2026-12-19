@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title KohakuMoss 便携训练包 - 关掉这个窗口 = 停面板和训练
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE=1"

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "python\python.exe" set "PY=python\python.exe"
if not defined PY (
    for %%C in ("py -3.12" "py -3.11" "py -3.10" "py -3" "python3" "python") do (
        if not defined PY (
            %%~C -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
            if not errorlevel 1 set "PY=%%~C"
        )
    )
)
if not defined PY (
    echo.
    echo [!] 没找到 Python 3.10 或更新的版本。
    echo     装一个 Python 3.12（https://www.python.org/downloads/），
    echo     或者把 python.exe 的路径设成环境变量 KM_PYTHON，再双击本文件。
    echo.
    pause
    exit /b 1
)

echo.
echo   KohakuMoss 便携训练包
echo   第一次启动会装环境、问你要不要下底模；之后每次启动只开面板。
echo   这个窗口就是总开关：关掉它，面板和训练一起停。
echo.
%PY% bootstrap\bootstrap.py %*
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (echo [面板已退出] 训练进程已一并收走。) else (echo [启动失败或面板异常退出] code=%RC%)
echo 按任意键关闭这个窗口...
pause >nul
