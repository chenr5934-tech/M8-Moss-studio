#!/usr/bin/env bash
# Linux launcher: sets the package up on first run, then starts the panel.
set -u
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONNOUSERSITE=1

PY=""
for c in ".venv/bin/python" "python3.12" "python3.11" "python3.10" "python3" "python"; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then
    if "$c" -c "import sys; sys.exit(sys.version_info < (3, 10))" >/dev/null 2>&1; then PY="$c"; break; fi
  fi
done
if [ -z "$PY" ]; then
  echo "[!] Python 3.10+ not found. Install python3 (3.12 recommended) or set KM_PYTHON, then run this again."
  exit 1
fi

echo
echo "  KohakuMoss portable package"
echo "  First run sets up the environment and offers the model download; later runs only start the panel."
echo "  Closing this terminal stops the panel and the training it started."
echo
"$PY" bootstrap/bootstrap.py "$@"
RC=$?
echo
if [ "$RC" -eq 0 ]; then echo "[panel exited] training processes were stopped with it."; else echo "[setup failed or the panel exited with an error] code=$RC"; fi
exit "$RC"
