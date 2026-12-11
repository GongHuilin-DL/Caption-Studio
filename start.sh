#!/usr/bin/env bash
# Caption Studio launcher (Linux / macOS / WSL)
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8770}"
EXTRA=()
if [[ "${1:-}" == "--mock" ]]; then
  EXTRA+=(--add-mock-model)
elif [[ $# -gt 0 ]]; then
  EXTRA+=(--data-dir "$1")
fi

if command -v python3 >/dev/null 2>&1; then PY=python3
elif command -v python >/dev/null 2>&1; then PY=python
else echo "[ERROR] Python 3.9+ not found." >&2; exit 1; fi

echo "============================================================"
echo "  Caption Studio - Local Image-to-Prompt Workbench"
echo "  http://127.0.0.1:${PORT}/"
echo "============================================================"
exec "$PY" app.py --port "$PORT" "${EXTRA[@]}"
