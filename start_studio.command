#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT"
export HF_HUB_DISABLE_XET=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

(sleep 2 && open "http://127.0.0.1:7860") &
exec "$ROOT/repos/voicebox/backend/venv/bin/python" -m uvicorn studio.backend.main:app --host 127.0.0.1 --port 7860
