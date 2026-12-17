#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/repos/voicebox"

(sleep 2 && open "http://127.0.0.1:17493") &
exec "$ROOT/repos/voicebox/backend/venv/bin/python" -m uvicorn backend.main:app --host 127.0.0.1 --port 17493
