#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT"
export POLYVOICE_ROOT="$ROOT"

if [ -d "$ROOT/PolyVoice Studio.app" ]; then
  open "$ROOT/PolyVoice Studio.app"
else
  exec "$ROOT/repos/voicebox/backend/venv/bin/python" "$ROOT/studio/desktop/desktop_app.py"
fi
