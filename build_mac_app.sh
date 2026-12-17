#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

VENV="repos/voicebox/backend/venv"
PY="$VENV/bin/python"
PYI="$VENV/bin/pyinstaller"
ICONSET="studio/desktop/PolyVoice.iconset"
ICNS="studio/desktop/polyvoice.icns"

# Generate .icns icon from polyvoice.png using macOS sips + iconutil
if [ -f "studio/desktop/polyvoice.png" ] && command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
  rm -rf "$ICONSET"
  mkdir -p "$ICONSET"
  for sz in 16 32 128 256 512; do
    sips -z "$sz" "$sz" "studio/desktop/polyvoice.png" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
    dbl=$((sz * 2))
    if [ "$dbl" -le 1024 ]; then
      sips -z "$dbl" "$dbl" "studio/desktop/polyvoice.png" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null || true
    fi
  done
  iconutil -c icns "$ICONSET" -o "$ICNS"
  rm -rf "$ICONSET"
fi

ICON_FLAG=()
if [ -f "$ICNS" ]; then
  ICON_FLAG=(--icon "$(cd "$(dirname "$ICNS")" && pwd)/$(basename "$ICNS")")
fi

"$PYI" --noconfirm --windowed --onedir \
  "${ICON_FLAG[@]}" \
  --name "PolyVoice Studio" \
  --distpath . \
  --workpath studio/desktop/build \
  --specpath studio/desktop \
  --exclude-module torch --exclude-module torchaudio --exclude-module transformers \
  --exclude-module scipy --exclude-module pandas --exclude-module gradio \
  studio/desktop/desktop_app.py

rm -rf studio/desktop/build "PolyVoice Studio"
echo "Built macOS App Bundle: $ROOT/PolyVoice Studio.app"
