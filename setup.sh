#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "=== PolyVoice Studio (macOS / Apple Silicon) Setup ==="

# 1. Check/install Homebrew tools (ffmpeg, python@3.12, node, uv)
if ! command -v brew >/dev/null 2>&1; then
  echo "ERROR: Homebrew is required on macOS. Install from https://brew.sh and re-run."
  exit 1
fi

for pkg in ffmpeg node uv python@3.12; do
  if ! brew list "$pkg" >/dev/null 2>&1; then
    echo "Installing $pkg via Homebrew..."
    brew install "$pkg"
  fi
done

# 2. Clone upstream repositories
mkdir -p repos
if [ ! -d "repos/chatterbox" ]; then
  git clone --depth 1 https://github.com/resemble-ai/chatterbox.git repos/chatterbox
fi
if [ ! -d "repos/chatterbox-multilingual-v3" ]; then
  git clone --depth 1 https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-V3 repos/chatterbox-multilingual-v3
fi
if [ ! -d "repos/voicebox" ]; then
  git clone --depth 1 https://github.com/jamiepine/voicebox.git repos/voicebox
fi

# 3. Create Python 3.12 virtual environment
VENV="repos/voicebox/backend/venv"
PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then
  uv venv --python 3.12 --seed "$VENV"
fi

# 4. Install macOS Python dependencies
uv pip install --python "$PY" -r studio/backend/requirements-mac.txt
uv pip install --python "$PY" --no-deps -e repos/chatterbox
uv pip install --python "$PY" --no-deps hume-tada omnivoice
uv pip install --python "$PY" pyinstaller

# 5. Apple Silicon (M1/M2/M3/M4) Metal GPU MLX acceleration
if [ "$(uname -m)" = "arm64" ]; then
  echo "Apple Silicon (arm64) detected — installing MLX Metal GPU backends..."
  uv pip install --python "$PY" -r studio/backend/requirements-mlx.txt
  uv pip install --python "$PY" --no-deps mlx-lm==0.31.1 mlx-audio==0.4.1 parakeet-mlx==0.8.1
else
  echo "Intel Mac detected — using CPU/PyTorch fallback."
fi

# 6. Build PolyVoice Studio frontend
pushd studio/frontend >/dev/null
npm install
npm run build
popd >/dev/null

# 7. Build Voicebox native Web UI
pushd repos/voicebox >/dev/null
npm install --workspaces=false --ignore-scripts
npm install --workspace=app --workspace=web --ignore-scripts
pushd web >/dev/null
npx vite build
popd >/dev/null
rm -rf frontend
cp -R web/dist frontend
popd >/dev/null

# 8. Build PolyVoice Studio.app macOS Application bundle
chmod +x start_studio.command start_desktop.command start_voicebox.command build_mac_app.sh
./build_mac_app.sh

echo ""
echo "Setup complete!"
echo "  Desktop App: Double-click 'PolyVoice Studio.app' or 'start_desktop.command'"
echo "  Web App:     Double-click 'start_studio.command' (http://127.0.0.1:7860)"
