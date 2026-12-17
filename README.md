# PolyVoice Studio for macOS (Apple Silicon MLX + Metal)

[![License: MIT](https://img.shields.io/badge/License-MIT-indigo.svg)](LICENSE)

A dedicated **macOS Desktop (`.app` via Cocoa WKWebView), Web & Docker Multilingual Voice AI Studio** built for **Apple Silicon (M1 / M2 / M3 / M4)** and Intel Macs — supporting **English**, **Hindi (`हिन्दी`)**, **Marathi (`मराठी`)**, and 20+ languages across local and cloud AI models.

---

## Apple Silicon Acceleration

- **Apple MLX Metal GPU (`mlx-audio`, `mlx-whisper`, `parakeet-mlx`):** Automatically used on `arm64` Macs for Chatterbox, Qwen3-TTS, Whisper STT, and Parakeet TDT v3.
- **Apple Metal (`mps`):** Accelerates Meta MMS-TTS (`mar`, `hin`, `eng`) with `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **Automatic Safe Fallbacks:** PyTorch Chatterbox V3/VC fall back cleanly where MPS ops aren't supported, and cloud engines (Gemini, Groq, Edge-TTS) run with near-zero local resource usage.

---

## Quick Start on macOS

### Prerequisites
- macOS 13+ (Apple Silicon M1–M4 recommended, or Intel Mac)
- [Homebrew](https://brew.sh/) (`setup.sh` automatically installs `ffmpeg`, `node`, `uv`, and `python@3.12`)

### 1. Run One-Step Installer
```bash
git clone https://github.com/codewithyasho/polyvoice-studio-mac.git
cd polyvoice-studio-mac
chmod +x setup.sh
./setup.sh
```

`setup.sh` clones `resemble-ai/chatterbox`, `ResembleAI/Chatterbox-Multilingual-TTS-V3`, and `jamiepine/voicebox`, creates a Python 3.12 environment, installs Apple Silicon MLX packages on `arm64` Macs, builds the React UI and Voicebox Web UI, and builds **`PolyVoice Studio.app`**.

### 2. Launch
- **macOS Desktop App:** Double-click **`PolyVoice Studio.app`** (or **`start_desktop.command`**)
- **Web App:** Double-click **`start_studio.command`** → opens `http://127.0.0.1:7860`
- **Native Voicebox UI:** Double-click **`start_voicebox.command`** → opens `http://127.0.0.1:17493`
- **Docker (CPU inside Linux VM):** `docker compose up --build`

See [USER_GUIDE.md](USER_GUIDE.md) for step-by-step instructions for every feature.

---

## Included Engines & Features

- **Text-to-Speech:** Chatterbox Multilingual V3/V2/Turbo/English, Meta MMS-TTS (100% offline Marathi/Hindi/English), Kokoro-82M, Qwen3-TTS (`VoiceDesign` & `CustomVoice`), Edge Neural TTS, Google Gemini 2.5 Flash/Pro TTS, Groq Orpheus v1.
- **Prompt-to-Speech:** Generate single or 2-speaker English/Hindi/Marathi scripts via Gemini or Groq and synthesize audio immediately.
- **Zero-Shot Voice Cloning & Voice Conversion (`ChatterboxVC`).**
- **Speech-to-Text:** Apple MLX-Whisper / Faster-Whisper, Parakeet-MLX / ONNX, Groq Whisper Turbo, and Gemini Audio (transcribe, translate, summarize) with `.SRT`/`.VTT` export.
- **Multi-Speaker Story Stitcher & FFmpeg Audio Mastering (`-14 LUFS`).**
- **Security Hardened:** Localhost-only Origin guard, strict CORS, 100 MB validated streaming uploads, path traversal checks, and log secret redaction.

## License

MIT — see [LICENSE](LICENSE).
