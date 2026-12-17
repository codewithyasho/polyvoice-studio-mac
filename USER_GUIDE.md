# PolyVoice Studio (macOS) — Step-by-Step User Guide

Welcome to **PolyVoice Studio for macOS** — optimized for **Apple Silicon (M1 / M2 / M3 / M4)** using **Apple MLX + Metal** alongside **Google Gemini**, **Groq**, and **Edge Neural** voices for **English**, **Hindi (`हिन्दी`)**, and **Marathi (`मराठी`)**.

---

## 1. First-Time Installation on Mac

1. Open **Terminal** (`Cmd + Space`, type `Terminal`).
2. Make sure [Homebrew](https://brew.sh/) is installed, then run:
   ```bash
   cd ~/Desktop/polyvoice-studio-mac
   chmod +x setup.sh
   ./setup.sh
   ```
3. `setup.sh` automatically installs `ffmpeg`, `node`, `uv`, and `python@3.12`, installs Apple Silicon MLX GPU acceleration (`mlx-audio`, `mlx-whisper`, `parakeet-mlx`), builds the Web UI, and generates **`PolyVoice Studio.app`**.

---

## 2. How to Launch Anytime

### Option A — Native macOS Desktop App (`.app`)
1. Double-click **`PolyVoice Studio.app`** (or drag it into your `/Applications` folder or Dock — keep the project folder in place).
   - *If macOS Gatekeeper asks on first run:* Right-click `PolyVoice Studio.app` → **Open** → **Open**.
2. Or double-click **`start_desktop.command`** in Finder.

### Option B — Web Browser App
1. Double-click **`start_studio.command`** in Finder (if macOS asks for permission, run `chmod +x *.command` once).
2. Safari / Chrome opens **`http://127.0.0.1:7860`**.

### Option C — Native Voicebox UI
- Double-click **`start_voicebox.command`** (or click **API Keys & Voicebox → Start Voicebox Server** inside PolyVoice Studio) to open **`http://127.0.0.1:17493`**.

---

## 3. Connect Gemini & Groq API Keys (Optional)

1. Get keys from [Google AI Studio](https://aistudio.google.com/apikey) (`AIza...`) and [Groq Console](https://console.groq.com/keys) (`gsk_...`).
2. Open the **API Keys & Voicebox** tab in the left sidebar.
3. Paste your keys, click **Save Keys**, and click **Test Groq & Gemini Keys**.
4. Keys are saved locally in `studio/data/settings.json` and never committed to Git.

---

## 4. Which Engine Should I Pick? (English, Hindi & Marathi)

| Language | Best Instant / Studio Quality | Best 100% Offline on Mac | Best Voice Cloning / Style Control |
| :--- | :--- | :--- | :--- |
| **Marathi (`mr`)** | **Edge Neural TTS** (`Aarohi` / `Manohar`) or **Gemini 2.5 Flash/Pro TTS** | **Meta MMS-TTS** (`facebook/mms-tts-mar` on Apple `mps`) | **Gemini 2.5 Flash/Pro TTS** |
| **Hindi (`hi`)** | **Edge Neural TTS** (`Swara` / `Madhur`) or **Gemini 2.5 Flash/Pro TTS** | **Meta MMS-TTS** (`facebook/mms-tts-hin`) or **Kokoro-82M** | **Chatterbox Multilingual V3 / V2** (MLX on M-series!) |
| **English (`en`)** | **Kokoro-82M**, **Edge Neural**, **Gemini TTS**, or **Groq Orpheus** | **Chatterbox MLX** / **Kokoro-82M** / **Qwen3 MLX** | **Chatterbox V3 / Turbo** or **Qwen3 VoiceDesign (MLX)** |

---

## 5. Step-by-Step Walkthroughs

### A. Text to Speech (Marathi / Hindi / English)
1. Click **Text to Speech** → click **`मराठी Marathi`**, **`हिन्दी Hindi`**, or **`English`**.
2. Choose your **TTS Engine** and **Speaker / Voice**.
3. Type your text, optionally adjust **Speed**, **Pitch**, **Studio FX Preset**, and **-14 LUFS**, and click **Generate Speech**.

### B. Voice Cloning (From Your Mac Microphone)
1. Go to **Voice Cloning** → enter a name and language.
2. Click **Record Voice Sample** (allow macOS Microphone permission when prompted) and speak for 5–12 seconds, or upload an audio clip.
3. Click **Save Voice Profile** → click **Use in TTS** to synthesize speech in your cloned voice.

### C. Speech to Text & `.SRT`/`.VTT` Subtitles
1. Go to **Speech to Text**.
2. Pick **Local Whisper** (uses Apple Silicon **MLX-Whisper** automatically on M1–M4!), **Parakeet-MLX**, **Groq Whisper**, or **Gemini Audio**.
3. Record mic or upload audio/video (`.mp3`, `.wav`, `.m4a`, `.caf`, `.mp4`, `.mov`), pick language (`Auto`, `mr`, `hi`, `en`), and click **Transcribe**.

### D. Prompt-to-Speech, Voice Conversion, Multi-Speaker Story & Audio FX
- **Prompt to Speech:** Enter a topic → Gemini/Groq writes the script and speaks it (supports 2-speaker podcast mode).
- **Voice Conversion:** Upload source speech + select target voice → convert locally with `ChatterboxVC`.
- **Multi-Speaker Story:** Mix Marathi, Hindi, and English speakers line by line and click **Render Multi-Speaker Track**.
- **Audio FX & Master:** Apply speed, pitch, silence trim, studio EQ presets, and `-14 LUFS` loudness mastering.
