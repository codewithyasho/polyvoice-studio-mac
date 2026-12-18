"""PolyVoice Studio Unified FastAPI Server."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import torch

# PyTorch 2.16+ removed torch.jit.script; provide eager passthrough shim for
# transformers VitsModel (MMS-TTS) and older speech libraries.
if not hasattr(torch.jit, "script"):
    def _jit_script_passthrough(obj=None, *args, **kwargs):
        return (lambda fn: fn) if obj is None else obj

    torch.jit.script = _jit_script_passthrough  # type: ignore[attr-defined]

from .config import (
    OUTPUTS_DIR,
    STUDIO_DIR,
    UPLOADS_DIR,
    VOICES_DIR,
    append_history,
    delete_history_item,
    get_settings,
    load_history,
    load_voices,
    mask_key,
    save_settings,
    save_voices,
)
from .engines.audio_studio import (
    apply_audio_effects,
    convert_audio_file,
    probe_duration,
    stitch_audio_segments,
)
from .engines.chatterbox_engine import CHATTERBOX_LANGUAGES, TURBO_TAGS, chatterbox_manager
from .engines.cloud_engine import (
    GEMINI_VOICES,
    GROQ_TTS_MODELS,
    gemini_transcribe,
    gemini_tts,
    generate_speech_script,
    groq_transcribe,
    groq_tts,
)
from .engines.local_tts_engine import (
    EDGE_VOICES,
    KOKORO_VOICES,
    MMS_MODELS,
    QWEN_CUSTOM_SPEAKERS,
    local_tts_manager,
)
from .engines.device import accelerator_summary
from .engines.stt_engine import local_stt_manager
from .engines.voicebox_bridge import voicebox_bridge
from .security import (
    ALLOWED_LOCAL_ORIGINS,
    LocalhostOriginGuardMiddleware,
    install_log_redaction,
    save_validated_upload,
    validate_safe_filename,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(name)s: %(message)s")
install_log_redaction()
logger = logging.getLogger("polyvoice")

# Apply HF token if saved
_init_settings = get_settings()
if _init_settings.get("hf_token"):
    os.environ["HF_TOKEN"] = _init_settings["hf_token"]

app = FastAPI(title="PolyVoice Studio API", version="1.0.0")

app.add_middleware(LocalhostOriginGuardMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(ALLOWED_LOCAL_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_voice_audio(voice_profile_id: str | None) -> str | None:
    if not voice_profile_id:
        return None
    voices = load_voices()
    for v in voices:
        if v.get("id") == voice_profile_id:
            p = VOICES_DIR / v["filename"]
            if p.exists():
                return str(p)
    return None


async def _run_tts_engine(
    *,
    engine: str,
    text: str,
    language: str,
    voice: str,
    voice_profile_id: str | None,
    style_prompt: str,
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
    speed: float,
    pitch_semitones: float,
    fx_preset: str,
    normalize_lufs: bool,
    seed: int | None,
    output_format: str,
    multi_speaker: list[dict[str, str]] | None = None,
) -> tuple[Path, dict[str, Any]]:
    raw_wav = OUTPUTS_DIR / f"raw_{uuid.uuid4().hex[:10]}.wav"
    final_ext = output_format if output_format in ("wav", "mp3", "flac", "ogg") else "wav"
    final_path = OUTPUTS_DIR / f"tts_{uuid.uuid4().hex[:10]}.{final_ext}"
    ref_audio_path = _resolve_voice_audio(voice_profile_id)

    try:
        if engine in ("chatterbox-v3", "chatterbox-v2", "chatterbox-english", "chatterbox-turbo"):
            variant = engine.replace("chatterbox-", "")
            if variant == "v3":
                variant = "multilingual-v3"
            elif variant == "v2":
                variant = "multilingual-v2"
            meta = await asyncio.to_thread(
                chatterbox_manager.synthesize,
                text=text,
                output_path=raw_wav,
                variant=variant,
                language=language,
                audio_prompt_path=ref_audio_path,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
                seed=seed,
            )
        elif engine == "kokoro":
            meta = await asyncio.to_thread(
                local_tts_manager.synthesize_kokoro,
                text=text,
                output_path=raw_wav,
                voice=voice or "af_heart",
                speed=1.0,
            )
        elif engine == "mms-tts":
            meta = await asyncio.to_thread(
                local_tts_manager.synthesize_mms,
                text=text,
                output_path=raw_wav,
                language=language if language in MMS_MODELS else "mr",
            )
        elif engine == "qwen-voice-design":
            meta = await asyncio.to_thread(
                local_tts_manager.synthesize_qwen_voice_design,
                text=text,
                voice_description=style_prompt or "A clear, expressive natural voice.",
                output_path=raw_wav,
                language=language,
            )
        elif engine == "qwen-custom":
            meta = await asyncio.to_thread(
                local_tts_manager.synthesize_qwen_custom,
                text=text,
                output_path=raw_wav,
                speaker=voice or "Vivian",
                language=language,
                instruct=style_prompt or None,
            )
        elif engine == "edge-tts":
            rate_pct = int(round((speed - 1.0) * 100))
            rate_str = f"{rate_pct:+d}%"
            meta = await local_tts_manager.synthesize_edge(
                text=text,
                output_path=raw_wav,
                voice=voice or "mr-IN-AarohiNeural",
                rate=rate_str,
            )
        elif engine in ("gemini-flash-tts", "gemini-pro-tts"):
            mdl = "gemini-2.5-pro-preview-tts" if engine == "gemini-pro-tts" else "gemini-2.5-flash-preview-tts"
            meta = await asyncio.to_thread(
                gemini_tts,
                text=text,
                output_path=raw_wav,
                voice=voice or "Kore",
                model=mdl,
                style_prompt=style_prompt,
                multi_speaker=multi_speaker,
            )
        elif engine == "groq-orpheus":
            meta = await asyncio.to_thread(
                groq_tts,
                text=text,
                output_path=raw_wav,
                model="canopylabs/orpheus-v1-english",
                voice=voice or "autumn",
            )
        elif engine == "groq-orpheus-ar":
            meta = await asyncio.to_thread(
                groq_tts,
                text=text,
                output_path=raw_wav,
                model="canopylabs/orpheus-arabic-saudi",
                voice=voice or "fahad",
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported TTS engine: {engine}")

        # Apply post-processing if requested or format conversion needed
        needs_fx = (
            abs(speed - 1.0) > 0.02 and engine != "edge-tts"
        ) or abs(pitch_semitones) > 0.05 or fx_preset != "none" or normalize_lufs

        if needs_fx:
            effective_speed = 1.0 if engine == "edge-tts" else speed
            fx_res = await asyncio.to_thread(
                apply_audio_effects,
                raw_wav,
                final_path,
                speed=effective_speed,
                pitch_semitones=pitch_semitones,
                preset=fx_preset,
                normalize_lufs=normalize_lufs,
            )
            meta["duration"] = fx_res["duration"]
        elif final_ext != "wav":
            await asyncio.to_thread(convert_audio_file, raw_wav, final_path)
        else:
            raw_wav.replace(final_path)

        return final_path, meta
    finally:
        if raw_wav.exists() and raw_wav != final_path:
            raw_wav.unlink(missing_ok=True)


# --- Request schemas ---

class SettingsPayload(BaseModel):
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    hf_token: str | None = None


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    engine: str = "edge-tts"
    language: str = "en"
    voice: str = ""
    voice_profile_id: str | None = None
    style_prompt: str = Field("", max_length=2000)
    exaggeration: float = Field(0.5, ge=0.1, le=2.0)
    cfg_weight: float = Field(0.5, ge=0.1, le=1.5)
    temperature: float = Field(0.8, ge=0.1, le=2.0)
    speed: float = Field(1.0, ge=0.5, le=2.0)
    pitch_semitones: float = Field(0.0, ge=-12.0, le=12.0)
    fx_preset: str = "none"
    normalize_lufs: bool = True
    seed: int | None = None
    output_format: str = "wav"


class PromptToSpeechRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=5000)
    script_provider: str = "gemini"  # gemini | groq | direct
    tts_engine: str = "gemini-flash-tts"
    language: str = "mr"
    tone: str = Field("warm, natural, expressive", max_length=300)
    voice: str = "Kore"
    voice_profile_id: str | None = None
    voice_description: str = Field("", max_length=1000)
    multi_speaker: bool = False
    speaker2_voice: str = "Puck"
    generate_audio: bool = True


class StoryLine(BaseModel):
    speaker: str = Field("Speaker 1", max_length=100)
    text: str = Field(..., max_length=5000)
    engine: str = "edge-tts"
    language: str = "en"
    voice: str = "en-IN-NeerjaExpressiveNeural"
    voice_profile_id: str | None = None
    style_prompt: str = Field("", max_length=1000)


class StoryRenderRequest(BaseModel):
    title: str = Field("Untitled Story", max_length=200)
    lines: list[StoryLine] = Field(..., max_length=50)
    gap_ms: int = Field(350, ge=0, le=5000)
    normalize_lufs: bool = True
    output_format: str = "wav"


# --- Endpoints ---

@app.get("/api/health")
def health():
    s = get_settings()
    return {
        "status": "ok",
        "accelerator": accelerator_summary(),
        "loaded_chatterbox": chatterbox_manager.loaded_variants(),
        "voicebox": voicebox_bridge.is_running(),
        "keys": {
            "groq_configured": bool(s["groq_api_key"]),
            "gemini_configured": bool(s["gemini_api_key"]),
            "hf_configured": bool(s["hf_token"]),
            "groq_masked": mask_key(s["groq_api_key"]),
            "gemini_masked": mask_key(s["gemini_api_key"]),
        },
    }


@app.get("/api/catalog")
def catalog():
    return {
        "languages": [
            {"code": "en", "name": "English", "sample": "Welcome to PolyVoice Studio! Every local and cloud voice engine is ready."},
            {"code": "hi", "name": "Hindi (हिन्दी)", "sample": "नमस्ते! पॉलीवॉइस स्टूडियो में आपका स्वागत है। आज हम शानदार आवाज़ें बनाएंगे।"},
            {"code": "mr", "name": "Marathi (मराठी)", "sample": "नमस्कार! पॉलीव्हॉइस स्टुडिओमध्ये तुमचे स्वागत आहे. आज आपण सुंदर मराठी आवाज तयार करूया."},
            *[{"code": k, "name": v, "sample": ""} for k, v in CHATTERBOX_LANGUAGES.items() if k not in ("en", "hi")],
        ],
        "tts_engines": [
            {
                "id": "chatterbox-v3",
                "name": "Chatterbox Multilingual V3 (Local)",
                "category": "local",
                "cloning": True,
                "languages": list(CHATTERBOX_LANGUAGES.keys()),
                "note": "Best local voice cloning (English, Hindi + 21 langs). For Marathi, Devanagari runs via Hindi grapheme fallback; use MMS-TTS / Edge / Gemini for native Marathi.",
            },
            {
                "id": "chatterbox-v2",
                "name": "Chatterbox Multilingual V2 (Local)",
                "category": "local",
                "cloning": True,
                "languages": list(CHATTERBOX_LANGUAGES.keys()),
                "note": "Classic V2 multilingual zero-shot cloning.",
            },
            {
                "id": "chatterbox-turbo",
                "name": "Chatterbox Turbo (Local EN + Tags)",
                "category": "local",
                "cloning": True,
                "languages": ["en"],
                "tags": TURBO_TAGS,
                "note": "Fast English cloning with inline tags like [laugh], [chuckle], [sigh].",
            },
            {
                "id": "chatterbox-english",
                "name": "Chatterbox English (Local)",
                "category": "local",
                "cloning": True,
                "languages": ["en"],
                "note": "Dedicated English expressive cloning model.",
            },
            {
                "id": "mms-tts",
                "name": "Meta MMS-TTS (100% Offline Marathi / Hindi / EN)",
                "category": "local",
                "cloning": False,
                "languages": ["mr", "hi", "en"],
                "note": "Lightweight ~80MB VITS models. Runs fast 100% offline on CPU for native Marathi, Hindi & English!",
            },
            {
                "id": "kokoro",
                "name": "Kokoro-82M (Fast Local CPU)",
                "category": "local",
                "cloning": False,
                "languages": ["en", "hi"],
                "voices": KOKORO_VOICES,
                "note": "Ultra-fast local CPU neural TTS with English & Hindi voices.",
            },
            {
                "id": "qwen-voice-design",
                "name": "Qwen3-TTS VoiceDesign (Local Prompt-to-Voice)",
                "category": "local",
                "cloning": False,
                "languages": ["en", "zh", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"],
                "note": "Generates a brand new voice from a text description (~3.5GB first download, slower on CPU).",
            },
            {
                "id": "qwen-custom",
                "name": "Qwen3-TTS CustomVoice (Local Preset + Instruct)",
                "category": "local",
                "cloning": False,
                "languages": ["en", "zh", "ja", "ko"],
                "voices": QWEN_CUSTOM_SPEAKERS,
                "note": "9 high-quality local voices with style instruction control.",
            },
            {
                "id": "edge-tts",
                "name": "Edge Neural TTS (Free Online Marathi / Hindi / EN)",
                "category": "free-cloud",
                "cloning": False,
                "languages": ["mr", "hi", "en"],
                "voices": EDGE_VOICES,
                "note": "Instant studio-grade Marathi (Aarohi, Manohar), Hindi (Swara, Madhur), and Indian/US/UK English.",
            },
            {
                "id": "gemini-flash-tts",
                "name": "Gemini 2.5 Flash TTS (Google API)",
                "category": "cloud",
                "cloning": False,
                "languages": ["en", "hi", "mr"],
                "voices": GEMINI_VOICES,
                "note": "Multilingual Marathi, Hindi & English with natural language style prompting & multi-speaker!",
            },
            {
                "id": "gemini-pro-tts",
                "name": "Gemini 2.5 Pro TTS (Google API)",
                "category": "cloud",
                "cloning": False,
                "languages": ["en", "hi", "mr"],
                "voices": GEMINI_VOICES,
                "note": "Highest-fidelity Gemini speech synthesis with deep prosody control.",
            },
            {
                "id": "groq-orpheus",
                "name": "Groq Orpheus v1 English (Groq API)",
                "category": "cloud",
                "cloning": False,
                "languages": ["en"],
                "voices": [{"id": v, "name": v.title(), "lang": "en"} for v in GROQ_TTS_MODELS[0]["voices"]],
                "note": "Ultra-low-latency Groq TTS supporting [cheerful], [whisper], [sad] vocal tags.",
            },
        ],
        "stt_engines": [
            {"id": "whisper-tiny", "name": "Local Whisper Tiny (Fastest CPU)", "languages": ["auto", "en", "hi", "mr"]},
            {"id": "whisper-base", "name": "Local Whisper Base (Balanced CPU)", "languages": ["auto", "en", "hi", "mr"]},
            {"id": "whisper-small", "name": "Local Whisper Small (Accurate Marathi/Hindi)", "languages": ["auto", "en", "hi", "mr"]},
            {"id": "whisper-medium", "name": "Local Whisper Medium (High Accuracy)", "languages": ["auto", "en", "hi", "mr"]},
            {"id": "whisper-large-v3-turbo", "name": "Local Whisper Large-v3-Turbo (Best Local)", "languages": ["auto", "en", "hi", "mr"]},
            {"id": "parakeet-v3", "name": "Local Parakeet TDT 0.6B v3 (ONNX Fast EN/EU)", "languages": ["auto", "en"]},
            {"id": "groq-whisper-turbo", "name": "Groq Whisper Large-v3-Turbo (Cloud Ultra-Fast)", "languages": ["auto", "en", "hi", "mr"]},
            {"id": "groq-whisper", "name": "Groq Whisper Large-v3 (Cloud Best)", "languages": ["auto", "en", "hi", "mr"]},
            {"id": "gemini-audio", "name": "Gemini 2.5 Flash Audio (Transcribe / Translate / Summarize)", "languages": ["auto", "en", "hi", "mr"]},
        ],
        "fx_presets": [
            {"id": "none", "name": "Clean / Original"},
            {"id": "warm_podcast", "name": "Warm Podcast Studio"},
            {"id": "radio_broadcast", "name": "Radio Broadcast Punch"},
            {"id": "clean_voice", "name": "Denoise & Clarity"},
            {"id": "studio_reverb", "name": "Studio Room Reverb"},
            {"id": "telephone", "name": "Vintage Telephone"},
        ],
        "turbo_tags": TURBO_TAGS,
        "kokoro_voices": KOKORO_VOICES,
        "edge_voices": EDGE_VOICES,
        "gemini_voices": GEMINI_VOICES,
        "qwen_speakers": QWEN_CUSTOM_SPEAKERS,
        "groq_models": GROQ_TTS_MODELS,
    }


@app.get("/api/settings")
def read_settings():
    s = get_settings()
    return {
        "groq_configured": bool(s["groq_api_key"]),
        "gemini_configured": bool(s["gemini_api_key"]),
        "hf_configured": bool(s["hf_token"]),
        "groq_masked": mask_key(s["groq_api_key"]),
        "gemini_masked": mask_key(s["gemini_api_key"]),
        "hf_masked": mask_key(s["hf_token"]),
    }


@app.post("/api/settings")
def update_settings(payload: SettingsPayload):
    s = save_settings(payload.model_dump())
    return {
        "saved": True,
        "groq_configured": bool(s["groq_api_key"]),
        "gemini_configured": bool(s["gemini_api_key"]),
        "hf_configured": bool(s["hf_token"]),
        "groq_masked": mask_key(s["groq_api_key"]),
        "gemini_masked": mask_key(s["gemini_api_key"]),
        "hf_masked": mask_key(s["hf_token"]),
    }


@app.post("/api/settings/test")
def test_api_keys():
    s = get_settings()
    results: dict[str, Any] = {}
    if s["groq_api_key"]:
        try:
            from groq import Groq

            c = Groq(api_key=s["groq_api_key"])
            models = c.models.list()
            results["groq"] = {"ok": True, "models_count": len(getattr(models, "data", []) or [])}
        except Exception as exc:
            results["groq"] = {"ok": False, "error": str(exc)}
    else:
        results["groq"] = {"ok": False, "error": "Not configured"}

    if s["gemini_api_key"]:
        try:
            from google import genai

            c = genai.Client(api_key=s["gemini_api_key"])
            resp = c.models.generate_content(model="gemini-2.5-flash", contents="Reply with OK.")
            results["gemini"] = {"ok": True, "reply": (resp.text or "").strip()[:40]}
        except Exception as exc:
            results["gemini"] = {"ok": False, "error": str(exc)}
    else:
        results["gemini"] = {"ok": False, "error": "Not configured"}

    return results


# --- Voice Cloning Library ---

@app.get("/api/voices")
def list_voices():
    return {"voices": load_voices()}


@app.post("/api/voices")
async def create_voice_profile(
    name: str = Form(...),
    language: str = Form("en"),
    reference_text: str = Form(""),
    file: UploadFile = File(...),
):
    raw_up = await save_validated_upload(file, UPLOADS_DIR, allow_video=False)
    vid = uuid.uuid4().hex[:10]
    wav_name = f"voice_{vid}.wav"
    wav_dest = VOICES_DIR / wav_name
    try:
        await asyncio.to_thread(convert_audio_file, raw_up, wav_dest)
        dur = await asyncio.to_thread(probe_duration, wav_dest)
    finally:
        raw_up.unlink(missing_ok=True)

    entry = {
        "id": vid,
        "name": name.strip() or f"Voice {vid}",
        "language": language,
        "reference_text": reference_text.strip(),
        "filename": wav_name,
        "audio_url": f"/api/files/voices/{wav_name}",
        "duration": dur,
        "created_at": _now_iso(),
    }
    voices = load_voices()
    voices.insert(0, entry)
    save_voices(voices)
    return entry


@app.delete("/api/voices/{voice_id}")
def remove_voice_profile(voice_id: str):
    voices = load_voices()
    kept = []
    for v in voices:
        if v.get("id") == voice_id:
            (VOICES_DIR / v["filename"]).unlink(missing_ok=True)
        else:
            kept.append(v)
    save_voices(kept)
    return {"deleted": voice_id}


# --- TTS ---

@app.post("/api/tts/generate")
async def tts_generate(req: TTSRequest):
    try:
        final_path, meta = await _run_tts_engine(
            engine=req.engine,
            text=req.text,
            language=req.language,
            voice=req.voice,
            voice_profile_id=req.voice_profile_id,
            style_prompt=req.style_prompt,
            exaggeration=req.exaggeration,
            cfg_weight=req.cfg_weight,
            temperature=req.temperature,
            speed=req.speed,
            pitch_semitones=req.pitch_semitones,
            fx_preset=req.fx_preset,
            normalize_lufs=req.normalize_lufs,
            seed=req.seed,
            output_format=req.output_format,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("TTS generation failed")
        raise HTTPException(status_code=500, detail=str(exc))

    item_id = uuid.uuid4().hex[:12]
    record = {
        "id": item_id,
        "type": "tts",
        "engine": req.engine,
        "language": req.language,
        "voice": req.voice or req.voice_profile_id or "default",
        "text": req.text[:300],
        "filename": final_path.name,
        "audio_url": f"/api/files/outputs/{final_path.name}",
        "duration": round(float(meta.get("duration", 0.0)), 2),
        "created_at": _now_iso(),
    }
    append_history(record)
    return record


# --- Prompt-to-Speech ---

@app.post("/api/prompt-to-speech")
async def prompt_to_speech(req: PromptToSpeechRequest):
    try:
        if req.script_provider == "direct":
            script = req.prompt.strip()
        else:
            res = await asyncio.to_thread(
                generate_speech_script,
                prompt=req.prompt,
                provider=req.script_provider,
                language=req.language,
                tone=req.tone,
                multi_speaker=req.multi_speaker,
            )
            script = res["script"]

        audio_record = None
        if req.generate_audio and script:
            multi_cfg = None
            if req.multi_speaker and req.tts_engine.startswith("gemini"):
                multi_cfg = [
                    {"speaker": "Speaker 1", "voice": req.voice or "Kore"},
                    {"speaker": "Speaker 2", "voice": req.speaker2_voice or "Puck"},
                ]
            style = req.voice_description or f"Speak in a {req.tone} style."
            final_path, meta = await _run_tts_engine(
                engine=req.tts_engine,
                text=script,
                language=req.language,
                voice=req.voice,
                voice_profile_id=req.voice_profile_id,
                style_prompt=style,
                exaggeration=0.55,
                cfg_weight=0.5,
                temperature=0.8,
                speed=1.0,
                pitch_semitones=0.0,
                fx_preset="none",
                normalize_lufs=True,
                seed=None,
                output_format="wav",
                multi_speaker=multi_cfg,
            )
            audio_record = {
                "id": uuid.uuid4().hex[:12],
                "type": "prompt-to-speech",
                "engine": req.tts_engine,
                "language": req.language,
                "voice": req.voice or "default",
                "text": script[:300],
                "filename": final_path.name,
                "audio_url": f"/api/files/outputs/{final_path.name}",
                "duration": round(float(meta.get("duration", 0.0)), 2),
                "created_at": _now_iso(),
            }
            append_history(audio_record)

        return {"script": script, "audio": audio_record}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Prompt-to-speech failed")
        raise HTTPException(status_code=500, detail=str(exc))


# --- Voice Conversion (Voice-to-Voice) ---

@app.post("/api/voice-conversion")
async def voice_conversion(
    source_file: UploadFile = File(...),
    target_voice_id: str | None = Form(None),
    target_file: UploadFile | None = File(None),
):
    src_up = await save_validated_upload(source_file, UPLOADS_DIR, allow_video=False)
    src_wav = UPLOADS_DIR / f"vc_src_{uuid.uuid4().hex[:8]}.wav"
    tgt_up = None
    tgt_wav = None
    out_wav = OUTPUTS_DIR / f"vc_{uuid.uuid4().hex[:10]}.wav"

    try:
        await asyncio.to_thread(convert_audio_file, src_up, src_wav)
        target_path = _resolve_voice_audio(target_voice_id)
        if target_file is not None and target_file.filename:
            tgt_up = await save_validated_upload(target_file, UPLOADS_DIR, allow_video=False)
            tgt_wav = UPLOADS_DIR / f"vc_tgt_{uuid.uuid4().hex[:8]}.wav"
            await asyncio.to_thread(convert_audio_file, tgt_up, tgt_wav)
            target_path = str(tgt_wav)

        meta = await asyncio.to_thread(
            chatterbox_manager.convert_voice,
            source_audio_path=str(src_wav),
            target_voice_path=target_path,
            output_path=out_wav,
        )
    except Exception as exc:
        logger.exception("Voice conversion failed")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        src_up.unlink(missing_ok=True)
        src_wav.unlink(missing_ok=True)
        if tgt_up:
            tgt_up.unlink(missing_ok=True)
        if tgt_wav:
            tgt_wav.unlink(missing_ok=True)

    record = {
        "id": uuid.uuid4().hex[:12],
        "type": "voice-conversion",
        "engine": "chatterbox-vc",
        "language": "auto",
        "voice": target_voice_id or "default",
        "text": f"Converted {source_file.filename or 'audio'}",
        "filename": out_wav.name,
        "audio_url": f"/api/files/outputs/{out_wav.name}",
        "duration": round(float(meta.get("duration", 0.0)), 2),
        "created_at": _now_iso(),
    }
    append_history(record)
    return record


# --- Speech-to-Text (STT) ---

@app.post("/api/stt/transcribe")
async def stt_transcribe(
    file: UploadFile = File(...),
    engine: str = Form("whisper-base"),
    language: str = Form("auto"),
    task: str = Form("transcribe"),
    word_timestamps: bool = Form(False),
    gemini_mode: str = Form("transcribe"),
    target_language: str = Form("English"),
):
    up_path = await save_validated_upload(file, UPLOADS_DIR, allow_video=True)
    try:
        if engine.startswith("whisper-"):
            size = engine.replace("whisper-", "")
            res = await asyncio.to_thread(
                local_stt_manager.transcribe_whisper,
                up_path,
                model_size=size,
                language=language,
                task=task,
                word_timestamps=word_timestamps,
            )
        elif engine == "parakeet-v3":
            res = await asyncio.to_thread(local_stt_manager.transcribe_parakeet, up_path)
        elif engine == "groq-whisper-turbo":
            res = await asyncio.to_thread(
                groq_transcribe,
                up_path,
                model="whisper-large-v3-turbo",
                language=language,
            )
        elif engine == "groq-whisper":
            res = await asyncio.to_thread(
                groq_transcribe,
                up_path,
                model="whisper-large-v3",
                language=language,
            )
        elif engine == "gemini-audio":
            res = await asyncio.to_thread(
                gemini_transcribe,
                up_path,
                language=language,
                mode=gemini_mode,
                target_language=target_language,
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported STT engine: {engine}")
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("STT failed")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        up_path.unlink(missing_ok=True)


# --- Multi-Speaker Story / Podcast Stitcher ---

@app.post("/api/story/render")
async def render_story(req: StoryRenderRequest):
    if not req.lines:
        raise HTTPException(status_code=400, detail="Add at least one line to render.")

    part_paths: list[Path] = []
    try:
        for line in req.lines:
            if not line.text.strip():
                continue
            p, _ = await _run_tts_engine(
                engine=line.engine,
                text=line.text.strip(),
                language=line.language,
                voice=line.voice,
                voice_profile_id=line.voice_profile_id,
                style_prompt=line.style_prompt,
                exaggeration=0.5,
                cfg_weight=0.5,
                temperature=0.8,
                speed=1.0,
                pitch_semitones=0.0,
                fx_preset="none",
                normalize_lufs=False,
                seed=None,
                output_format="wav",
            )
            part_paths.append(p)

        ext = req.output_format if req.output_format in ("wav", "mp3", "flac") else "wav"
        stitched_path = OUTPUTS_DIR / f"story_{uuid.uuid4().hex[:10]}.{ext}"
        res = await asyncio.to_thread(
            stitch_audio_segments,
            part_paths,
            stitched_path,
            gap_ms=req.gap_ms,
            normalize_lufs=req.normalize_lufs,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Story render failed")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        for p in part_paths:
            p.unlink(missing_ok=True)

    record = {
        "id": uuid.uuid4().hex[:12],
        "type": "story",
        "engine": "multi-track",
        "language": "multi",
        "voice": f"{len(req.lines)} lines",
        "text": f"Story: {req.title}",
        "filename": stitched_path.name,
        "audio_url": f"/api/files/outputs/{stitched_path.name}",
        "duration": round(float(res["duration"]), 2),
        "created_at": _now_iso(),
    }
    append_history(record)
    return record


# --- Audio Effects & Mastering ---

@app.post("/api/audio/effects")
async def process_audio_effects(
    file: UploadFile = File(...),
    speed: float = Form(1.0),
    pitch_semitones: float = Form(0.0),
    preset: str = Form("warm_podcast"),
    normalize_lufs: bool = Form(True),
    trim_silence: bool = Form(False),
    output_format: str = Form("wav"),
):
    speed = max(0.5, min(2.0, speed))
    pitch_semitones = max(-12.0, min(12.0, pitch_semitones))
    up_path = await save_validated_upload(file, UPLOADS_DIR, allow_video=False)
    ext = output_format if output_format in ("wav", "mp3", "flac") else "wav"
    out_path = OUTPUTS_DIR / f"fx_{uuid.uuid4().hex[:10]}.{ext}"
    try:
        res = await asyncio.to_thread(
            apply_audio_effects,
            up_path,
            out_path,
            speed=speed,
            pitch_semitones=pitch_semitones,
            preset=preset,
            normalize_lufs=normalize_lufs,
            trim_silence=trim_silence,
        )
    except Exception as exc:
        logger.exception("Audio FX failed")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        up_path.unlink(missing_ok=True)

    record = {
        "id": uuid.uuid4().hex[:12],
        "type": "fx",
        "engine": f"fx-{preset}",
        "language": "-",
        "voice": f"speed {speed}x / pitch {pitch_semitones:+.1f}st",
        "text": f"Mastered: {file.filename or 'audio'}",
        "filename": out_path.name,
        "audio_url": f"/api/files/outputs/{out_path.name}",
        "duration": round(float(res["duration"]), 2),
        "created_at": _now_iso(),
    }
    append_history(record)
    return record


# --- History & File Serving ---

@app.get("/api/history")
def get_history():
    return {"items": load_history()}


@app.delete("/api/history/{item_id}")
def remove_history(item_id: str):
    items = load_history()
    for item in items:
        if item.get("id") == item_id and item.get("filename"):
            (OUTPUTS_DIR / item["filename"]).unlink(missing_ok=True)
    updated = delete_history_item(item_id)
    return {"items": updated}


@app.get("/api/files/{folder}/{filename}")
def serve_file(folder: str, filename: str, download: bool = False):
    validate_safe_filename(filename)
    folder_map = {"outputs": OUTPUTS_DIR, "voices": VOICES_DIR}
    base = folder_map.get(folder)
    if not base:
        raise HTTPException(status_code=404, detail="Invalid folder")
    target = (base / filename).resolve()
    if not target.is_relative_to(base.resolve()) or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if download:
        return FileResponse(target, filename=filename, media_type="application/octet-stream")
    return FileResponse(target)


@app.post("/api/files/open-outputs")
def open_outputs_folder():
    import platform
    import subprocess

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        sys_name = platform.system()
        if sys_name == "Windows":
            os.startfile(str(OUTPUTS_DIR))  # type: ignore[attr-defined]
        elif sys_name == "Darwin":
            subprocess.Popen(["open", str(OUTPUTS_DIR)])
        else:
            subprocess.Popen(["xdg-open", str(OUTPUTS_DIR)])
        return {"opened": True, "path": str(OUTPUTS_DIR)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not open folder: {exc}")


# --- Voicebox Bridge ---

@app.get("/api/voicebox/status")
def vb_status():
    return voicebox_bridge.is_running()


@app.post("/api/voicebox/start")
def vb_start():
    return voicebox_bridge.start()


@app.post("/api/voicebox/stop")
def vb_stop():
    return voicebox_bridge.stop()


# --- Unknown /api/* fallback (consistent in both API-only and SPA modes) ---

@app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def api_not_found(rest: str):
    raise HTTPException(status_code=404, detail="API route not found")


# --- Serve Built Frontend SPA ---

FRONTEND_DIST = STUDIO_DIR / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST.resolve()):
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
