"""Cloud Voice AI engines: Google Gemini (TTS, STT, Script Director) & Groq (TTS, Whisper STT, LLM)."""

from __future__ import annotations

import logging
import subprocess
import wave
from pathlib import Path
from typing import Any

from ..config import get_settings
from .stt_engine import segments_to_srt, segments_to_vtt

logger = logging.getLogger(__name__)

GEMINI_VOICES = [
    {"id": "Kore", "name": "Kore (Firm, Clear)", "style": "Firm"},
    {"id": "Puck", "name": "Puck (Upbeat, Energetic)", "style": "Upbeat"},
    {"id": "Charon", "name": "Charon (Informative, Calm)", "style": "Informative"},
    {"id": "Fenrir", "name": "Fenrir (Excitable, Bold)", "style": "Excitable"},
    {"id": "Aoede", "name": "Aoede (Breezy, Natural)", "style": "Breezy"},
    {"id": "Zephyr", "name": "Zephyr (Bright, Warm)", "style": "Bright"},
    {"id": "Leda", "name": "Leda (Youthful, Expressive)", "style": "Youthful"},
    {"id": "Orus", "name": "Orus (Firm, Narrator)", "style": "Firm"},
    {"id": "Sulafat", "name": "Sulafat (Warm, Storytelling)", "style": "Warm"},
    {"id": "Achernar", "name": "Achernar (Soft, Gentle)", "style": "Soft"},
]

GROQ_TTS_MODELS = [
    {
        "id": "canopylabs/orpheus-v1-english",
        "name": "Orpheus v1 English (Groq)",
        "voices": ["autumn", "diana", "hannah", "austin", "daniel", "troy"],
    },
    {
        "id": "canopylabs/orpheus-arabic-saudi",
        "name": "Orpheus Arabic Saudi (Groq)",
        "voices": ["fahad", "sultan", "lulwa", "noura"],
    },
]


def _require_gemini_key() -> str:
    key = get_settings().get("gemini_api_key", "").strip()
    if not key:
        raise ValueError("Gemini API key is not configured. Add it in Settings -> API Keys.")
    return key


def _require_groq_key() -> str:
    key = get_settings().get("groq_api_key", "").strip()
    if not key:
        raise ValueError("Groq API key is not configured. Add it in Settings -> API Keys.")
    return key


def gemini_tts(
    text: str,
    output_path: Path,
    voice: str = "Kore",
    model: str = "gemini-2.5-flash-preview-tts",
    style_prompt: str = "",
    multi_speaker: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_require_gemini_key())
    contents = f"{style_prompt.strip()}\n\n{text}".strip() if style_prompt and style_prompt.strip() else text

    if multi_speaker and len(multi_speaker) >= 2:
        speaker_configs = [
            types.SpeakerVoiceConfig(
                speaker=sp["speaker"],
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=sp["voice"])
                ),
            )
            for sp in multi_speaker[:2]
        ]
        speech_cfg = types.SpeechConfig(
            multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                speaker_voice_configs=speaker_configs
            )
        )
    else:
        speech_cfg = types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=speech_cfg,
        ),
    )

    audio_bytes = None
    for cand in getattr(response, "candidates", []) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                audio_bytes = inline.data
                break
        if audio_bytes:
            break

    if not audio_bytes:
        raise RuntimeError("Gemini TTS did not return audio bytes.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(audio_bytes)

    duration = len(audio_bytes) / (24000 * 2)
    return {"path": str(output_path), "sample_rate": 24000, "duration": float(duration)}


def gemini_transcribe(
    audio_path: Path,
    language: str = "auto",
    mode: str = "transcribe",
    target_language: str = "English",
) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_require_gemini_key())
    wav_tmp = audio_path.with_suffix(".gemini.mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(wav_tmp)],
        capture_output=True,
        check=True,
    )
    try:
        audio_bytes = wav_tmp.read_bytes()
    finally:
        wav_tmp.unlink(missing_ok=True)

    lang_hint = f"The primary spoken language is {language}." if language and language != "auto" else "Detect the spoken language automatically (could be English, Hindi, Marathi, or mixed)."
    if mode == "translate":
        instruction = (
            f"Listen carefully to this audio. {lang_hint} "
            f"First provide the exact transcript in the original script, then provide a natural translation into {target_language}."
        )
    elif mode == "summarize":
        instruction = (
            f"Listen carefully to this audio. {lang_hint} "
            "Provide an accurate verbatim transcript followed by a concise bullet-point summary."
        )
    else:
        instruction = (
            f"Transcribe this audio accurately verbatim in its original script (e.g., Devanagari for Marathi/Hindi, Latin for English). "
            f"{lang_hint} Return only the clean transcription."
        )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
            instruction,
        ],
    )
    text = (response.text or "").strip()
    return {
        "text": text,
        "language": language,
        "segments": [{"start": 0.0, "end": 0.0, "text": text}] if text else [],
        "srt": "",
        "vtt": "",
        "engine": "gemini-2.5-flash",
    }


def groq_tts(
    text: str,
    output_path: Path,
    model: str = "canopylabs/orpheus-v1-english",
    voice: str = "autumn",
) -> dict[str, Any]:
    from groq import Groq
    from .audio_studio import probe_duration

    client = Groq(api_key=_require_groq_key())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    response = client.audio.speech.create(
        model=model,
        voice=voice,
        input=text,
        response_format="wav",
    )
    response.write_to_file(str(output_path))
    dur = probe_duration(output_path)
    return {"path": str(output_path), "sample_rate": 24000, "duration": dur}


def groq_transcribe(
    audio_path: Path,
    model: str = "whisper-large-v3-turbo",
    language: str | None = None,
) -> dict[str, Any]:
    from groq import Groq

    client = Groq(api_key=_require_groq_key())
    mp3_tmp = audio_path.with_suffix(".groq.mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(mp3_tmp)],
        capture_output=True,
        check=True,
    )
    try:
        with open(mp3_tmp, "rb") as f:
            kwargs: dict[str, Any] = {
                "file": (mp3_tmp.name, f.read()),
                "model": model,
                "response_format": "verbose_json",
                "timestamp_granularities": ["segment"],
            }
            if language and language != "auto":
                kwargs["language"] = language
            result = client.audio.transcriptions.create(**kwargs)
    finally:
        mp3_tmp.unlink(missing_ok=True)

    raw_segments = getattr(result, "segments", None) or []
    segments = [
        {
            "start": round(float(seg.get("start", 0.0) if isinstance(seg, dict) else getattr(seg, "start", 0.0)), 3),
            "end": round(float(seg.get("end", 0.0) if isinstance(seg, dict) else getattr(seg, "end", 0.0)), 3),
            "text": (seg.get("text", "") if isinstance(seg, dict) else getattr(seg, "text", "")).strip(),
        }
        for seg in raw_segments
    ]
    text = (getattr(result, "text", "") or "").strip()
    return {
        "text": text,
        "language": getattr(result, "language", language or "unknown"),
        "duration": round(float(getattr(result, "duration", 0.0) or 0.0), 2),
        "segments": segments,
        "srt": segments_to_srt(segments),
        "vtt": segments_to_vtt(segments),
        "engine": f"groq-{model}",
    }


def generate_speech_script(
    prompt: str,
    provider: str = "gemini",
    language: str = "mr",
    tone: str = "natural and engaging",
    multi_speaker: bool = False,
) -> dict[str, Any]:
    lang_names = {"en": "English", "hi": "Hindi (written in Devanagari script)", "mr": "Marathi (written in Devanagari script)"}
    target_lang = lang_names.get(language, language)

    if multi_speaker:
        system = (
            f"You are an expert voice scriptwriter. Write a natural spoken dialogue in {target_lang} "
            f"with tone '{tone}'. Format strictly as lines starting with 'Speaker 1:' and 'Speaker 2:' "
            "with no stage directions or markdown."
        )
    else:
        system = (
            f"You are an expert voice scriptwriter. Write clean, natural spoken text in {target_lang} "
            f"with tone '{tone}'. Return ONLY the exact words to be spoken aloud—no titles, no markdown, no stage notes."
        )

    if provider == "groq":
        from groq import Groq

        client = Groq(api_key=_require_groq_key())
        comp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=900,
        )
        script = (comp.choices[0].message.content or "").strip()
    else:
        from google import genai

        client = genai.Client(api_key=_require_gemini_key())
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"{system}\n\nUser request: {prompt}",
        )
        script = (resp.text or "").strip()

    return {"script": script, "provider": provider, "language": language}
