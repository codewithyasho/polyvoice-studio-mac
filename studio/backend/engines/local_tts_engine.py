"""Local & Neural TTS engines for macOS (Apple Silicon MPS/MLX + Kokoro + MMS-TTS + Edge-TTS)."""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .device import get_torch_device, mlx_available
from .text_chunker import split_text_for_tts

logger = logging.getLogger(__name__)

KOKORO_VOICES = [
    {"id": "af_heart", "name": "Heart (US Female)", "lang": "en", "kokoro_lang": "a"},
    {"id": "af_bella", "name": "Bella (US Female)", "lang": "en", "kokoro_lang": "a"},
    {"id": "af_nova", "name": "Nova (US Female)", "lang": "en", "kokoro_lang": "a"},
    {"id": "af_sarah", "name": "Sarah (US Female)", "lang": "en", "kokoro_lang": "a"},
    {"id": "am_adam", "name": "Adam (US Male)", "lang": "en", "kokoro_lang": "a"},
    {"id": "am_michael", "name": "Michael (US Male)", "lang": "en", "kokoro_lang": "a"},
    {"id": "am_fenrir", "name": "Fenrir (US Male)", "lang": "en", "kokoro_lang": "a"},
    {"id": "bf_emma", "name": "Emma (UK Female)", "lang": "en", "kokoro_lang": "b"},
    {"id": "bm_george", "name": "George (UK Male)", "lang": "en", "kokoro_lang": "b"},
    {"id": "hf_alpha", "name": "Alpha (Hindi Female)", "lang": "hi", "kokoro_lang": "h"},
    {"id": "hf_beta", "name": "Beta (Hindi Female)", "lang": "hi", "kokoro_lang": "h"},
    {"id": "hm_omega", "name": "Omega (Hindi Male)", "lang": "hi", "kokoro_lang": "h"},
    {"id": "hm_psi", "name": "Psi (Hindi Male)", "lang": "hi", "kokoro_lang": "h"},
]

MMS_MODELS = {
    "mr": "facebook/mms-tts-mar",
    "hi": "facebook/mms-tts-hin",
    "en": "facebook/mms-tts-eng",
}

EDGE_VOICES = [
    {"id": "mr-IN-AarohiNeural", "name": "Aarohi (Marathi Female)", "lang": "mr", "gender": "Female"},
    {"id": "mr-IN-ManoharNeural", "name": "Manohar (Marathi Male)", "lang": "mr", "gender": "Male"},
    {"id": "hi-IN-SwaraNeural", "name": "Swara (Hindi Female)", "lang": "hi", "gender": "Female"},
    {"id": "hi-IN-MadhurNeural", "name": "Madhur (Hindi Male)", "lang": "hi", "gender": "Male"},
    {"id": "en-IN-NeerjaExpressiveNeural", "name": "Neerja Expressive (Indian EN Female)", "lang": "en", "gender": "Female"},
    {"id": "en-IN-NeerjaNeural", "name": "Neerja (Indian EN Female)", "lang": "en", "gender": "Female"},
    {"id": "en-IN-PrabhatNeural", "name": "Prabhat (Indian EN Male)", "lang": "en", "gender": "Male"},
    {"id": "en-US-AvaMultilingualNeural", "name": "Ava Multilingual (US Female)", "lang": "en", "gender": "Female"},
    {"id": "en-US-AndrewMultilingualNeural", "name": "Andrew Multilingual (US Male)", "lang": "en", "gender": "Male"},
    {"id": "en-US-AriaNeural", "name": "Aria (US Female)", "lang": "en", "gender": "Female"},
    {"id": "en-US-GuyNeural", "name": "Guy (US Male)", "lang": "en", "gender": "Male"},
    {"id": "en-GB-SoniaNeural", "name": "Sonia (UK Female)", "lang": "en", "gender": "Female"},
    {"id": "en-GB-RyanNeural", "name": "Ryan (UK Male)", "lang": "en", "gender": "Male"},
]

QWEN_CUSTOM_SPEAKERS = [
    {"id": "Vivian", "name": "Vivian (Warm Female)", "lang": "en"},
    {"id": "Serena", "name": "Serena (Clear Female)", "lang": "en"},
    {"id": "Ryan", "name": "Ryan (Natural Male)", "lang": "en"},
    {"id": "Aiden", "name": "Aiden (Energetic Male)", "lang": "en"},
    {"id": "Uncle_Fu", "name": "Uncle Fu (Deep Male)", "lang": "zh"},
    {"id": "Dylan", "name": "Dylan (Beijing Male)", "lang": "zh"},
    {"id": "Eric", "name": "Eric (Sichuan Male)", "lang": "zh"},
    {"id": "Ono_Anna", "name": "Ono Anna (Japanese Female)", "lang": "ja"},
    {"id": "Sohee", "name": "Sohee (Korean Female)", "lang": "ko"},
]


class LocalTTSManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._kokoro_pipelines: dict[str, Any] = {}
        self._mms_cache: dict[str, tuple[Any, Any, str]] = {}
        self._qwen_vd_model: Any = None
        self._qwen_cv_model: Any = None
        self._qwen_mlx_vd: Any = None
        self._qwen_mlx_cv: Any = None

    def synthesize_kokoro(
        self,
        text: str,
        output_path: Path,
        voice: str = "af_heart",
        speed: float = 1.0,
    ) -> dict[str, Any]:
        from kokoro import KPipeline

        voice_meta = next((v for v in KOKORO_VOICES if v["id"] == voice), KOKORO_VOICES[0])
        lang_code = voice_meta["kokoro_lang"]

        with self._lock:
            if lang_code not in self._kokoro_pipelines:
                logger.info("Loading Kokoro KPipeline (lang=%s)...", lang_code)
                self._kokoro_pipelines[lang_code] = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M")
            pipeline = self._kokoro_pipelines[lang_code]

        chunks: list[np.ndarray] = []
        for _gs, _ps, audio in pipeline(text, voice=voice, speed=speed):
            if audio is not None and len(audio) > 0:
                chunks.append(np.asarray(audio, dtype=np.float32))

        if not chunks:
            raise RuntimeError("Kokoro produced empty audio output.")

        full_audio = np.concatenate(chunks)
        sr = 24000
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), full_audio, sr)
        return {"path": str(output_path), "sample_rate": sr, "duration": float(len(full_audio) / sr)}

    def synthesize_mms(
        self,
        text: str,
        output_path: Path,
        language: str = "mr",
    ) -> dict[str, Any]:
        import torch
        from transformers import AutoModelForTextToWaveform, AutoTokenizer

        repo_id = MMS_MODELS.get(language, MMS_MODELS["mr"])
        device = get_torch_device(allow_mps=True)
        with self._lock:
            if repo_id not in self._mms_cache:
                logger.info("Loading MMS-TTS model %s on %s...", repo_id, device)
                tok = AutoTokenizer.from_pretrained(repo_id)
                mdl = AutoModelForTextToWaveform.from_pretrained(repo_id).to(device)
                mdl.eval()
                self._mms_cache[repo_id] = (tok, mdl, device)
            tok, mdl, dev = self._mms_cache[repo_id]

        chunks = split_text_for_tts(text, max_chars=240)
        if not chunks:
            raise ValueError("Input text is empty.")

        sr = int(mdl.config.sampling_rate)
        audio_segments: list[np.ndarray] = []
        with torch.inference_mode():
            for chunk_text, pause_ms in chunks:
                inputs = tok(chunk_text, return_tensors="pt").to(dev)
                if inputs["input_ids"].shape[1] == 0:
                    continue
                out = mdl(**inputs).waveform
                seg = out.squeeze().cpu().numpy().astype(np.float32).reshape(-1)
                if len(seg) > 0:
                    audio_segments.append(seg)
                    if pause_ms > 0:
                        audio_segments.append(np.zeros(int(sr * pause_ms / 1000), dtype=np.float32))

        if not audio_segments:
            raise RuntimeError("MMS-TTS produced empty audio.")
        audio = np.concatenate(audio_segments)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), audio, sr)
        return {"path": str(output_path), "sample_rate": sr, "duration": float(len(audio) / sr)}

    def synthesize_qwen_voice_design(
        self,
        text: str,
        voice_description: str,
        output_path: Path,
        language: str = "en",
    ) -> dict[str, Any]:
        lang_map = {
            "en": "English",
            "zh": "Chinese",
            "ja": "Japanese",
            "ko": "Korean",
            "de": "German",
            "fr": "French",
            "ru": "Russian",
            "pt": "Portuguese",
            "es": "Spanish",
            "it": "Italian",
        }
        qwen_lang = lang_map.get(language, "Auto")
        instruct = voice_description or "A clear, natural studio voice."

        if mlx_available():
            try:
                from mlx_audio.tts.utils import load_model as mlx_load_model
                import mlx.core as mx

                with self._lock:
                    if self._qwen_mlx_vd is None:
                        logger.info("Loading MLX Qwen3 VoiceDesign 1.7B on Apple Metal GPU...")
                        self._qwen_mlx_vd = mlx_load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16")
                    chunks = [
                        np.asarray(getattr(r, "audio", r), dtype=np.float32)
                        for r in self._qwen_mlx_vd.generate(text=text, lang_code=qwen_lang, instruct=instruct)
                    ]
                    mx.clear_cache()
                if chunks:
                    audio = np.concatenate(chunks).reshape(-1)
                    sr = int(getattr(self._qwen_mlx_vd, "sample_rate", 24000))
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(output_path), audio, sr)
                    return {"path": str(output_path), "sample_rate": sr, "duration": float(len(audio) / sr)}
            except Exception as exc:
                logger.warning("MLX Qwen3 VoiceDesign fallback to PyTorch: %s", exc)

        import torch
        from qwen_tts import Qwen3TTSModel

        device = get_torch_device(allow_mps=True)
        with self._lock:
            if self._qwen_vd_model is None:
                logger.info("Loading Qwen3-TTS VoiceDesign 1.7B on %s...", device)
                self._qwen_vd_model = Qwen3TTSModel.from_pretrained(
                    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                    torch_dtype=torch.float32 if device == "cpu" else torch.float16,
                    device_map=None if device == "cpu" else device,
                )
            model = self._qwen_vd_model

        with torch.inference_mode():
            wavs, sr = model.generate_voice_design(text=text, language=qwen_lang, instruct=instruct)
        audio = np.asarray(wavs[0], dtype=np.float32)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), audio, int(sr))
        return {"path": str(output_path), "sample_rate": int(sr), "duration": float(len(audio) / int(sr))}

    def synthesize_qwen_custom(
        self,
        text: str,
        output_path: Path,
        speaker: str = "Vivian",
        language: str = "en",
        instruct: str | None = None,
    ) -> dict[str, Any]:
        lang_map = {"en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean"}
        qwen_lang = lang_map.get(language, "Auto")

        if mlx_available():
            try:
                from mlx_audio.tts.utils import load_model as mlx_load_model
                import mlx.core as mx

                with self._lock:
                    if self._qwen_mlx_cv is None:
                        logger.info("Loading MLX Qwen3 CustomVoice 0.6B on Apple Metal GPU...")
                        self._qwen_mlx_cv = mlx_load_model("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit")
                    gen_kw: dict[str, Any] = {"text": text, "lang_code": qwen_lang, "voice": speaker}
                    if instruct:
                        gen_kw["instruct"] = instruct
                    chunks = [
                        np.asarray(getattr(r, "audio", r), dtype=np.float32)
                        for r in self._qwen_mlx_cv.generate(**gen_kw)
                    ]
                    mx.clear_cache()
                if chunks:
                    audio = np.concatenate(chunks).reshape(-1)
                    sr = int(getattr(self._qwen_mlx_cv, "sample_rate", 24000))
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(output_path), audio, sr)
                    return {"path": str(output_path), "sample_rate": sr, "duration": float(len(audio) / sr)}
            except Exception as exc:
                logger.warning("MLX Qwen3 CustomVoice fallback to PyTorch: %s", exc)

        import torch
        from qwen_tts import Qwen3TTSModel

        device = get_torch_device(allow_mps=True)
        with self._lock:
            if self._qwen_cv_model is None:
                logger.info("Loading Qwen3-TTS CustomVoice 0.6B on %s...", device)
                self._qwen_cv_model = Qwen3TTSModel.from_pretrained(
                    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                    torch_dtype=torch.float32 if device == "cpu" else torch.float16,
                    device_map=None if device == "cpu" else device,
                )
            model = self._qwen_cv_model

        with torch.inference_mode():
            kwargs: dict[str, Any] = {"text": text, "language": qwen_lang, "speaker": speaker}
            if instruct:
                kwargs["instruct"] = instruct
            wavs, sr = model.generate_custom_voice(**kwargs)
        audio = np.asarray(wavs[0], dtype=np.float32)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), audio, int(sr))
        return {"path": str(output_path), "sample_rate": int(sr), "duration": float(len(audio) / int(sr))}

    async def synthesize_edge(
        self,
        text: str,
        output_path: Path,
        voice: str = "mr-IN-AarohiNeural",
        rate: str = "+0%",
        pitch: str = "+0Hz",
    ) -> dict[str, Any]:
        import edge_tts
        from .audio_studio import convert_audio_file, probe_duration

        output_path.parent.mkdir(parents=True, exist_ok=True)
        mp3_tmp = output_path.with_suffix(".edge_tmp.mp3")
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
        await communicate.save(str(mp3_tmp))

        if output_path.suffix.lower() != ".mp3":
            await asyncio.to_thread(convert_audio_file, mp3_tmp, output_path)
            mp3_tmp.unlink(missing_ok=True)
        else:
            mp3_tmp.replace(output_path)

        dur = await asyncio.to_thread(probe_duration, output_path)
        return {"path": str(output_path), "sample_rate": 24000, "duration": dur}


local_tts_manager = LocalTTSManager()
