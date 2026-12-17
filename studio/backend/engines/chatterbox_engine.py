"""Chatterbox TTS, Multilingual V2/V3, Turbo, and Voice Conversion (Apple Silicon MLX + PyTorch)."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ..config import CHATTERBOX_SRC_DIR
from .device import is_macos, mlx_available

logger = logging.getLogger(__name__)

if CHATTERBOX_SRC_DIR.exists() and str(CHATTERBOX_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(CHATTERBOX_SRC_DIR))

CHATTERBOX_LANGUAGES = {
    "en": "English",
    "hi": "Hindi (हिन्दी)",
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}

TURBO_TAGS = [
    "[clear throat]",
    "[sigh]",
    "[shush]",
    "[cough]",
    "[groan]",
    "[sniff]",
    "[gasp]",
    "[chuckle]",
    "[laugh]",
]

MLX_CHATTERBOX_REPOS = {
    "multilingual-v2": "mlx-community/chatterbox-multilingual-4bit",
    "english": "mlx-community/chatterbox-4bit",
    "turbo": "mlx-community/chatterbox-turbo-4bit",
}


class ChatterboxManager:
    """Thread-safe manager using MLX Metal GPU on Apple Silicon and PyTorch fallback."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._models: dict[str, Any] = {}
        self._mlx_models: dict[str, Any] = {}

    def _torch_device(self) -> str:
        import torch

        # PyTorch Chatterbox S3Gen uses complex/STFT ops unstable on MPS;
        # Apple Silicon uses MLX Metal GPU above, and PyTorch safely falls back to CPU on macOS.
        if is_macos():
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_with_cpu_map(self, loader_fn):
        import torch

        device = self._torch_device()
        if device == "cpu":
            orig_load = torch.load

            def _cpu_load(*args, **kwargs):
                kwargs.setdefault("map_location", "cpu")
                return orig_load(*args, **kwargs)

            torch.load = _cpu_load
            try:
                model = loader_fn(device)
            finally:
                torch.load = orig_load
        else:
            model = loader_fn(device)

        t3 = getattr(model, "t3", None)
        tfmr = getattr(t3, "tfmr", None) if t3 is not None else None
        if tfmr is not None and hasattr(tfmr, "config") and hasattr(tfmr.config, "_attn_implementation"):
            tfmr.config._attn_implementation = "eager"
            for layer in getattr(tfmr, "layers", []):
                if hasattr(layer, "self_attn"):
                    layer.self_attn._attn_implementation = "eager"

        if device == "cpu":
            for attr in ("t3", "s3gen", "ve"):
                sub = getattr(model, attr, None)
                if sub is not None and hasattr(sub, "float"):
                    sub.float()
        return model

    def _try_mlx_synthesize(
        self,
        *,
        variant: str,
        text: str,
        language: str,
        audio_prompt_path: str | None,
        exaggeration: float,
        cfg_weight: float,
        temperature: float,
        output_path: Path,
    ) -> dict[str, Any] | None:
        if not mlx_available() or variant not in MLX_CHATTERBOX_REPOS:
            return None
        try:
            from mlx_audio.tts.utils import load_model as mlx_load_model
            import mlx.core as mx

            repo_id = MLX_CHATTERBOX_REPOS[variant]
            if variant not in self._mlx_models:
                self._mlx_models.clear()
                logger.info("Loading MLX Chatterbox (%s) on Apple Metal GPU...", repo_id)
                self._mlx_models[variant] = mlx_load_model(repo_id)

            model = self._mlx_models[variant]
            chunks = []
            gen_kwargs: dict[str, Any] = {
                "text": text,
                "temperature": temperature,
            }
            if variant.startswith("multilingual"):
                gen_kwargs["lang_code"] = language
                gen_kwargs["exaggeration"] = exaggeration
                gen_kwargs["cfg_weight"] = cfg_weight
            elif variant == "english":
                gen_kwargs["exaggeration"] = exaggeration
                gen_kwargs["cfg_weight"] = cfg_weight
            if audio_prompt_path:
                gen_kwargs["ref_audio"] = audio_prompt_path

            for res in model.generate(**gen_kwargs):
                audio_arr = getattr(res, "audio", res)
                chunks.append(np.asarray(audio_arr, dtype=np.float32))
            mx.clear_cache()

            if not chunks:
                return None
            audio = np.concatenate(chunks).reshape(-1)
            sr = int(getattr(model, "sample_rate", 24000))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output_path), audio, sr)
            return {
                "path": str(output_path),
                "sample_rate": sr,
                "duration": float(len(audio) / sr),
                "accelerator": "Apple Silicon MLX Metal",
            }
        except Exception as exc:
            logger.warning("MLX Chatterbox fallback to PyTorch: %s", exc)
            return None

    def get_model(self, variant: str) -> Any:
        with self._lock:
            if variant in self._models:
                return self._models[variant]
            if len(self._models) >= 1:
                self._models.clear()

            logger.info("Loading Chatterbox PyTorch variant: %s", variant)
            if variant == "multilingual-v3":
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS

                model = self._load_with_cpu_map(
                    lambda dev: ChatterboxMultilingualTTS.from_pretrained(device=dev, t3_model="v3")
                )
            elif variant == "multilingual-v2":
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS

                model = self._load_with_cpu_map(
                    lambda dev: ChatterboxMultilingualTTS.from_pretrained(device=dev, t3_model="v2")
                )
            elif variant == "english":
                from chatterbox.tts import ChatterboxTTS

                model = self._load_with_cpu_map(lambda dev: ChatterboxTTS.from_pretrained(device=dev))
            elif variant == "turbo":
                from chatterbox.tts_turbo import ChatterboxTurboTTS

                model = self._load_with_cpu_map(lambda dev: ChatterboxTurboTTS.from_pretrained(device=dev))
            elif variant == "vc":
                from chatterbox.models.s3gen import S3Gen
                from chatterbox.vc import ChatterboxVC
                from huggingface_hub import hf_hub_download

                def _load_vc(dev: str):
                    try:
                        s3_pt = hf_hub_download("ResembleAI/chatterbox", "s3gen.pt", local_files_only=True)
                        conds_pt = hf_hub_download("ResembleAI/chatterbox", "conds.pt", local_files_only=True)
                        import torch as _torch

                        map_loc = _torch.device("cpu")
                        states = _torch.load(conds_pt, map_location=map_loc)
                        s3gen = S3Gen()
                        s3gen.load_state_dict(_torch.load(s3_pt, map_location=map_loc, weights_only=True))
                        s3gen.to(dev).eval()
                        return ChatterboxVC(s3gen, dev, ref_dict=states.get("gen"))
                    except Exception:
                        return ChatterboxVC.from_pretrained(device=dev)

                model = self._load_with_cpu_map(_load_vc)
            else:
                raise ValueError(f"Unknown Chatterbox variant: {variant}")

            self._models[variant] = model
            return model

    def loaded_variants(self) -> list[str]:
        return list(set(self._models.keys()) | {f"mlx:{k}" for k in self._mlx_models.keys()})

    def synthesize(
        self,
        text: str,
        output_path: Path,
        variant: str = "multilingual-v3",
        language: str = "en",
        audio_prompt_path: str | None = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        repetition_penalty: float = 1.4,
        seed: int | None = None,
    ) -> dict[str, Any]:
        import random
        import torch

        if seed is not None and seed > 0:
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)

        effective_lang = language
        if variant.startswith("multilingual") and language not in CHATTERBOX_LANGUAGES:
            effective_lang = "hi" if language == "mr" else "en"

        with self._lock:
            mlx_res = self._try_mlx_synthesize(
                variant=variant,
                text=text,
                language=effective_lang,
                audio_prompt_path=audio_prompt_path,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
                output_path=output_path,
            )
            if mlx_res is not None:
                mlx_res["effective_language"] = effective_lang
                return mlx_res

            model = self.get_model(variant)
            with torch.inference_mode():
                if variant.startswith("multilingual"):
                    kwargs: dict[str, Any] = {
                        "language_id": effective_lang,
                        "exaggeration": exaggeration,
                        "cfg_weight": cfg_weight,
                        "temperature": temperature,
                        "repetition_penalty": repetition_penalty,
                    }
                    if audio_prompt_path:
                        kwargs["audio_prompt_path"] = audio_prompt_path
                    wav = model.generate(text, **kwargs)
                elif variant == "turbo":
                    kwargs = {"temperature": temperature, "repetition_penalty": repetition_penalty}
                    if audio_prompt_path:
                        kwargs["audio_prompt_path"] = audio_prompt_path
                    wav = model.generate(text, **kwargs)
                else:
                    kwargs = {
                        "exaggeration": exaggeration,
                        "cfg_weight": cfg_weight,
                        "temperature": temperature,
                        "repetition_penalty": repetition_penalty,
                    }
                    if audio_prompt_path:
                        kwargs["audio_prompt_path"] = audio_prompt_path
                    wav = model.generate(text, **kwargs)

            audio = wav.squeeze().detach().cpu().numpy().astype(np.float32)
            sr = int(getattr(model, "sr", 24000))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), audio, sr)
        return {
            "path": str(output_path),
            "sample_rate": sr,
            "duration": float(len(audio) / sr),
            "effective_language": effective_lang,
        }

    def convert_voice(
        self,
        source_audio_path: str,
        target_voice_path: str | None,
        output_path: Path,
    ) -> dict[str, Any]:
        import torch

        with self._lock:
            model = self.get_model("vc")
            with torch.inference_mode():
                wav = model.generate(audio=source_audio_path, target_voice_path=target_voice_path)
            audio = wav.squeeze().detach().cpu().numpy().astype(np.float32)
            sr = int(getattr(model, "sr", 24000))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), audio, sr)
        return {"path": str(output_path), "sample_rate": sr, "duration": float(len(audio) / sr)}


chatterbox_manager = ChatterboxManager()
