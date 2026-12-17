"""Configuration and persistent settings for PolyVoice Studio (macOS Edition)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# Allow MPS unsupported ops to fall back cleanly on Apple Silicon
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

STUDIO_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = STUDIO_DIR.parent
REPOS_DIR = WORKSPACE_DIR / "repos"
CHATTERBOX_SRC_DIR = REPOS_DIR / "chatterbox" / "src"
VOICEBOX_DIR = REPOS_DIR / "voicebox"

DATA_DIR = STUDIO_DIR / "data"
OUTPUTS_DIR = DATA_DIR / "outputs"
VOICES_DIR = DATA_DIR / "voices"
UPLOADS_DIR = DATA_DIR / "uploads"
HISTORY_FILE = DATA_DIR / "history.json"
VOICES_INDEX_FILE = DATA_DIR / "voices.json"
SETTINGS_FILE = DATA_DIR / "settings.json"

for _d in (DATA_DIR, OUTPUTS_DIR, VOICES_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def get_settings() -> dict[str, str]:
    saved = _load_json(SETTINGS_FILE, {})
    return {
        "groq_api_key": saved.get("groq_api_key") or os.environ.get("GROQ_API_KEY", ""),
        "gemini_api_key": (
            saved.get("gemini_api_key")
            or os.environ.get("GEMINI_API_KEY", "")
            or os.environ.get("GOOGLE_API_KEY", "")
        ),
        "hf_token": saved.get("hf_token") or os.environ.get("HF_TOKEN", ""),
    }


def save_settings(updates: dict[str, str | None]) -> dict[str, str]:
    current = _load_json(SETTINGS_FILE, {})
    for key in ("groq_api_key", "gemini_api_key", "hf_token"):
        if key in updates and updates[key] is not None:
            val = updates[key].strip()
            if val:
                current[key] = val
            else:
                current.pop(key, None)
    _save_json(SETTINGS_FILE, current)
    if current.get("hf_token"):
        os.environ["HF_TOKEN"] = current["hf_token"]
    return get_settings()


def mask_key(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def load_history() -> list[dict[str, Any]]:
    return _load_json(HISTORY_FILE, [])


def append_history(entry: dict[str, Any]) -> list[dict[str, Any]]:
    items = load_history()
    items.insert(0, entry)
    items = items[:200]
    _save_json(HISTORY_FILE, items)
    return items


def delete_history_item(item_id: str) -> list[dict[str, Any]]:
    items = [item for item in load_history() if item.get("id") != item_id]
    _save_json(HISTORY_FILE, items)
    return items


def load_voices() -> list[dict[str, Any]]:
    return _load_json(VOICES_INDEX_FILE, [])


def save_voices(voices: list[dict[str, Any]]) -> None:
    _save_json(VOICES_INDEX_FILE, voices)
