"""Lightweight security, validation, and API contract tests (CI-safe, no model weights needed)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from studio.backend.config import mask_key
from studio.backend.main import app

client = TestClient(app)


def test_health_and_catalog_endpoints():
    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert "keys" in body

    c = client.get("/api/catalog")
    assert c.status_code == 200
    cat = c.json()
    engine_ids = {e["id"] for e in cat["tts_engines"]}
    assert {"chatterbox-v3", "mms-tts", "kokoro", "edge-tts", "gemini-flash-tts", "groq-orpheus"} <= engine_ids
    lang_codes = {l["code"] for l in cat["languages"]}
    assert {"en", "hi", "mr"} <= lang_codes


def test_security_origin_guard_blocks_external_post():
    r = client.post(
        "/api/settings",
        headers={"Origin": "https://evil.example"},
        json={"groq_api_key": "gsk_should_block"},
    )
    assert r.status_code == 403


def test_security_path_traversal_blocked():
    r = client.get("/api/files/outputs/..%2Fsettings.json")
    assert r.status_code in (400, 404)


def test_security_upload_extension_and_empty_rejected():
    r_ext = client.post(
        "/api/stt/transcribe",
        files={"file": ("malware.exe", b"MZ1234", "application/octet-stream")},
        data={"engine": "whisper-tiny"},
    )
    assert r_ext.status_code == 400

    r_empty = client.post(
        "/api/stt/transcribe",
        files={"file": ("empty.wav", b"", "audio/wav")},
        data={"engine": "whisper-tiny"},
    )
    assert r_empty.status_code == 400


def test_validation_bounds_enforced():
    r = client.post(
        "/api/tts/generate",
        json={"text": "hello", "engine": "kokoro", "speed": 50.0},
    )
    assert r.status_code == 422


def test_unknown_api_route_returns_404_json():
    r = client.get("/api/nonexistent_route_xyz")
    assert r.status_code == 404
    assert r.json()["detail"] == "API route not found"


def test_key_masking_never_exposes_secret():
    masked = mask_key("gsk_1234567890abcdef")
    assert masked == "gsk_...cdef"
    assert "1234567890" not in masked


def test_long_marathi_text_chunker():
    from studio.backend.engines.text_chunker import split_text_for_tts

    para = "नमस्कार व्यापारी मंडळी! पहाटे चार वाजताचा मंडीचा लिलाव असो, एकाच वेळी समोर उभे असलेले वीस ग्राहक असोत. " * 15
    long_text = f"{para}\n\n{para}"
    chunks = split_text_for_tts(long_text, max_chars=210)
    assert len(chunks) > 5
    assert all(0 < len(c) <= 210 for c, _ in chunks)
    assert chunks[-1][1] == 0
