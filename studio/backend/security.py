"""Security helpers: localhost origin guard, safe uploads, and log redaction."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path

from fastapi import HTTPException, Request, UploadFile
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm", ".opus", ".caf"}
ALLOWED_MEDIA_EXTS = ALLOWED_AUDIO_EXTS | {".mp4", ".mov", ".mkv", ".avi"}

ALLOWED_LOCAL_ORIGINS = {
    "http://127.0.0.1:7860",
    "http://localhost:7860",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "null",
}

_SECRET_PATTERN = re.compile(
    r"(gsk_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|hf_[A-Za-z0-9]{10,})"
)


class SecretRedactingFilter(logging.Filter):
    """Redact API keys/tokens if they ever appear in log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub("[REDACTED_KEY]", record.msg)
        if record.args:
            record.args = tuple(
                _SECRET_PATTERN.sub("[REDACTED_KEY]", a) if isinstance(a, str) else a
                for a in record.args
            )
        return True


def install_log_redaction() -> None:
    root = logging.getLogger()
    for handler in root.handlers:
        handler.addFilter(SecretRedactingFilter())


class LocalhostOriginGuardMiddleware(BaseHTTPMiddleware):
    """Block cross-site browser requests from untrusted external origins."""

    async def dispatch(self, request: Request, call_next):
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin and origin not in ALLOWED_LOCAL_ORIGINS:
                return JSONResponse(
                    status_code=403,
                    content={"detail": f"Blocked cross-origin mutating request from '{origin}'."},
                )
        return await call_next(request)


async def save_validated_upload(
    upload: UploadFile,
    dest_dir: Path,
    *,
    allow_video: bool = False,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Path:
    """Stream an upload to disk while enforcing extension allowlist and size cap."""
    ext = Path(upload.filename or "audio.wav").suffix.lower() or ".wav"
    allowed = ALLOWED_MEDIA_EXTS if allow_video else ALLOWED_AUDIO_EXTS
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(allowed))}",
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{uuid.uuid4().hex[:12]}{ext}"
    total = 0
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum size limit of {max_bytes // (1024 * 1024)} MB.",
                    )
                out.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    if total == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return dest


def validate_safe_filename(filename: str) -> str:
    """Ensure filename is a single clean basename without traversal characters."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return filename
