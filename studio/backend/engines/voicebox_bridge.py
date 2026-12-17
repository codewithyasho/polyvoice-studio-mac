"""Bridge to manage and interact with the local Voicebox server on macOS (port 17493)."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from ..config import VOICEBOX_DIR

logger = logging.getLogger(__name__)

VOICEBOX_URL = "http://127.0.0.1:17493"


class VoiceboxBridge:
    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None

    def is_running(self) -> dict[str, Any]:
        try:
            r = httpx.get(f"{VOICEBOX_URL}/health", timeout=1.5)
            if r.status_code == 200:
                return {"running": True, "url": VOICEBOX_URL, "health": r.json()}
        except Exception:
            pass
        return {"running": False, "url": VOICEBOX_URL}

    def start(self) -> dict[str, Any]:
        status = self.is_running()
        if status["running"]:
            return status

        backend_venv_py = VOICEBOX_DIR / "backend" / "venv" / "bin" / "python"
        py_exe = str(backend_venv_py if backend_venv_py.exists() else Path(sys.executable))

        log_path = VOICEBOX_DIR / "backend" / "voicebox_server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "ab")
        self._proc = subprocess.Popen(
            [py_exe, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "17493"],
            cwd=str(VOICEBOX_DIR),
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        return {"starting": True, "pid": self._proc.pid, "url": VOICEBOX_URL}

    def stop(self) -> dict[str, Any]:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            self._proc = None
            return {"stopped": True}
        return {"stopped": False}


voicebox_bridge = VoiceboxBridge()
