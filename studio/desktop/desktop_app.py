"""PolyVoice Studio Native macOS Desktop App (Cocoa WKWebView via pywebview)."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import httpx
import webview

STUDIO_URL = "http://127.0.0.1:7860"


def find_workspace_root() -> Path:
    candidates: list[Path] = []
    if env_root := os.environ.get("POLYVOICE_ROOT"):
        candidates.append(Path(env_root))
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        # Handle both .../PolyVoice Studio.app/Contents/MacOS/PolyVoice Studio and flat binary
        candidates.extend([exe_dir, exe_dir.parent, exe_dir.parent.parent, exe_dir.parent.parent.parent, exe_dir.parent.parent.parent.parent])
    else:
        candidates.append(Path(__file__).resolve().parent.parent.parent)
    candidates.append(Path.cwd())
    candidates.append(Path.home() / "polyvoice-studio-mac")
    candidates.append(Path.home() / "Desktop" / "polyvoice-studio-mac")

    for c in candidates:
        if (c / "studio" / "backend" / "main.py").is_file():
            return c
    raise FileNotFoundError("Could not locate PolyVoice Studio workspace (studio/backend/main.py).")


def _is_backend_up() -> bool:
    try:
        r = httpx.get(f"{STUDIO_URL}/api/health", timeout=1.2)
        return r.status_code == 200
    except Exception:
        return False


def _splash_html() -> str:
    return """<!doctype html>
<html>
  <body style="margin:0;background:#020617;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,sans-serif;display:flex;align-items:center;justify-content:center;height:100vh;flex-direction:column;gap:14px;">
    <div style="width:56px;height:56px;border-radius:16px;background:linear-gradient(135deg,#4f46e5,#7c3aed);display:flex;align-items:center;justify-content:center;font-weight:700;font-size:22px;color:#fff;box-shadow:0 12px 30px rgba(79,70,229,0.35);">PV</div>
    <div style="font-size:20px;font-weight:600;">PolyVoice Studio (macOS)</div>
    <div style="font-size:13px;color:#94a3b8;">Starting Apple Silicon MLX & local voice engines on 127.0.0.1:7860...</div>
  </body>
</html>"""


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    root_dir = find_workspace_root()
    proc_holder: dict[str, subprocess.Popen[bytes] | None] = {"proc": None}

    already_up = _is_backend_up()
    window = webview.create_window(
        "PolyVoice Studio — macOS Apple Silicon Voice AI",
        STUDIO_URL if already_up else None,
        html=None if already_up else _splash_html(),
        width=1380,
        height=880,
        min_size=(1060, 700),
        background_color="#020617",
    )

    def _boot_and_load() -> None:
        if not _is_backend_up():
            venv_py = root_dir / "repos" / "voicebox" / "backend" / "venv" / "bin" / "python"
            py_exe = str(venv_py if venv_py.is_file() else Path(sys.executable))
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root_dir)
            env["HF_HUB_DISABLE_XET"] = "1"
            env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
            proc_holder["proc"] = subprocess.Popen(
                [py_exe, "-m", "uvicorn", "studio.backend.main:app", "--host", "127.0.0.1", "--port", "7860"],
                cwd=str(root_dir),
                env=env,
            )
            for _ in range(90):
                if _is_backend_up():
                    break
                time.sleep(0.5)
        window.load_url(STUDIO_URL)

    gui_backend = "cocoa" if platform.system() == "Darwin" else None
    try:
        if already_up:
            webview.start(gui=gui_backend)
        else:
            webview.start(_boot_and_load, gui=gui_backend)
    finally:
        proc = proc_holder["proc"]
        if proc is not None and proc.poll() is None:
            proc.terminate()


if __name__ == "__main__":
    main()
