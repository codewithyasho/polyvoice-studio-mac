"""Apple Silicon (M1/M2/M3/M4), MLX, and Metal/MPS hardware detection helpers."""

from __future__ import annotations

import importlib.util
import platform
import subprocess
from typing import Any


def is_macos() -> bool:
    return platform.system() == "Darwin"


def is_apple_silicon() -> bool:
    return is_macos() and platform.machine() == "arm64"


def has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def mlx_available() -> bool:
    if not is_apple_silicon():
        return False
    return has_package("mlx") and has_package("mlx_audio")


def mps_available() -> bool:
    try:
        import torch

        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


def get_torch_device(*, allow_mps: bool = True) -> str:
    try:
        import torch

        if allow_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def get_mac_chip_name() -> str:
    if not is_macos():
        return f"{platform.system()} ({platform.machine()})"
    try:
        res = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return f"macOS ({platform.machine()})"


def accelerator_summary() -> dict[str, Any]:
    mlx = mlx_available()
    mps = mps_available()
    if mlx:
        backend = "Apple Silicon MLX + Metal"
    elif mps:
        backend = "Apple Metal (MPS)"
    else:
        backend = "CPU"
    return {
        "chip": get_mac_chip_name(),
        "apple_silicon": is_apple_silicon(),
        "mlx_available": mlx,
        "mps_available": mps,
        "mlx_whisper": is_apple_silicon() and has_package("mlx_whisper"),
        "parakeet_mlx": is_apple_silicon() and has_package("parakeet_mlx"),
        "active_backend": backend,
    }
