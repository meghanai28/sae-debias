"""Device selection and run-environment metadata, so every command runs on any machine.

`pick_device("auto")` prefers CUDA (NVIDIA, incl. Colab), then Apple MPS, then CPU.
Pass "cuda", "mps" or "cpu" to force one (an unavailable choice raises a clear error).
`environment_info()` is written into every run log so results from different machines
are never mixed silently (`summarize` warns when they are).
"""

from __future__ import annotations

import platform
import sys
from typing import Dict

import torch

DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


def pick_device(preferred: str = "auto") -> str:
    preferred = preferred.lower()
    if preferred not in DEVICE_CHOICES:
        raise ValueError(f"device must be one of {DEVICE_CHOICES}, got {preferred!r}")
    cuda_ok = torch.cuda.is_available()
    mps_ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if preferred == "auto":
        return "cuda" if cuda_ok else "mps" if mps_ok else "cpu"
    if preferred == "cuda" and not cuda_ok:
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False. Install a CUDA build of "
                           "PyTorch (RTX 50-series needs CUDA 12.8+ wheels) or use --device auto.")
    if preferred == "mps" and not mps_ok:
        raise RuntimeError("MPS requested but not available (Apple Silicon + macOS 12.3+ required).")
    return preferred


def environment_info(device: str) -> Dict[str, str]:
    """Machine/software fingerprint stored in each run log."""
    if device == "cuda":
        name = torch.cuda.get_device_name(0)
    elif device == "mps":
        name = f"Apple MPS ({platform.machine()})"
    else:
        name = f"CPU ({platform.processor() or platform.machine()})"
    return {
        "device": device,
        "device_name": name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
