"""Compatibility helpers for platform-specific PyTorch device APIs."""

from types import SimpleNamespace
from typing import Any

from .platform_detect import is_apple_silicon, is_intel_mac


def install_intel_mac_xpu_compat(torch_module: Any) -> bool:
    """Add the unavailable XPU probe missing from Intel macOS PyTorch wheels.

    Intel macOS is pinned to PyTorch 2.2.x, whose module has no ``torch.xpu``.
    Transformers versions used by Voicebox include direct ``torch.xpu`` probes
    that bypass their guarded availability helper. Expose only the probe those
    call sites need, and report XPU as unavailable on this CPU-only platform.
    """
    if not is_intel_mac() or hasattr(torch_module, "xpu"):
        return False

    torch_module.xpu = SimpleNamespace(is_available=lambda: False)
    return True


def is_mps_available(torch_module: Any) -> bool:
    """Return MPS availability only on Apple Silicon macOS.

    Some Intel macOS/PyTorch combinations report MPS as available even though
    the machine cannot run Apple Silicon MPS kernels.
    """
    if not is_apple_silicon():
        return False

    mps_backend = getattr(getattr(torch_module, "backends", None), "mps", None)
    return bool(mps_backend and mps_backend.is_available())
