"""
Platform detection for backend selection.
"""

import logging
import os
import platform
import re
import subprocess
from functools import lru_cache
from typing import Literal

logger = logging.getLogger(__name__)


def is_apple_silicon() -> bool:
    """
    Check if running on Apple Silicon (arm64 macOS).

    Returns:
        True if on Apple Silicon, False otherwise
    """
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def is_intel_mac() -> bool:
    """Check if running on Intel (x86_64) macOS, where torch stops at 2.2.2."""
    return platform.system() == "Darwin" and platform.machine() == "x86_64"


_xpu_warned: set[str] = set()


def _warn_xpu_once(message: str, exc: Exception) -> None:
    """Log an unexpected XPU detection failure once per distinct message, since detection runs on every /health poll."""
    key = f"{message}{exc}"
    if key not in _xpu_warned:
        _xpu_warned.add(key)
        logger.warning(message, exc)


def xpu_available() -> bool:
    """Check whether PyTorch can see an Intel XPU (Arc / Data Center GPU).

    PyTorch 2.5+ ships a native ``torch.xpu``. Older builds need Intel
    Extension for PyTorch imported first to register it, so that import is
    attempted but not required.
    """
    try:
        import torch
    except ImportError:
        return False
    try:
        import intel_extension_for_pytorch  # noqa: F401 -- side-effect import enables XPU on older torch
    except ImportError:
        pass
    except Exception as exc:
        _warn_xpu_once("Intel Extension for PyTorch failed to load: %s", exc)
    try:
        return bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    except Exception as exc:
        _warn_xpu_once("XPU availability check failed: %s", exc)
        return False


@lru_cache(maxsize=1)
def is_amd_gpu_windows() -> bool:
    """
    Check if the primary GPU on Windows is an AMD Radeon card.

    Uses WMI to query Win32_VideoController, with a fallback to
    torch.cuda.get_device_name(0) if WMI is unavailable.  This is
    useful for deciding whether the ROCm backend is appropriate.

    Result is cached since it shells out to PowerShell and the GPU
    does not change at runtime — safe to call from the health path.

    Returns:
        True if an AMD GPU is detected on Windows, False otherwise.
    """
    if platform.system() != "Windows":
        return False

    # Primary method: WMI query for AMD adapters
    try:
        result = subprocess.run(
            [
                "powershell",
                "-Command",
                "Get-CimInstance Win32_VideoController | "
                "Where-Object {$_.AdapterCompatibility -like '*AMD*' -or "
                "$_.AdapterCompatibility -like '*Advanced Micro Devices*'} | "
                "Measure-Object | Select-Object -ExpandProperty Count",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        if int(result.stdout.strip()) > 0:
            return True
    except Exception:
        pass

    # Fallback: torch.cuda.get_device_name(0) (works for ROCm/HIP too)
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            if "Radeon" in name or "AMD" in name:
                return True
    except Exception:
        pass

    return False


# Platform tokens for which we actually build and publish downloadable GPU
# server assets. Anything else must not be offered a download (it would 404).
SUPPORTED_GPU_ASSET_PLATFORMS = ("linux-x86_64", "windows-x86_64")


@lru_cache(maxsize=1)
def is_amd_rocm_capable() -> bool:
    """Whether this host can run the downloadable ROCm backend.

    Decides whether to offer the ROCm backend download in the UI, so it must
    work before ROCm torch is installed (can't rely on torch.version.hip).

    Windows: reuse the WMI/torch AMD probe. Linux: /dev/kfd is created by the
    amdgpu kernel driver whenever ROCm compute is available — the same gate the
    Docker entrypoint and setup recipe use. Gated on a platform we publish
    assets for so unsupported arches (e.g. linux-arm64) aren't offered a 404.
    """
    if server_asset_platform() not in SUPPORTED_GPU_ASSET_PLATFORMS:
        return False
    system = platform.system()
    if system == "Windows":
        return is_amd_gpu_windows()
    if system == "Linux":
        return os.path.exists("/dev/kfd")
    return False


_CUDA_ARCH = re.compile(r"(sm|compute)_(\d+)([a-z]*)")


def cuda_arch_supported(major: int, minor: int, arch_list: list[str]) -> bool:
    """Whether a CUDA build compiled for ``arch_list`` can run on compute capability ``major.minor``.

    ``arch_list`` is ``torch.cuda.get_arch_list()``. A GPU is covered by
    SASS for its own major version at an equal or lower minor (``sm_80`` runs
    on 8.6), or by PTX for any equal or lower capability (``compute_90`` is
    JIT-compiled on 12.0). Arch-specific entries (``sm_90a``, ``compute_90a``)
    run only on their exact capability. An empty list can't be judged and counts as
    supported.
    """
    if not arch_list:
        return True
    capability = major * 10 + minor
    for entry in arch_list:
        match = _CUDA_ARCH.fullmatch(entry)
        if not match:
            continue
        kind, number, suffix = match.group(1), int(match.group(2)), match.group(3)
        if suffix:
            if number == capability:
                return True
        elif kind == "sm":
            if number // 10 == major and number <= capability:
                return True
        elif number <= capability:
            return True
    return False


_GFX_NAME = re.compile(r"\bgfx[0-9a-f]+(?:-[0-9a-z]+)*")


def rocminfo_gpu_archs(rocminfo_output: str) -> list[str]:
    """GPU architectures named in ``rocminfo`` output, in order, without duplicates.

    ROCm 6.3+ also lists generic ISA targets such as ``gfx10-1-generic`` and
    ``gfx11-generic``. They aren't devices, so they're skipped; read as
    ``gfx10`` or ``gfx11`` they looked older than every real GPU.
    """
    archs: list[str] = []
    for name in _GFX_NAME.findall(rocminfo_output.lower()):
        if "generic" in name or "-" in name or name in archs:
            continue
        archs.append(name)
    return archs


def hsa_gfx_override(archs: list[str]) -> str | None:
    """The ``HSA_OVERRIDE_GFX_VERSION`` to set for these GPUs, or None to set none.

    10.3.0 lets RDNA 2 parts without their own kernels (gfx1031-gfx1036, the
    RX 6000 series and recent iGPUs) run the gfx1030 kernels. The override
    applies to every GPU in the process, so it's skipped when it would break
    another one: RDNA 1 (gfx101x, RX 5000 series) isn't ISA-compatible with
    gfx1030 and page-faults the GPU (#1398), and RDNA 3/4 (gfx11xx, gfx12xx)
    have native kernels that the override would replace (#1123).
    """
    if not any(a.startswith("gfx103") for a in archs):
        return None
    if any(a.startswith(("gfx101", "gfx11", "gfx12")) for a in archs):
        return None
    return "10.3.0"


def server_asset_platform() -> str:
    """Platform token identifying which downloadable GPU server assets to fetch.

    Windows and Linux ROCm/CUDA builds are distinct binaries published as
    separate release assets, so the download URL must be qualified by platform.
    Only the platforms that ship a downloadable GPU backend are meaningful here
    (macOS uses MLX/Metal and has no CUDA/ROCm server to download).
    """
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
    return f"{platform.system().lower()}-{arch}"


def get_backend_type() -> Literal["mlx", "pytorch"]:
    """
    Detect the best backend for the current platform.

    Returns:
        "mlx" on Apple Silicon (if MLX is available and functional), "pytorch" otherwise
    """
    if is_apple_silicon():
        try:
            import mlx.core  # noqa: F401 — triggers native lib loading
            return "mlx"
        except (ImportError, OSError, RuntimeError):
            # MLX not installed, or native libraries failed to load inside a
            # PyInstaller bundle (OSError on missing .dylib / .metallib).
            # Fall through to PyTorch.
            return "pytorch"
    return "pytorch"
