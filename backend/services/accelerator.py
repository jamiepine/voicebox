"""
Accelerator self-test with automatic CPU fallback.

At server startup every accelerator the process can see (CUDA, ROCm, Intel
XPU, DirectML, Apple MPS, MLX) gets a short self-test: a capability check
(compute capability against the build's arch list, bf16 support, free VRAM)
followed by a tiny matmul that must return the right answer. Each probe runs
in a daemon thread under a timeout, so a wedged driver cannot hang startup.

A device whose self-test failed is never handed to an engine:
:func:`backend.backends.base.get_torch_device` asks :func:`blocked_reason`
and falls through to CPU. The structured result is served by ``/health``
and ``/system/accelerator`` so the app can explain the fallback and suggest
a fix.

Overrides, strongest first:
  1. ``VOICEBOX_FORCE_CPU=1`` (documented escape hatch, see backends/base.py)
  2. ``VOICEBOX_DEVICE=auto|cpu|cuda|xpu|directml|mps|mlx``
  3. the persisted ``device_preference`` generation setting
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Callable, Optional

from ..utils.gpu_runtime_guard import runtime_failure

logger = logging.getLogger(__name__)

DEVICE_ENV_VAR = "VOICEBOX_DEVICE"
FORCE_CPU_ENV_VAR = "VOICEBOX_FORCE_CPU"
DEVICE_PREFERENCES = ("auto", "cpu", "cuda", "xpu", "directml", "mps", "mlx")

# Probe budget per device. Generous because the first CUDA call also pays for
# context creation and, on a cold driver, PTX JIT.
PROBE_TIMEOUT_SECONDS = 30.0

# Rough working set of the default model (Qwen3-TTS 1.7B in bf16). Below this
# the GPU is still usable for smaller engines, so it is a warning, not a fail.
DEFAULT_MODEL_VRAM_MB = 4096

_PROBE_SIZE = 64
_PROBE_EXPECTED = float(_PROBE_SIZE**3)

# Torch device kinds in auto-selection order (mirrors get_torch_device).
TORCH_KINDS = ("cuda", "xpu", "directml", "mps")


@dataclass
class SelfTestResult:
    kind: str  # cuda | rocm | xpu | directml | mps | mlx
    device: str  # torch/mlx device this result gates: cuda | xpu | directml | mps | mlx
    name: Optional[str] = None
    status: str = "pending"  # pending | passed | failed
    reason_code: Optional[str] = None
    reason: Optional[str] = None
    suggested_fix: Optional[str] = None
    duration_ms: Optional[float] = None
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, str]] = field(default_factory=list)


class ProbeFailure(Exception):
    def __init__(self, code: str, reason: str, fix: Optional[str] = None):
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.fix = fix


class _ProbeTimeout(Exception):
    pass


_lock = threading.Lock()
_done = threading.Event()
_started = False
_results: dict[str, SelfTestResult] = {}
_checked_at: Optional[str] = None
_settings_preference = "auto"


# -- preference --------------------------------------------------------------


def _normalize_preference(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip().lower()
    if value == "rocm":
        value = "cuda"  # ROCm builds expose the GPU through torch.cuda
    return value if value in DEVICE_PREFERENCES else None


def set_settings_preference(value: Optional[str]) -> None:
    """Record the persisted ``device_preference`` setting."""
    global _settings_preference
    _settings_preference = _normalize_preference(value) or "auto"


def get_preference() -> tuple[str, str]:
    """Return ``(preference, source)``; source is force_cpu_env, env, settings or default."""
    if os.environ.get(FORCE_CPU_ENV_VAR, "").strip() == "1":
        return "cpu", "force_cpu_env"
    raw = os.environ.get(DEVICE_ENV_VAR)
    if raw and raw.strip():
        pref = _normalize_preference(raw)
        if pref is None:
            logger.warning("Ignoring %s=%r; expected one of %s", DEVICE_ENV_VAR, raw, ", ".join(DEVICE_PREFERENCES))
        else:
            return pref, "env"
    if _settings_preference != "auto":
        return _settings_preference, "settings"
    return "auto", "default"


# -- error classification ----------------------------------------------------


def _classify_runtime_error(exc: BaseException, label: str) -> ProbeFailure:
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    lowered = message.lower()
    if "out of memory" in lowered or type(exc).__name__ == "OutOfMemoryError":
        return ProbeFailure(
            "probe_oom",
            f"{label} ran out of memory during the self-test ({message}).",
            "Close other apps that use the GPU (games, other AI tools), then run the self-test again.",
        )
    if "no kernel image" in lowered or "invalid device function" in lowered or "not compiled" in lowered:
        return ProbeFailure(
            "unsupported_arch",
            f"{label} has no compiled kernels in this build ({message}).",
            "Your GPU architecture is not supported by the installed GPU backend. Update the GPU backend in Settings → GPU; if it still fails, Voicebox keeps running on CPU.",
        )
    if "driver" in lowered:
        return ProbeFailure(
            "driver_error",
            f"{label} driver error during the self-test ({message}).",
            "Update your GPU driver to the latest version, then restart Voicebox.",
        )
    return ProbeFailure(
        "op_failed",
        f"{label} failed a basic compute test ({message}).",
        "Update your GPU driver and restart Voicebox. Set the device to CPU in Settings to silence this check.",
    )


def _check_result(value: float, label: str) -> None:
    if abs(float(value) - _PROBE_EXPECTED) > 1e-3 * _PROBE_EXPECTED:
        raise ProbeFailure(
            "wrong_result",
            f"{label} returned a wrong result in the self-test (got {value}, expected {_PROBE_EXPECTED:.0f}).",
            "Update your GPU driver and restart Voicebox.",
        )


# -- detection ---------------------------------------------------------------


def _backend_variant() -> str:
    return (os.environ.get("VOICEBOX_BACKEND_VARIANT") or "").strip().lower()


def _detect_torch_candidates() -> list[SelfTestResult]:
    """List torch accelerators worth probing; never raises."""
    found: list[SelfTestResult] = []
    try:
        import torch
    except Exception as exc:  # broken install: nothing to probe, CPU it is
        logger.warning("Accelerator detection: torch import failed: %s", exc)
        return found

    version = getattr(torch, "version", None)
    hip = getattr(version, "hip", None)
    built_cuda = getattr(version, "cuda", None)
    kind = "rocm" if hip else "cuda"
    try:
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    if cuda_ok:
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = None
        found.append(SelfTestResult(kind=kind, device="cuda", name=name))
    elif (built_cuda or hip) and (_backend_variant() in ("cuda", "rocm") or (hip and runtime_failure())):
        # The user installed a GPU backend but torch cannot see the device:
        # that is the "driver missing" case the self-test must surface.
        found.append(SelfTestResult(kind=kind, device="cuda"))

    from ..utils.platform_detect import xpu_available

    if xpu_available():
        try:
            name = torch.xpu.get_device_name(0)
        except Exception:
            name = "Intel GPU"
        found.append(SelfTestResult(kind="xpu", device="xpu", name=name))

    try:
        import torch_directml

        if torch_directml.device_count() > 0:
            try:
                name = torch_directml.device_name(0)
            except Exception:
                name = "DirectML GPU"
            found.append(SelfTestResult(kind="directml", device="directml", name=name))
    except Exception:
        pass

    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            found.append(SelfTestResult(kind="mps", device="mps", name="Apple Silicon"))
    except Exception:
        pass
    return found


def _detect_candidates() -> list[SelfTestResult]:
    found = _detect_torch_candidates()
    try:
        from ..utils.platform_detect import get_backend_type

        if get_backend_type() == "mlx":
            found.append(SelfTestResult(kind="mlx", device="mlx", name="Apple Silicon (MLX)"))
    except Exception:
        pass
    return found


# -- probes ------------------------------------------------------------------


# Device ISAs each LLVM generic target runs on (AMDGPUUsage, "Generic Processor
# Versions"). A build that ships only gfx11-generic has kernels for RDNA 3 but
# none for an RDNA 1 card.
_ROCM_GENERIC_TARGETS = {
    "gfx9-generic": {"gfx900", "gfx902", "gfx904", "gfx906", "gfx909", "gfx90c"},
    "gfx9-4-generic": {"gfx942", "gfx950"},
    "gfx10-1-generic": {"gfx1010", "gfx1011", "gfx1012", "gfx1013"},
    "gfx10-3-generic": {"gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036"},
    "gfx11-generic": {
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1153",
        "gfx1154",
    },
    "gfx11-7-generic": {"gfx1170", "gfx1171", "gfx1172"},
    "gfx12-generic": {"gfx1200", "gfx1201"},
    "gfx12-5-generic": {"gfx1250", "gfx1251"},
    "gfx13-generic": {"gfx1310"},
}


def _target_features(target_id: str) -> tuple[str, dict[str, str]]:
    """Split a ROCm target id like ``gfx90a:sramecc+:xnack-`` into its ISA and feature modes."""
    name, *features = target_id.split(":")
    return name, {f[:-1]: f[-1] for f in features if f[-1:] in ("+", "-")}


def _rocm_arch_covered(device: str, arch_list: list[str]) -> bool:
    """Whether a build compiled for ``arch_list`` has kernels that run on ``device``.

    ``device`` is the full ``gcnArchName``. A target that sets a feature mode
    (``xnack-``) only runs on a device in that mode; an unset feature runs on
    either. A generic target this table doesn't know yet is given the benefit
    of the doubt, so a newer ROCm build never sends a GPU it supports to CPU.
    """
    arch, device_features = _target_features(device)
    for target in arch_list:
        name, features = _target_features(target)
        if any(device_features.get(f, mode) != mode for f, mode in features.items()):
            continue
        if name == arch:
            return True
        if name.endswith("-generic"):
            covered = _ROCM_GENERIC_TARGETS.get(name)
            if covered is None or arch in covered:
                return True
    return False


def _check_rocm_arch(gcn_arch: str, result: SelfTestResult) -> None:
    """Fail before any kernel launch when the ROCm build has no kernels for ``gcn_arch``.

    On CUDA a missing arch is a catchable "no kernel image" error. On ROCm the
    first kernel launch can instead page-fault the GPU and abort the whole
    process (HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION on RDNA 1, #1398), so
    the matmul probe below never gets to fall back to CPU.
    """
    import torch

    try:
        arch_list = list(torch.cuda.get_arch_list() or [])
    except Exception:
        arch_list = []
    result.details["arch_list"] = arch_list
    if not arch_list or _rocm_arch_covered(gcn_arch, arch_list):
        return
    arch = gcn_arch.split(":")[0]
    if arch.startswith("gfx101"):
        reason = (
            f"AMD RX 5000-series GPUs ({gcn_arch}, RDNA 1) aren't supported by the ROCm backend "
            f"(built for {', '.join(arch_list)})."
        )
    else:
        reason = f"GPU architecture {gcn_arch} isn't supported by this ROCm build (built for {', '.join(arch_list)})."
    if _rocm_arch_covered(arch, arch_list):
        reason += " The build has kernels for this GPU only in another XNACK/SRAMECC mode."
    # ROCR_VISIBLE_DEVICES also hides the GPU from rocminfo, so the startup
    # HSA override is then chosen for the remaining GPU alone.
    visible_var = "HIP_VISIBLE_DEVICES" if platform.system() == "Windows" else "ROCR_VISIBLE_DEVICES"
    raise ProbeFailure(
        "unsupported_arch",
        reason,
        "Voicebox runs on CPU on this GPU. If the machine has another, supported AMD GPU, "
        f"set {visible_var} to its index before starting Voicebox.",
    )


def _probe_cuda(result: SelfTestResult) -> None:
    import torch

    rocm = result.kind == "rocm"
    label = "ROCm GPU" if rocm else "CUDA GPU"
    crashed = runtime_failure() if rocm else None
    if crashed is not None:
        if crashed.exit_code is not None:
            result.details["runtime_exit_code"] = crashed.exit_code
        raise ProbeFailure(crashed.code, crashed.reason, crashed.fix)
    if not torch.cuda.is_available():
        if rocm:
            raise ProbeFailure(
                "driver_missing",
                "ROCm driver not found: the ROCm backend is installed but no AMD GPU is visible to it.",
                "Install or update the AMD GPU driver (Adrenalin on Windows, amdgpu with ROCm on Linux), then restart Voicebox.",
            )
        raise ProbeFailure(
            "driver_missing",
            "NVIDIA driver not found: the CUDA backend is installed but no CUDA GPU is visible to it.",
            "Install or update the NVIDIA driver to one that supports CUDA 12.8, then restart Voicebox.",
        )

    if not rocm:
        from ..utils.platform_detect import cuda_arch_supported

        major, minor = torch.cuda.get_device_capability(0)
        result.details["compute_capability"] = f"{major}.{minor}"
        try:
            arch_list = list(torch.cuda.get_arch_list() or [])
        except Exception:
            arch_list = []
        result.details["arch_list"] = arch_list
        sm_archs = sorted(int(a[3:]) for a in arch_list if a.startswith("sm_") and a[3:].isdigit())
        if not cuda_arch_supported(major, minor, arch_list):
            cc = major * 10 + minor
            if sm_archs and cc < sm_archs[0]:
                fix = (
                    "This GPU is older than the oldest architecture the bundled CUDA build supports "
                    f"(sm_{sm_archs[0]}). Voicebox runs on CPU on this machine."
                )
            else:
                fix = "Update the CUDA backend in Settings → GPU to get a build with kernels for this GPU."
            raise ProbeFailure(
                "unsupported_arch",
                f"GPU compute capability {major}.{minor} isn't supported by this CUDA build "
                f"(built for {', '.join(arch_list)}).",
                fix,
            )
    else:
        try:
            gcn_arch = torch.cuda.get_device_properties(0).gcnArchName
        except Exception:
            gcn_arch = None
        if gcn_arch:
            result.details["gcn_arch"] = gcn_arch
            _check_rocm_arch(gcn_arch, result)

    try:
        result.details["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        result.details["bf16_supported"] = None

    try:
        free, total = torch.cuda.mem_get_info(0)
        free_mb, total_mb = free / 1024 / 1024, total / 1024 / 1024
        result.details["vram_free_mb"] = round(free_mb)
        result.details["vram_total_mb"] = round(total_mb)
        if free_mb < DEFAULT_MODEL_VRAM_MB:
            result.warnings.append(
                {
                    "code": "low_vram",
                    "message": (
                        f"Only {free_mb:.0f} MB of GPU memory is free; the default model needs about "
                        f"{DEFAULT_MODEL_VRAM_MB} MB. Use a smaller model (Qwen 0.6B, Kokoro) or close other GPU apps."
                    ),
                }
            )
    except Exception:
        pass

    try:
        x = torch.ones((_PROBE_SIZE, _PROBE_SIZE), device="cuda")
        value = (x @ x).sum().item()
        torch.cuda.synchronize()
    except ProbeFailure:
        raise
    except Exception as exc:
        raise _classify_runtime_error(exc, label) from exc
    _check_result(value, label)


def _probe_xpu(result: SelfTestResult) -> None:
    import torch

    label = "Intel GPU"
    try:
        x = torch.ones((_PROBE_SIZE, _PROBE_SIZE), device="xpu")
        value = (x @ x).sum().item()
    except Exception as exc:
        raise _classify_runtime_error(exc, label) from exc
    try:
        result.details["vram_total_mb"] = round(torch.xpu.get_device_properties(0).total_memory / 1024 / 1024)
    except Exception:
        pass
    _check_result(value, label)


def _probe_directml(result: SelfTestResult) -> None:
    import torch
    import torch_directml

    label = "DirectML GPU"
    try:
        dev = torch_directml.device(0)
        x = torch.ones((_PROBE_SIZE, _PROBE_SIZE)).to(dev)
        value = (x @ x).sum().item()
    except Exception as exc:
        raise _classify_runtime_error(exc, label) from exc
    _check_result(value, label)


def _probe_mps(result: SelfTestResult) -> None:
    import torch

    label = "Apple GPU (MPS)"
    if not torch.backends.mps.is_available():
        raise ProbeFailure(
            "driver_missing",
            "Metal Performance Shaders are not available on this Mac.",
            "Update macOS to 14 or newer, then restart Voicebox.",
        )
    result.details["bf16_supported"] = None
    try:
        x = torch.ones((_PROBE_SIZE, _PROBE_SIZE), device="mps")
        value = (x @ x).sum().item()
    except Exception as exc:
        raise _classify_runtime_error(exc, label) from exc
    _check_result(value, label)


def _probe_mlx(result: SelfTestResult) -> None:
    label = "Apple GPU (MLX)"

    try:
        import mlx.core as mx

        # A private GPU stream on this probe thread: explicitly the GPU even if
        # an earlier fallback made CPU the default, and no state shared with the
        # MLX worker thread, so a hung probe can't block model loads or
        # generation, and queued inference can't eat the probe's deadline.
        with mx.stream(mx.new_stream(mx.gpu)):
            x = mx.ones((_PROBE_SIZE, _PROBE_SIZE))
            y = mx.sum(x @ x)
            mx.eval(y)
            value = y.item()
    except Exception as exc:
        raise _classify_runtime_error(exc, label) from exc
    _check_result(value, label)


_PROBES: dict[str, Callable[[SelfTestResult], None]] = {
    "cuda": _probe_cuda,
    "xpu": _probe_xpu,
    "directml": _probe_directml,
    "mps": _probe_mps,
    "mlx": _probe_mlx,
}


def _run_with_timeout(fn: Callable[[], None], timeout: float) -> None:
    box: dict[str, BaseException] = {}

    def target() -> None:
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 -- re-raised on the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=target, name="accelerator-probe", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise _ProbeTimeout()
    if "error" in box:
        raise box["error"]


def _probe(result: SelfTestResult, timeout: float) -> SelfTestResult:
    started = time.perf_counter()
    try:
        _run_with_timeout(lambda: _PROBES[result.device](result), timeout)
        result.status = "passed"
    except ProbeFailure as failure:
        result.status = "failed"
        result.reason_code, result.reason, result.suggested_fix = failure.code, failure.reason, failure.fix
    except _ProbeTimeout:
        result.status = "failed"
        result.reason_code = "timeout"
        result.reason = f"The {result.kind.upper()} self-test did not finish within {timeout:.0f} seconds."
        result.suggested_fix = "The GPU driver may be hung. Restart your computer or update the GPU driver."
    except Exception as exc:  # anything unexpected inside a probe is a GPU we can't trust
        failure = _classify_runtime_error(exc, result.kind.upper())
        result.status = "failed"
        result.reason_code, result.reason, result.suggested_fix = failure.code, failure.reason, failure.fix
    result.duration_ms = round((time.perf_counter() - started) * 1000, 1)
    if result.status == "passed":
        logger.info("Accelerator self-test passed: %s (%s) in %.0f ms", result.kind, result.name, result.duration_ms)
    else:
        logger.warning(
            "Accelerator self-test FAILED for %s (%s): %s -- falling back to CPU", result.kind, result.name, result.reason
        )
    return result


def mlx_device_wanted() -> str:
    """``gpu`` or ``cpu`` for MLX, from the preference and the MLX self-test."""
    preference, _source = get_preference()
    if preference not in ("auto", "mlx"):
        return "cpu"
    with _lock:
        result = _results.get("mlx")
    if result is not None and result.status == "failed":
        return "cpu"
    return "gpu"


def apply_mlx_device() -> None:
    """Point MLX's default device at GPU or CPU. Call on the MLX worker thread.

    MLX engines don't go through get_torch_device, so their loaders call this
    before each load to honour the device preference and the self-test. Like
    blocked_reason, it waits for an in-flight startup self-test.
    """
    try:
        import mlx.core as mx
    except Exception:
        return
    if _started:
        _done.wait(PROBE_TIMEOUT_SECONDS + 5)
    wanted = mlx_device_wanted()
    try:
        mx.set_default_device(mx.gpu if wanted == "gpu" else mx.cpu)
        if wanted == "cpu":
            logger.warning("MLX default device set to CPU (preference or failed self-test)")
    except Exception as exc:
        logger.warning("Could not set the MLX default device: %s", exc)


# -- public API --------------------------------------------------------------


def run_self_test(timeout: float = PROBE_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Probe every detected accelerator, replacing earlier results. Blocking."""
    global _started, _checked_at
    with _lock:
        _started = True
        _done.clear()
    try:
        candidates = [] if get_preference()[0] == "cpu" else _detect_candidates()
        # Publish the detected devices as pending so /health can name them
        # without touching the driver while the probes run.
        with _lock:
            _results.clear()
            _results.update({c.device: SelfTestResult(**asdict(c)) for c in candidates})
        results = {c.device: _probe(c, timeout) for c in candidates}
        with _lock:
            _results.clear()
            _results.update(results)
            _checked_at = datetime.now(UTC).isoformat()
    finally:
        _done.set()
    return get_report()


def start_background_self_test() -> None:
    """Kick off the startup self-test without blocking the event loop."""
    global _started
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=run_self_test, name="accelerator-self-test", daemon=True).start()


def self_test_running() -> bool:
    """True while a self-test is probing devices; callers must not touch the driver then."""
    return _started and not _done.is_set()


def blocked_reason(device: str, wait: float = PROBE_TIMEOUT_SECONDS + 5) -> Optional[str]:
    """Why ``device`` must not be used, or None when it's fine to use.

    Waits for an in-flight self-test so the first model load sees its result.
    Before any self-test has started (scripts, unit tests) nothing is blocked.
    """
    if not _started:
        return None
    if not _done.wait(wait):
        return "accelerator self-test still running"
    with _lock:
        result = _results.get(device)
    if result is not None and result.status == "failed":
        return result.reason or result.reason_code
    return None


def reset() -> None:
    """Forget all results (tests)."""
    global _started, _checked_at, _settings_preference
    with _lock:
        _started = False
        _results.clear()
        _checked_at = None
        _settings_preference = "auto"
        _done.clear()


def _no_accelerator_fix() -> Optional[str]:
    try:
        from ..utils.platform_detect import is_amd_rocm_capable

        if is_amd_rocm_capable() and _backend_variant() != "rocm":
            return "An AMD GPU was found. Install the ROCm backend in Settings → GPU to use it."
    except Exception:
        pass
    if platform.system() != "Darwin" and shutil.which("nvidia-smi") and _backend_variant() != "cuda":
        return "An NVIDIA GPU was found. Install the CUDA backend in Settings → GPU to use it."
    return None


def get_report() -> dict[str, Any]:
    """Structured accelerator state for /health and /system/accelerator."""
    preference, source = get_preference()
    with _lock:
        started = _started
        finished = _done.is_set()
        results = [SelfTestResult(**asdict(r)) for r in _results.values()]
        checked_at = _checked_at

    if started and not finished:
        status = "pending"
    elif not started:
        status = "not_run"
    else:
        status = None

    by_device = {r.device: r for r in results}
    order = ("mlx", *TORCH_KINDS)
    if preference == "cpu":
        order = ()
    elif preference != "auto":
        order = (preference,)

    selected = "cpu"
    primary: Optional[SelfTestResult] = None
    for dev in order:
        r = by_device.get(dev)
        if r is None:
            continue
        if primary is None:
            primary = r
        if r.status == "passed":
            selected, primary = dev, r
            break

    reason_code = reason = fix = None
    if status is None:
        if preference == "cpu":
            status = "skipped"
            reason_code = "forced_cpu"
            reason = (
                f"CPU forced by {FORCE_CPU_ENV_VAR}=1"
                if source == "force_cpu_env"
                else f"CPU forced by {'the ' + DEVICE_ENV_VAR + ' environment variable' if source == 'env' else 'your device setting'}"
            )
        elif primary is None:
            status = "skipped"
            if preference != "auto":
                reason_code = "preference_unavailable"
                reason = f"The requested device '{preference}' is not available on this machine; using CPU."
                fix = "Set the device back to Auto, or install the matching GPU backend in Settings → GPU."
            else:
                reason_code = "no_accelerator"
                reason = "No GPU accelerator was detected; running on CPU."
                fix = _no_accelerator_fix()
        elif primary.status == "passed":
            status = "passed"
        else:
            status = "failed"
            reason_code, reason, fix = primary.reason_code, primary.reason, primary.suggested_fix

    available = [{"kind": r.kind, "device": r.device, "name": r.name} for r in results]
    return {
        "available": available,
        "preference": preference,
        "preference_source": source,
        "selected": selected,
        "selected_name": primary.name if primary and selected != "cpu" else None,
        "fallback_to_cpu": status == "failed",
        "status": status,
        "reason_code": reason_code,
        "reason": reason,
        "suggested_fix": fix,
        "warnings": list(primary.warnings) if primary else [],
        "self_tests": [asdict(r) for r in results],
        "checked_at": checked_at,
    }
