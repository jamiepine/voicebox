"""
Out-of-process check that the ROCm runtime starts before this process touches it.

The first ``torch.cuda`` call on a ROCm build initialises the HIP runtime. When
the bundled runtime can't drive the GPU (an architecture or driver it doesn't
support), that call can crash natively, e.g. an access violation inside
amdhip64_7.dll on Windows with an RX 6800 XT (#1463). No exception handler or
self-test thread survives that, and the app relaunches the same backend every
time, so the server never starts.

:func:`guard_rocm_runtime` makes the same calls in a child process first. If
the child crashes or hangs, ``torch.cuda`` is switched off in this process so
everything runs on CPU, and the accelerator self-test reports why.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROBE_FLAG = "--probe-gpu-runtime"
PROBE_TIMEOUT_SECONDS = 60.0
FORCE_CPU_ENV_VAR = "VOICEBOX_FORCE_CPU"

# SetErrorMode flags so a crashing probe child exits without a Windows error dialog.
_SEM_FAILCRITICALERRORS = 0x0001
_SEM_NOGPFAULTERRORBOX = 0x0002

# The probe child must not outlive the server that started it: if the app
# kills a server stuck in the check, a hung probe would keep the ROCm
# binary's files locked.
_PARENT_PID_ENV = "VOICEBOX_GPU_PROBE_PARENT"
_PR_SET_PDEATHSIG = 1
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000

_SUGGESTED_FIX = (
    "Your AMD GPU or its driver may not be supported by the ROCm backend. Update the AMD driver and "
    "restart Voicebox, or switch to the CPU backend in Settings → GPU."
)

_WINDOWS_EXCEPTIONS = {
    0xC0000005: "access violation",
    0xC000001D: "illegal instruction",
    0xC00000FD: "stack overflow",
    0xC0000409: "stack buffer overrun",
}


@dataclass(frozen=True)
class RuntimeFailure:
    code: str  # runtime_crash | timeout
    reason: str
    fix: str
    exit_code: int | None = None


_failure: RuntimeFailure | None = None


def runtime_failure() -> RuntimeFailure | None:
    """The failure recorded by :func:`guard_rocm_runtime`, or None."""
    return _failure


def reset() -> None:
    """Forget the recorded failure (tests)."""
    global _failure
    _failure = None


def probe_child_main() -> None:
    """Entry point of the probe child: start the runtime, print what it saw as JSON, exit 0.

    Python exceptions are reported, not raised: the parent would get the same
    catchable exception, so only a native crash or a hang counts as a failure.
    """
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetErrorMode(_SEM_FAILCRITICALERRORS | _SEM_NOGPFAULTERRORBOX)
    _die_with_parent()

    report: dict[str, Any] = {"available": False, "devices": []}
    try:
        import torch

        report["available"] = bool(torch.cuda.is_available())
        if report["available"]:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                report["devices"].append({"name": props.name, "arch": getattr(props, "gcnArchName", None)})
            torch.cuda.mem_get_info(0)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    sys.stdout.write(json.dumps(report) + "\n")
    sys.stdout.flush()
    os._exit(0)


def _die_with_parent() -> None:
    """Linux: have the kernel kill this probe child when the server that started it dies."""
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    try:
        ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    except (OSError, AttributeError):
        return
    expected = os.environ.get(_PARENT_PID_ENV)
    if expected and str(os.getppid()) != expected:
        os._exit(1)


def _bind_to_this_process(process: subprocess.Popen) -> Any:
    """Windows: put the probe child in a kill-on-close job owned by this process.

    When the server exits or is killed, Windows closes the job handle and
    kills the child. Returns ``(kernel32, job_handle)``; close the handle once
    the child is done. None when the job can't be set up.
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class IoCounters(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_ulonglong)
                for name in ("Read", "Write", "Other", "ReadTransfer", "WriteTransfer", "OtherTransfer")
            ]

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        bound = kernel32.SetInformationJobObject(
            job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
        ) and kernel32.AssignProcessToJobObject(job, int(process._handle))
        if not bound:
            kernel32.CloseHandle(job)
            return None
        return (kernel32, job)
    except Exception as exc:
        logger.debug("Could not tie the ROCm runtime check to this process: %s", exc)
        return None


def _probe_command() -> tuple[list[str], str | None]:
    if getattr(sys, "frozen", False):
        return [sys.executable, PROBE_FLAG], None
    root = Path(__file__).resolve().parents[2]
    code = "from backend.utils.gpu_runtime_guard import probe_child_main; probe_child_main()"
    return [sys.executable, "-c", code], str(root)


def describe_exit(code: int) -> str:
    """A readable name for a child's exit status: a POSIX signal or a Windows exception code."""
    if -128 < code < 0:
        try:
            return signal.Signals(-code).name
        except ValueError:
            return f"signal {-code}"
    unsigned = code & 0xFFFFFFFF
    if unsigned >= 0xC0000000:
        name = _WINDOWS_EXCEPTIONS.get(unsigned)
        return f"0x{unsigned:08X}, {name}" if name else f"0x{unsigned:08X}"
    return f"exit code {code}"


def _parse_report(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        try:
            report = json.loads(line)
        except ValueError:
            continue
        if isinstance(report, dict) and "available" in report:
            return report
    return None


def _run_probe(timeout: float) -> tuple[RuntimeFailure | None, dict[str, Any] | None]:
    command, cwd = _probe_command()
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, _PARENT_PID_ENV: str(os.getpid())},
            **kwargs,
        )
    except OSError as exc:
        logger.warning("Could not run the ROCm runtime check (%s); starting without it", exc)
        return None, None
    job = _bind_to_this_process(process)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.communicate(timeout=5)
        reason = f"The ROCm runtime did not start within {timeout:.0f} seconds; the GPU driver may be hung."
        return RuntimeFailure("timeout", reason, _SUGGESTED_FIX), None
    finally:
        if job is not None:
            kernel32, handle = job
            kernel32.CloseHandle(handle)

    report = _parse_report(stdout)
    if process.returncode == 0 and report is not None:
        return None, report
    tail = (stderr or "").strip().splitlines()[-5:]
    if tail:
        logger.warning("ROCm runtime check output:\n%s", "\n".join(tail))
    reason = f"The ROCm runtime crashed while starting the GPU ({describe_exit(process.returncode)})."
    return RuntimeFailure("runtime_crash", reason, _SUGGESTED_FIX, process.returncode), None


def _disable_torch_cuda(torch: Any) -> None:
    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0


def guard_rocm_runtime(timeout: float = PROBE_TIMEOUT_SECONDS) -> RuntimeFailure | None:
    """On a ROCm build, check in a child process that the GPU runtime starts; else run on CPU.

    Call before anything in this process uses ``torch.cuda``. Does nothing on
    other builds. With ``VOICEBOX_FORCE_CPU=1`` the runtime is never started.
    """
    global _failure
    try:
        import torch
    except Exception:
        return None
    if not getattr(getattr(torch, "version", None), "hip", None):
        return None

    if os.environ.get(FORCE_CPU_ENV_VAR, "").strip() == "1":
        _disable_torch_cuda(torch)
        logger.info("%s=1 set, not starting the ROCm runtime", FORCE_CPU_ENV_VAR)
        return None

    started = time.perf_counter()
    failure, report = _run_probe(timeout)
    elapsed = time.perf_counter() - started
    if failure is None:
        if report is not None:
            devices = ", ".join(f"{d.get('name')} ({d.get('arch')})" for d in report.get("devices", [])) or "none"
            logger.info("ROCm runtime check passed in %.1f s; GPUs: %s", elapsed, devices)
        return None

    _failure = failure
    _disable_torch_cuda(torch)
    logger.error("%s Running on CPU. %s", failure.reason, failure.fix)
    return failure
