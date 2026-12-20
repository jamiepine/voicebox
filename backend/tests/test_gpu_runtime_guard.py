"""
Startup ROCm runtime check (utils/gpu_runtime_guard.py), #1463.

On Windows with an RX 6800 XT the bundled HIP runtime crashed natively
(0xC0000005 in amdhip64_7.dll) on the first torch.cuda call at startup, so the
server died before the self-test could fall back to CPU, on every launch.

These tests run the real probe child against a stand-in torch package that
segfaults, hangs, raises or reports a GPU, and check the server process
never touches the GPU runtime after a crash and ends up on CPU.

Usage:
    python -m pytest backend/tests/test_gpu_runtime_guard.py -v
"""

import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

import pytest

from backend.backends.base import get_torch_device
from backend.services import accelerator
from backend.utils import gpu_runtime_guard as guard

REPO_ROOT = Path(__file__).resolve().parents[2]

CHILD_TORCH = {
    "segfault": "__import__('ctypes').string_at(0)",
    "hang": "__import__('time').sleep(60)",
    "hang_report_pid": (
        "import os, pathlib, time; pathlib.Path(os.environ['PROBE_PID_FILE']).write_text(str(os.getpid())); time.sleep(60)"
    ),
    "raise": "raise RuntimeError('hipErrorNoDevice')",
    "healthy": "return True",
}


def write_child_torch(tmp_path: Path, behaviour: str) -> Path:
    """A torch package for the probe child whose is_available() does ``behaviour``."""
    package = tmp_path / "fake_torch" / "torch"
    package.mkdir(parents=True)
    body = CHILD_TORCH[behaviour]
    (package / "__init__.py").write_text(
        textwrap.dedent(
            f"""
            import types

            version = types.SimpleNamespace(hip="7.2.1", cuda=None)


            def _is_available():
                {body}


            cuda = types.SimpleNamespace(
                is_available=_is_available,
                device_count=lambda: 1,
                get_device_properties=lambda _i: types.SimpleNamespace(name="AMD Radeon RX 7900 XTX", gcnArchName="gfx1100"),
                mem_get_info=lambda _i=0: (1, 2),
            )
            """
        )
    )
    return package.parent


class ParentTouchedRuntimeError(AssertionError):
    pass


def parent_torch(hip="7.2.1"):
    """The server's torch: any call into the GPU runtime fails the test."""

    def touched(*_args, **_kwargs):
        raise ParentTouchedRuntimeError("the server process started the GPU runtime")

    cuda = types.SimpleNamespace(
        is_available=touched,
        device_count=touched,
        get_device_name=touched,
        get_device_properties=touched,
        mem_get_info=touched,
    )
    return types.SimpleNamespace(
        cuda=cuda,
        version=types.SimpleNamespace(hip=hip, cuda=None if hip else "12.8"),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    guard.reset()
    accelerator.reset()
    for var in ("VOICEBOX_FORCE_CPU", "VOICEBOX_DEVICE", "VOICEBOX_BACKEND_VARIANT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setitem(sys.modules, "intel_extension_for_pytorch", None)
    monkeypatch.setitem(sys.modules, "torch_directml", None)
    monkeypatch.setattr("backend.utils.platform_detect.get_backend_type", lambda: "pytorch")
    yield
    guard.reset()
    accelerator.reset()


def use_child_torch(monkeypatch, tmp_path, behaviour):
    monkeypatch.setenv("PYTHONPATH", str(write_child_torch(tmp_path, behaviour)))


def test_runtime_crash_falls_back_to_cpu_without_touching_the_gpu(monkeypatch, tmp_path):
    use_child_torch(monkeypatch, tmp_path, "segfault")
    torch = parent_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("VOICEBOX_BACKEND_VARIANT", "rocm")

    failure = guard.guard_rocm_runtime(timeout=30)

    assert failure is not None
    assert failure.code == "runtime_crash"
    assert "SIGSEGV" in failure.reason
    assert torch.cuda.is_available() is False
    assert torch.cuda.device_count() == 0

    report = accelerator.run_self_test()
    assert report["status"] == "failed"
    assert report["selected"] == "cpu"
    assert report["fallback_to_cpu"] is True
    assert report["reason_code"] == "runtime_crash"
    assert "Settings → GPU" in report["suggested_fix"]
    assert report["self_tests"][0]["kind"] == "rocm"
    assert report["self_tests"][0]["details"]["runtime_exit_code"] == failure.exit_code
    assert get_torch_device() == "cpu"


def test_gpu_status_line_after_a_crash_does_not_start_the_runtime(monkeypatch, tmp_path):
    from backend import app as app_module

    use_child_torch(monkeypatch, tmp_path, "segfault")
    torch = parent_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(app_module, "torch", torch)

    assert guard.guard_rocm_runtime(timeout=30) is not None
    assert app_module._get_gpu_status() == "None (CPU only)"


def test_crash_without_the_rocm_variant_still_reports_why(monkeypatch, tmp_path):
    use_child_torch(monkeypatch, tmp_path, "segfault")
    monkeypatch.setitem(sys.modules, "torch", parent_torch())

    guard.guard_rocm_runtime(timeout=30)
    report = accelerator.run_self_test()

    assert report["reason_code"] == "runtime_crash"
    assert report["selected"] == "cpu"


def test_hung_runtime_times_out_and_falls_back(monkeypatch, tmp_path):
    use_child_torch(monkeypatch, tmp_path, "hang")
    torch = parent_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)

    started = time.monotonic()
    failure = guard.guard_rocm_runtime(timeout=2)

    assert time.monotonic() - started < 20
    assert failure is not None
    assert failure.code == "timeout"
    assert torch.cuda.is_available() is False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux-only")
def test_hung_probe_dies_with_the_server_that_started_it(monkeypatch, tmp_path):
    use_child_torch(monkeypatch, tmp_path, "hang_report_pid")
    pid_file = tmp_path / "probe.pid"
    monkeypatch.setenv("PROBE_PID_FILE", str(pid_file))
    server = subprocess.Popen(
        [sys.executable, "-c", "from backend.utils import gpu_runtime_guard as g; g._run_probe(60)"],
        cwd=REPO_ROOT,
    )
    try:
        deadline = time.monotonic() + 30
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert pid_file.exists(), "probe child never started"
        probe_pid = int(pid_file.read_text())
    finally:
        server.kill()
        server.wait()

    def alive(pid):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
        except FileNotFoundError:
            return False
        return state != "Z"

    deadline = time.monotonic() + 10
    while alive(probe_pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not alive(probe_pid)


def test_healthy_runtime_leaves_torch_cuda_alone(monkeypatch, tmp_path):
    use_child_torch(monkeypatch, tmp_path, "healthy")
    torch = parent_torch()
    original = torch.cuda.is_available
    monkeypatch.setitem(sys.modules, "torch", torch)

    assert guard.guard_rocm_runtime(timeout=30) is None
    assert guard.runtime_failure() is None
    assert torch.cuda.is_available is original


def test_python_error_in_the_child_is_not_a_crash(monkeypatch, tmp_path):
    use_child_torch(monkeypatch, tmp_path, "raise")
    torch = parent_torch()
    original = torch.cuda.is_available
    monkeypatch.setitem(sys.modules, "torch", torch)

    assert guard.guard_rocm_runtime(timeout=30) is None
    assert torch.cuda.is_available is original


def test_non_rocm_builds_spawn_nothing(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", parent_torch(hip=None))

    def no_spawn(*_args, **_kwargs):
        raise AssertionError("probe child spawned on a non-ROCm build")

    monkeypatch.setattr(guard.subprocess, "Popen", no_spawn)
    assert guard.guard_rocm_runtime() is None


def test_force_cpu_never_starts_the_runtime(monkeypatch):
    torch = parent_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("VOICEBOX_FORCE_CPU", "1")

    def no_spawn(*_args, **_kwargs):
        raise AssertionError("probe child spawned with VOICEBOX_FORCE_CPU=1")

    monkeypatch.setattr(guard.subprocess, "Popen", no_spawn)
    assert guard.guard_rocm_runtime() is None
    assert torch.cuda.is_available() is False


def test_unlaunchable_probe_keeps_todays_startup(monkeypatch):
    torch = parent_torch()
    original = torch.cuda.is_available
    monkeypatch.setitem(sys.modules, "torch", torch)

    def missing(*_args, **_kwargs):
        raise FileNotFoundError("no python")

    monkeypatch.setattr(guard.subprocess, "Popen", missing)
    assert guard.guard_rocm_runtime() is None
    assert torch.cuda.is_available is original


def test_frozen_build_reexecutes_itself_with_the_probe_flag(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    command, cwd = guard._probe_command()
    assert command == [sys.executable, guard.PROBE_FLAG]
    assert cwd is None
    assert f'"{guard.PROBE_FLAG}" in sys.argv' in (REPO_ROOT / "backend" / "server.py").read_text()


def test_server_entry_point_answers_the_probe_flag_before_heavy_imports(tmp_path):
    fake = write_child_torch(tmp_path, "healthy")
    env = {"PYTHONPATH": f"{fake}{':' if sys.platform != 'win32' else ';'}{REPO_ROOT}", "PATH": ""}
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "backend" / "server.py"), guard.PROBE_FLAG],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    report = guard._parse_report(completed.stdout)
    assert report == {
        "available": True,
        "devices": [{"name": "AMD Radeon RX 7900 XTX", "arch": "gfx1100"}],
    }
    assert "voicebox-server starting up" not in completed.stderr


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (3221225477, "0xC0000005, access violation"),
        (-1073741819, "0xC0000005, access violation"),
        (-11, "SIGSEGV"),
        (1, "exit code 1"),
    ],
)
def test_exit_codes_are_named(code, expected):
    assert guard.describe_exit(code) == expected
