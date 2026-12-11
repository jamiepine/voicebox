"""
GPU self-test and CPU fallback (services/accelerator.py).

Every device failure is simulated with a stand-in torch (or mlx) module in
sys.modules, so these run on a CPU-only machine: no driver, an unsupported
compute capability, OOM on the probe, an op that raises, a wrong result, a
hung probe, plus the CPU / device overrides and the API surface.

Usage:
    python -m pytest backend/tests/test_accelerator_selftest.py -v
"""

import sys
import time
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

from backend.backends.base import get_torch_device
from backend.services import accelerator


class FakeTensor:
    def __init__(self, value: float, size: int):
        self.value, self.size = value, size

    def __matmul__(self, other):
        return FakeTensor(self.value * other.value * self.size, self.size)

    def sum(self):
        return FakeTensor(self.value * self.size * self.size, 1)

    def item(self):
        return self.value

    def to(self, _device):
        return self


def make_torch(
    *,
    cuda_available=True,
    built_cuda="12.8",
    hip=None,
    capability=(8, 9),
    arch_list=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"),
    free_mb=20000,
    op=None,
    mps_available=False,
    gcn_arch="gfx1100",
):
    """A torch stand-in. ``op(device)`` replaces torch.ones (raise to fail the probe)."""
    calls = []

    def ones(shape, device="cpu"):
        calls.append(device)
        if op is not None:
            return op(device)
        return FakeTensor(1.0, shape[0])

    cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda _i=0: "Fake GPU",
        get_device_capability=lambda _i=0: capability,
        _get_arch_list=lambda: list(arch_list),
        get_arch_list=lambda: list(arch_list),
        is_bf16_supported=lambda: capability[0] >= 8,
        mem_get_info=lambda _i=0: (free_mb * 1024 * 1024, 24000 * 1024 * 1024),
        synchronize=lambda: None,
        get_device_properties=lambda _i=0: types.SimpleNamespace(gcnArchName=gcn_arch),
    )
    torch = types.SimpleNamespace(
        cuda=cuda,
        version=types.SimpleNamespace(cuda=built_cuda, hip=hip),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps_available)),
        ones=ones,
        probe_calls=calls,
    )
    return torch


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    accelerator.reset()
    for var in ("VOICEBOX_FORCE_CPU", "VOICEBOX_DEVICE", "VOICEBOX_BACKEND_VARIANT"):
        monkeypatch.delenv(var, raising=False)
    # Optional accelerator packages are absent; None makes their import raise.
    monkeypatch.setitem(sys.modules, "intel_extension_for_pytorch", None)
    monkeypatch.setitem(sys.modules, "torch_directml", None)
    monkeypatch.setattr("backend.utils.platform_detect.get_backend_type", lambda: "pytorch")
    yield
    accelerator.reset()


def use_torch(monkeypatch, **kwargs):
    torch = make_torch(**kwargs)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def raising(message, exc_type=RuntimeError):
    def op(_device):
        raise exc_type(message)

    return op


# -- healthy GPU ---------------------------------------------------------------


def test_healthy_cuda_passes_and_is_selected(monkeypatch):
    torch = use_torch(monkeypatch)
    report = accelerator.run_self_test()

    assert report["status"] == "passed"
    assert report["selected"] == "cuda"
    assert report["fallback_to_cpu"] is False
    assert report["available"] == [{"kind": "cuda", "device": "cuda", "name": "Fake GPU"}]
    test = report["self_tests"][0]
    assert test["details"]["compute_capability"] == "8.9"
    assert test["details"]["bf16_supported"] is True
    assert torch.probe_calls == ["cuda"]
    assert get_torch_device() == "cuda"


def test_low_vram_is_a_warning_not_a_fallback(monkeypatch):
    use_torch(monkeypatch, free_mb=2048)
    report = accelerator.run_self_test()

    assert report["status"] == "passed"
    assert [w["code"] for w in report["warnings"]] == ["low_vram"]
    assert get_torch_device() == "cuda"


# -- the four failure modes from the brief -------------------------------------


def test_no_nvidia_driver_falls_back_to_cpu(monkeypatch):
    monkeypatch.setenv("VOICEBOX_BACKEND_VARIANT", "cuda")
    use_torch(monkeypatch, cuda_available=False)
    report = accelerator.run_self_test()

    assert report["status"] == "failed"
    assert report["reason_code"] == "driver_missing"
    assert "NVIDIA driver not found" in report["reason"]
    assert "driver" in report["suggested_fix"]
    assert report["selected"] == "cpu"
    assert report["fallback_to_cpu"] is True
    assert get_torch_device() == "cpu"


ROCM_7_2_ARCHS = ("gfx900", "gfx906", "gfx908", "gfx90a", "gfx942", "gfx1030", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201")


def test_rocm_gpu_without_kernels_falls_back_before_any_kernel_launch(monkeypatch):
    # #1398: on RDNA 1 the first kernel launch page-faults the GPU and aborts
    # the process, so the probe must decide from the arch list alone.
    monkeypatch.setenv("VOICEBOX_BACKEND_VARIANT", "rocm")
    monkeypatch.setattr(accelerator.platform, "system", lambda: "Linux")
    torch = use_torch(monkeypatch, built_cuda=None, hip="7.2", arch_list=ROCM_7_2_ARCHS, gcn_arch="gfx1010:xnack-")
    # torch exposes only the public getter; the private CUDA-path name must not be needed.
    del torch.cuda._get_arch_list
    report = accelerator.run_self_test()

    assert torch.probe_calls == []
    assert report["status"] == "failed"
    assert report["reason_code"] == "unsupported_arch"
    assert "RX 5000-series" in report["reason"]
    assert "ROCR_VISIBLE_DEVICES" in report["suggested_fix"]
    assert report["fallback_to_cpu"] is True
    assert get_torch_device() == "cpu"


def test_supported_rocm_arch_runs_the_probe(monkeypatch):
    monkeypatch.setenv("VOICEBOX_BACKEND_VARIANT", "rocm")
    torch = use_torch(monkeypatch, built_cuda=None, hip="7.2", arch_list=ROCM_7_2_ARCHS, gcn_arch="gfx1030")
    report = accelerator.run_self_test()

    assert report["status"] == "passed"
    assert report["self_tests"][0]["kind"] == "rocm"
    assert torch.probe_calls == ["cuda"]
    assert get_torch_device() == "cuda"


def test_rdna1_is_not_covered_by_another_generation_s_generic_target(monkeypatch):
    # A build with only gfx11-generic has no kernels for gfx1010; any "generic"
    # entry used to wave every arch through.
    monkeypatch.setenv("VOICEBOX_BACKEND_VARIANT", "rocm")
    monkeypatch.setattr(accelerator.platform, "system", lambda: "Linux")
    torch = use_torch(
        monkeypatch, built_cuda=None, hip="7.2", arch_list=("gfx1100", "gfx11-generic"), gcn_arch="gfx1010:xnack-"
    )
    report = accelerator.run_self_test()

    assert torch.probe_calls == []
    assert report["status"] == "failed"
    assert report["reason_code"] == "unsupported_arch"
    assert "RX 5000-series" in report["reason"]
    assert get_torch_device() == "cpu"


@pytest.mark.parametrize(
    ("gcn_arch", "arch_list"),
    [
        ("gfx1010:xnack-", ("gfx1030", "gfx10-1-generic")),
        ("gfx1151", ("gfx1100", "gfx11-generic")),
        ("gfx1031", ("gfx10-3-generic",)),
        ("gfx1201", ("gfx1100", "gfx13-9-generic")),
        ("gfx90a:sramecc+:xnack-", ("gfx90a:xnack-",)),
        ("gfx90a:sramecc+:xnack+", ("gfx90a",)),
        ("gfx906:sramecc-:xnack-", ("gfx9-generic:xnack-",)),
    ],
)
def test_matching_or_unknown_generic_target_runs_the_probe(monkeypatch, gcn_arch, arch_list):
    monkeypatch.setenv("VOICEBOX_BACKEND_VARIANT", "rocm")
    torch = use_torch(monkeypatch, built_cuda=None, hip="7.2", arch_list=arch_list, gcn_arch=gcn_arch)
    report = accelerator.run_self_test()

    assert report["status"] == "passed"
    assert torch.probe_calls == ["cuda"]


@pytest.mark.parametrize(
    ("gcn_arch", "arch_list"),
    [
        ("gfx90a:sramecc+:xnack+", ("gfx90a:xnack-",)),
        ("gfx942:sramecc-:xnack-", ("gfx942:sramecc+", "gfx9-4-generic:sramecc+")),
        ("gfx1010:xnack+", ("gfx1010:xnack-",)),
    ],
)
def test_target_built_for_another_feature_mode_is_not_coverage(monkeypatch, gcn_arch, arch_list):
    monkeypatch.setenv("VOICEBOX_BACKEND_VARIANT", "rocm")
    torch = use_torch(monkeypatch, built_cuda=None, hip="7.2", arch_list=arch_list, gcn_arch=gcn_arch)
    report = accelerator.run_self_test()

    assert torch.probe_calls == []
    assert report["reason_code"] == "unsupported_arch"
    assert gcn_arch in report["reason"]
    assert "another XNACK/SRAMECC mode" in report["reason"]


def test_no_rocm_driver_reports_rocm(monkeypatch):
    monkeypatch.setenv("VOICEBOX_BACKEND_VARIANT", "rocm")
    use_torch(monkeypatch, cuda_available=False, built_cuda=None, hip="7.2")
    report = accelerator.run_self_test()

    assert report["status"] == "failed"
    assert report["self_tests"][0]["kind"] == "rocm"
    assert report["reason"].startswith("ROCm driver not found")


def test_cpu_build_without_gpu_backend_is_not_a_failure(monkeypatch):
    """A CUDA-capable wheel on a machine that never installed the GPU backend
    is just a CPU machine, not a broken driver."""
    use_torch(monkeypatch, cuda_available=False)
    report = accelerator.run_self_test()

    assert report["status"] == "skipped"
    assert report["reason_code"] == "no_accelerator"
    assert report["fallback_to_cpu"] is False


def test_old_gpu_arch_unsupported(monkeypatch):
    torch = use_torch(monkeypatch, capability=(6, 1))
    report = accelerator.run_self_test()

    assert report["status"] == "failed"
    assert report["reason_code"] == "unsupported_arch"
    assert "GPU compute capability 6.1 isn't supported by this CUDA build" in report["reason"]
    assert "older than the oldest architecture" in report["suggested_fix"]
    assert torch.probe_calls == []  # never launched a kernel on it
    assert get_torch_device(allow_xpu=True, allow_directml=True) == "cpu"


def test_newer_gpu_arch_suggests_backend_update(monkeypatch):
    use_torch(monkeypatch, capability=(13, 0))
    report = accelerator.run_self_test()

    assert report["reason_code"] == "unsupported_arch"
    assert "Update the CUDA backend" in report["suggested_fix"]


def test_oom_on_probe(monkeypatch):
    use_torch(monkeypatch, op=raising("CUDA out of memory. Tried to allocate 16.00 KiB"))
    report = accelerator.run_self_test()

    assert report["status"] == "failed"
    assert report["reason_code"] == "probe_oom"
    assert "ran out of memory" in report["reason"]
    assert get_torch_device() == "cpu"


def test_oom_error_type_is_recognised(monkeypatch):
    class OutOfMemoryError(RuntimeError):
        pass

    use_torch(monkeypatch, op=raising("allocation failed", OutOfMemoryError))
    assert accelerator.run_self_test()["reason_code"] == "probe_oom"


def test_op_that_raises(monkeypatch):
    use_torch(monkeypatch, op=raising("CUDA error: an illegal memory access was encountered"))
    report = accelerator.run_self_test()

    assert report["status"] == "failed"
    assert report["reason_code"] == "op_failed"
    assert "illegal memory access" in report["reason"]
    assert get_torch_device() == "cpu"


def test_missing_kernel_image_is_unsupported_arch(monkeypatch):
    use_torch(monkeypatch, op=raising("CUDA error: no kernel image is available for execution on the device"))
    assert accelerator.run_self_test()["reason_code"] == "unsupported_arch"


def test_wrong_result_fails(monkeypatch):
    use_torch(monkeypatch, op=lambda _d: FakeTensor(0.0, 64))
    report = accelerator.run_self_test()

    assert report["reason_code"] == "wrong_result"
    assert get_torch_device() == "cpu"


def test_hung_probe_times_out(monkeypatch):
    def hang(_device):
        time.sleep(5)

    use_torch(monkeypatch, op=hang)
    started = time.perf_counter()
    report = accelerator.run_self_test(timeout=0.2)

    assert time.perf_counter() - started < 2
    assert report["reason_code"] == "timeout"
    assert report["fallback_to_cpu"] is True


def test_mps_failure_falls_back(monkeypatch):
    use_torch(monkeypatch, cuda_available=False, mps_available=True, op=raising("MPS backend failed"))
    report = accelerator.run_self_test()

    assert report["status"] == "failed"
    assert report["self_tests"][0]["kind"] == "mps"
    assert get_torch_device(allow_mps=True) == "cpu"


def use_mlx(monkeypatch, *, broken=False):
    """A stand-in mlx.core that records default-device changes, stream use and threads."""
    import contextlib
    import threading

    monkeypatch.setattr("backend.utils.platform_detect.get_backend_type", lambda: "mlx")
    state = {"defaults": [], "streams": [], "threads": set()}

    def ones(shape):
        state["threads"].add(threading.current_thread().name)
        if broken:
            raise RuntimeError("[metal::Device] Unable to load kernel")
        return FakeTensor(1.0, shape[0])

    @contextlib.contextmanager
    def stream(device):
        state["streams"].append(device)
        yield

    mx = types.SimpleNamespace(
        ones=ones,
        sum=lambda t: t.sum(),
        eval=lambda _t: None,
        stream=stream,
        new_stream=lambda device: f"{device}-stream",
        cpu="cpu",
        gpu="gpu",
        set_default_device=lambda d: state["defaults"].append((d, threading.current_thread().name)),
    )
    mlx_pkg = types.ModuleType("mlx")
    mlx_pkg.core = mx
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    return state


def test_mlx_failure_falls_back_to_cpu_at_load(monkeypatch):
    use_torch(monkeypatch, cuda_available=False)
    state = use_mlx(monkeypatch, broken=True)

    report = accelerator.run_self_test()

    assert report["status"] == "failed"
    assert report["self_tests"][0]["kind"] == "mlx"
    assert state["streams"] == ["gpu-stream"]
    # The probe never runs on the MLX worker, so a hung GPU can't block it.
    assert not any(name.startswith("mlx-worker") for name in state["threads"])
    assert accelerator.mlx_device_wanted() == "cpu"

    accelerator.apply_mlx_device()  # what each MLX loader does first
    assert [d for d, _ in state["defaults"]] == ["cpu"]


def test_hung_mlx_probe_does_not_hold_the_mlx_worker(monkeypatch):
    from backend.backends.mlx_thread import _mlx_executor

    use_torch(monkeypatch, cuda_available=False)
    state = use_mlx(monkeypatch)
    sys.modules["mlx.core"].ones = lambda _shape: time.sleep(5)

    report = accelerator.run_self_test(timeout=0.2)

    assert report["reason_code"] == "timeout"
    assert _mlx_executor.submit(lambda: "free").result(timeout=1) == "free"
    accelerator.apply_mlx_device()
    assert [d for d, _ in state["defaults"]] == ["cpu"]


def test_mlx_retest_probes_gpu_and_restores_it(monkeypatch):
    """After a CPU fallback, a passing re-test must run on a GPU stream and
    the next load must move the default back to the GPU."""
    use_torch(monkeypatch, cuda_available=False)
    accelerator.set_settings_preference("cpu")
    state = use_mlx(monkeypatch)
    accelerator.run_self_test()
    accelerator.apply_mlx_device()
    assert [d for d, _ in state["defaults"]] == ["cpu"]

    accelerator.set_settings_preference("auto")
    report = accelerator.run_self_test()
    accelerator.apply_mlx_device()

    assert report["status"] == "passed"
    assert report["selected"] == "mlx"
    assert state["streams"] == ["gpu-stream"]
    assert [d for d, _ in state["defaults"]] == ["cpu", "gpu"]


def test_mlx_loaders_honour_runtime_cpu_preference(monkeypatch):
    use_torch(monkeypatch, cuda_available=False)
    state = use_mlx(monkeypatch)
    accelerator.run_self_test()
    accelerator.apply_mlx_device()
    accelerator.set_settings_preference("cpu")

    accelerator.apply_mlx_device()

    assert [d for d, _ in state["defaults"]] == ["gpu", "cpu"]


def test_forced_mlx_does_not_hand_torch_engines_a_gpu(monkeypatch):
    monkeypatch.setenv("VOICEBOX_DEVICE", "mlx")
    use_torch(monkeypatch, mps_available=True)
    accelerator.run_self_test()

    assert get_torch_device(allow_mps=True) == "cpu"


def test_loaded_backend_re_resolves_device_on_next_load(monkeypatch):
    """Backends keep their instance across unload/load; the device must be
    re-resolved at load time so a failed re-test or a CPU preference applies."""
    from backend.backends.pytorch_backend import PyTorchTTSBackend

    use_torch(monkeypatch)
    backend = PyTorchTTSBackend()
    assert backend.device == "cuda"

    accelerator.set_settings_preference("cpu")
    monkeypatch.setattr(backend, "_is_model_cached", lambda _size: True)

    class Stop(Exception):
        pass

    def stop(*_a, **_k):
        raise Stop()

    monkeypatch.setattr("backend.backends.pytorch_backend.model_load_progress", stop)
    with pytest.raises(Stop):
        backend._load_model_sync("0.6B")
    assert backend.device == "cpu"


def test_first_model_load_waits_for_startup_self_test(monkeypatch):
    def slow_oom(_device):
        time.sleep(0.3)
        raise RuntimeError("out of memory")

    use_torch(monkeypatch, op=slow_oom)
    accelerator.start_background_self_test()
    assert get_torch_device() == "cpu"


def test_without_self_test_detection_is_unchanged(monkeypatch):
    """Scripts and tests that never start the self-test keep plain detection."""
    use_torch(monkeypatch, op=raising("boom"))
    assert get_torch_device() == "cuda"


# -- overrides -----------------------------------------------------------------


def test_force_cpu_env_skips_probes(monkeypatch):
    monkeypatch.setenv("VOICEBOX_FORCE_CPU", "1")
    torch = use_torch(monkeypatch)
    report = accelerator.run_self_test()

    assert report["status"] == "skipped"
    assert report["reason_code"] == "forced_cpu"
    assert report["preference_source"] == "force_cpu_env"
    assert torch.probe_calls == []
    assert get_torch_device() == "cpu"


def test_device_env_cpu(monkeypatch):
    monkeypatch.setenv("VOICEBOX_DEVICE", "cpu")
    use_torch(monkeypatch)
    assert accelerator.run_self_test()["preference_source"] == "env"
    assert get_torch_device() == "cpu"


def test_device_env_forces_specific_device(monkeypatch):
    monkeypatch.setenv("VOICEBOX_DEVICE", "mps")
    use_torch(monkeypatch, mps_available=True)
    accelerator.run_self_test()

    assert get_torch_device(allow_mps=True) == "mps"
    # An engine that can't run on the forced device gets CPU, not CUDA.
    assert get_torch_device() == "cpu"
    assert accelerator.get_report()["selected"] == "mps"


def test_native_xpu_is_detected_without_ipex(monkeypatch):
    """torch 2.5+ ships torch.xpu natively; IPEX (absent here) is not required."""
    torch = use_torch(monkeypatch, cuda_available=False, built_cuda=None)
    torch.xpu = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda _i=0: "Intel(R) Arc(TM) A770 Graphics",
        get_device_properties=lambda _i=0: types.SimpleNamespace(total_memory=16 * 1024 * 1024 * 1024),
    )
    report = accelerator.run_self_test()

    assert report["status"] == "passed"
    assert report["selected"] == "xpu"
    assert torch.probe_calls == ["xpu"]
    assert get_torch_device(allow_xpu=True) == "xpu"


def test_xpu_availability_failure_is_logged_once(monkeypatch, caplog):
    torch = use_torch(monkeypatch, cuda_available=False, built_cuda=None)

    def boom():
        raise RuntimeError("level zero driver exploded")

    torch.xpu = types.SimpleNamespace(is_available=boom)
    from backend.utils import platform_detect

    platform_detect._xpu_warned.clear()
    with caplog.at_level("WARNING"):
        assert platform_detect.xpu_available() is False
        assert platform_detect.xpu_available() is False
    assert [r.getMessage() for r in caplog.records].count("XPU availability check failed: level zero driver exploded") == 1


def test_forced_device_missing_reports_preference_unavailable(monkeypatch):
    monkeypatch.setenv("VOICEBOX_DEVICE", "xpu")
    use_torch(monkeypatch)
    report = accelerator.run_self_test()

    assert report["status"] == "skipped"
    assert report["reason_code"] == "preference_unavailable"


def test_invalid_device_env_is_ignored(monkeypatch):
    monkeypatch.setenv("VOICEBOX_DEVICE", "tpu")
    use_torch(monkeypatch)
    assert accelerator.get_preference() == ("auto", "default")


def test_settings_preference_and_env_precedence(monkeypatch):
    use_torch(monkeypatch)
    accelerator.set_settings_preference("cpu")
    assert accelerator.get_preference() == ("cpu", "settings")
    assert get_torch_device() == "cpu"

    monkeypatch.setenv("VOICEBOX_DEVICE", "auto")
    assert accelerator.get_preference() == ("auto", "env")
    assert get_torch_device() == "cuda"


def test_generation_settings_update_pushes_preference(tmp_path):
    from sqlalchemy.orm import sessionmaker

    from backend.database import Base
    from backend.services import settings as settings_service

    engine = create_engine(f"sqlite:///{tmp_path / 'settings.db'}")
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine)()
    try:
        assert settings_service.get_generation_settings(db).device_preference == "auto"
        row = settings_service.update_generation_settings(db, {"device_preference": "cpu"})
        assert row.device_preference == "cpu"
        assert accelerator.get_preference() == ("cpu", "settings")
    finally:
        db.close()


def test_migration_adds_device_preference(tmp_path):
    from backend.database.migrations import _migrate_generation_settings

    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.connect() as conn:
        conn.execute(text("CREATE TABLE generation_settings (id INTEGER PRIMARY KEY, max_chunk_chars INTEGER)"))
        conn.execute(text("INSERT INTO generation_settings (id, max_chunk_chars) VALUES (1, 800)"))
        conn.commit()

    _migrate_generation_settings(engine, inspect(engine), {"generation_settings"})

    with engine.connect() as conn:
        assert conn.execute(text("SELECT device_preference FROM generation_settings")).scalar() == "auto"


def test_generation_settings_rejects_unknown_device():
    from pydantic import ValidationError

    from backend import models

    with pytest.raises(ValidationError):
        models.GenerationSettingsUpdate(device_preference="tpu")


# -- API -----------------------------------------------------------------------


def test_system_accelerator_endpoints(monkeypatch):
    from backend.routes.health import router

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    assert client.get("/system/accelerator").json()["status"] == "not_run"

    use_torch(monkeypatch, capability=(6, 1))
    body = client.post("/system/accelerator/self-test").json()
    assert body["status"] == "failed"
    assert body["reason_code"] == "unsupported_arch"
    assert body["suggested_fix"]
    assert client.get("/system/accelerator").json()["fallback_to_cpu"] is True


def test_health_response_carries_accelerator(monkeypatch):
    from backend import models

    use_torch(monkeypatch, op=raising("out of memory"))
    report = accelerator.run_self_test()
    health = models.HealthResponse(status="healthy", model_loaded=False, gpu_available=True, accelerator=report)

    assert health.accelerator.reason_code == "probe_oom"
    assert health.model_dump()["accelerator"]["selected"] == "cpu"


def test_health_answers_while_startup_self_test_holds_the_driver(monkeypatch):
    """CUDA init holds a process-wide lock; /health must not queue behind the probe."""
    import threading

    from backend.routes import health as health_routes

    driver = threading.Lock()
    probing, release = threading.Event(), threading.Event()

    def slow_probe(_device):
        with driver:
            probing.set()
            release.wait(10)
        return FakeTensor(1.0, 64)

    def locked(value):
        def call(*_args):
            with driver:
                return value

        return call

    torch = use_torch(monkeypatch, op=slow_probe)
    torch.cuda.memory_allocated = locked(0)
    monkeypatch.setattr(health_routes, "torch", torch)
    monkeypatch.setattr(health_routes, "get_backend_type", lambda: "pytorch")

    app = FastAPI()
    app.include_router(health_routes.router)
    client = TestClient(app)

    accelerator.start_background_self_test()
    assert probing.wait(5)
    torch.cuda.is_available = locked(True)
    torch.cuda.get_device_name = locked("Fake GPU")
    try:
        started = time.perf_counter()
        body = client.get("/health").json()
        assert time.perf_counter() - started < 3
        assert body["accelerator"]["status"] == "pending"
        assert body["gpu_available"] is True
        assert body["gpu_type"] == "CUDA (Fake GPU)"
        assert body["accelerator"]["available"] == [{"kind": "cuda", "device": "cuda", "name": "Fake GPU"}]
    finally:
        release.set()
    assert accelerator._done.wait(5)
    assert client.get("/health").json()["accelerator"]["status"] == "passed"


def test_cpu_preference_after_passed_self_test_reports_and_uses_cpu(monkeypatch, tmp_path):
    from sqlalchemy.orm import sessionmaker

    import backend.backends as backends
    from backend.database import Base
    from backend.routes.health import router
    from backend.services import settings as settings_service

    use_torch(monkeypatch)
    assert accelerator.run_self_test()["selected"] == "cuda"

    import threading

    class FakeBackend:
        def __init__(self, loaded=True):
            self.loaded = loaded
            self.unloads = threading.Semaphore(0)
            self.unload_count = 0

        def is_loaded(self):
            return self.loaded

        def unload_model(self):
            self.loaded = False
            self.unload_count += 1
            self.unloads.release()

    loaded, idle = FakeBackend(), FakeBackend(loaded=False)
    monkeypatch.setattr(backends, "_tts_backends", {"kokoro": loaded, "luxtts": idle})
    monkeypatch.setattr(backends, "_stt_backend", None)
    monkeypatch.setattr(backends, "_llm_backends", {})
    monkeypatch.setattr(backends, "_tts_backend", None)

    engine = create_engine(f"sqlite:///{tmp_path / 'settings.db'}")
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine)()
    try:
        settings_service.update_generation_settings(db, {"device_preference": "cpu"})
    finally:
        db.close()

    app = FastAPI()
    app.include_router(router)
    report = TestClient(app).get("/system/accelerator").json()
    assert report["selected"] == "cpu"
    assert report["selected_name"] is None
    assert report["status"] == "skipped"
    assert report["reason_code"] == "forced_cpu"
    assert report["fallback_to_cpu"] is False
    assert get_torch_device() == "cpu"
    assert loaded.unloads.acquire(timeout=5), "the GPU-resident model must be unloaded so the next load uses CPU"
    assert idle.unload_count == 0
    assert set(backends._tts_backends) == {"kokoro", "luxtts"}, "the sweep must not construct backends"

    loaded.loaded = True
    db = sessionmaker(bind=engine)()
    try:
        settings_service.update_generation_settings(db, {"device_preference": "cpu"})
    finally:
        db.close()
    assert not loaded.unloads.acquire(timeout=0.3), "an unchanged preference must not unload models"


def test_device_change_does_not_wait_for_a_blocked_unload(monkeypatch, tmp_path):
    """Unloading may touch a driver the self-test holds; the settings request must not wait for it."""
    import threading

    from sqlalchemy.orm import sessionmaker

    import backend.backends as backends
    from backend.database import Base
    from backend.services import settings as settings_service

    release = threading.Event()

    class StuckBackend:
        def is_loaded(self):
            return True

        def unload_model(self):
            release.wait(10)

    monkeypatch.setattr(backends, "_tts_backends", {"qwen": StuckBackend()})
    monkeypatch.setattr(backends, "_stt_backend", None)
    monkeypatch.setattr(backends, "_llm_backends", {})
    monkeypatch.setattr(backends, "_tts_backend", None)

    engine = create_engine(f"sqlite:///{tmp_path / 'settings.db'}")
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine)()
    try:
        started = time.perf_counter()
        settings_service.update_generation_settings(db, {"device_preference": "cpu"})
        assert time.perf_counter() - started < 2
    finally:
        release.set()
        db.close()


def test_device_change_sweep_waits_for_in_flight_inference(monkeypatch):
    """A model in use is unloaded only after its call returns; new calls wait for the sweep."""
    import asyncio
    import threading

    import backend.backends as backends

    entered, release = threading.Event(), threading.Event()
    events = []

    class FakeSTT:
        def __init__(self):
            self.model = object()

        def is_loaded(self):
            return self.model is not None

        def unload_model(self):
            events.append("unload")
            self.model = None

        async def transcribe(self, *_args):
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
            events.append("decode" if self.model is not None else "decode-after-unload")
            return "text"

    stt = backends._track_activity(FakeSTT())
    monkeypatch.setattr(backends, "_tts_backends", {})
    monkeypatch.setattr(backends, "_llm_backends", {})
    monkeypatch.setattr(backends, "_tts_backend", None)
    monkeypatch.setattr(backends, "_stt_backend", stt)

    result = {}
    worker = threading.Thread(target=lambda: result.setdefault("text", asyncio.run(stt.transcribe("a.wav"))))
    worker.start()
    assert entered.wait(5)

    sweep = threading.Thread(target=lambda: result.setdefault("unloaded", backends.unload_all_loaded_models(0.01)))
    sweep.start()
    time.sleep(0.2)
    assert sweep.is_alive(), "the sweep must wait for the running transcription"
    assert events == []

    release.set()
    worker.join(5)
    sweep.join(5)
    assert result == {"text": "text", "unloaded": ["FakeSTT"]}
    assert events == ["decode", "unload"]


def _only_stt(monkeypatch, backends, stt):
    monkeypatch.setattr(backends, "_tts_backends", {})
    monkeypatch.setattr(backends, "_llm_backends", {})
    monkeypatch.setattr(backends, "_tts_backend", None)
    monkeypatch.setattr(backends, "_stt_backend", stt)


def test_cancelled_call_keeps_its_model_until_the_worker_thread_returns(monkeypatch):
    """Cancelling the caller can't stop the worker thread, so the sweep must wait for it."""
    import asyncio
    import threading

    import backend.backends as backends

    in_thread, release = threading.Event(), threading.Event()
    events = []

    class FakeSTT:
        def __init__(self):
            self.model = object()

        def is_loaded(self):
            return self.model is not None

        def unload_model(self):
            events.append("unload")
            self.model = None

        async def transcribe(self, *_args):
            def work():
                in_thread.set()
                release.wait(5)
                events.append("decode" if self.model is not None else "decode-after-unload")

            await asyncio.to_thread(work)

    stt = backends._track_activity(FakeSTT())
    _only_stt(monkeypatch, backends, stt)
    result = {}

    async def caller():
        task = asyncio.ensure_future(stt.transcribe("a.wav"))
        await asyncio.to_thread(in_thread.wait, 5)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            result["cancelled"] = True
        sweep = asyncio.ensure_future(asyncio.to_thread(backends.unload_all_loaded_models, 0.01))
        await asyncio.sleep(0.2)
        result["sweep_waited"] = not sweep.done()
        release.set()
        result["unloaded"] = await sweep

    asyncio.run(caller())
    assert result == {"cancelled": True, "sweep_waited": True, "unloaded": ["FakeSTT"]}
    assert events == ["decode", "unload"]


def test_overlapping_sweeps_keep_the_gate_closed_until_both_finish(monkeypatch):
    import asyncio
    import threading

    import backend.backends as backends

    first_unloading, release_first = threading.Event(), threading.Event()
    calls = []

    class SlowTTS:
        def __init__(self):
            self.loaded = True

        def is_loaded(self):
            return self.loaded

        def unload_model(self):
            calls.append("unload")
            first_unloading.set()
            release_first.wait(5)
            self.loaded = False

        async def generate(self, *_args):
            calls.append("generate")

    tts = backends._track_activity(SlowTTS())
    monkeypatch.setattr(backends, "_tts_backends", {"kokoro": tts})
    monkeypatch.setattr(backends, "_llm_backends", {})
    monkeypatch.setattr(backends, "_tts_backend", None)
    monkeypatch.setattr(backends, "_stt_backend", None)

    first = threading.Thread(target=backends.unload_all_loaded_models, args=(0.01,))
    first.start()
    assert first_unloading.wait(5)
    second = threading.Thread(target=backends.unload_all_loaded_models, args=(0.01,))
    second.start()
    time.sleep(0.1)

    async def try_generate():
        task = asyncio.ensure_future(tts.generate("hi"))
        await asyncio.sleep(0.2)
        assert not task.done(), "a call must wait while a sweep is unloading"
        release_first.set()
        await asyncio.wait_for(task, 5)

    asyncio.run(try_generate())
    first.join(5)
    second.join(5)
    assert calls == ["unload", "generate"]
