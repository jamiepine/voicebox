"""
CUDA arch coverage: which GPUs a torch build's ``get_arch_list()`` can run on.

The startup compatibility check and the accelerator self-test both read the
public ``torch.cuda.get_arch_list()``; the private ``_get_arch_list`` they
used before doesn't exist on current torch, so the check never ran.

Usage:
    python -m pytest backend/tests/test_cuda_arch_support.py -v
"""

import sys
import types

import pytest

from backend.services import accelerator
from backend.utils.platform_detect import cuda_arch_supported

CU128_ARCHS = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"]


@pytest.mark.parametrize(
    ("capability", "arch_list", "supported"),
    [
        ((8, 6), CU128_ARCHS, True),
        ((8, 9), CU128_ARCHS, True),  # sm_80 SASS runs on 8.9
        ((12, 0), CU128_ARCHS, True),
        ((6, 1), CU128_ARCHS, False),  # older than every entry
        ((12, 1), ["sm_80", "sm_90", "compute_90"], True),  # PTX-only: JIT from compute_90
        ((9, 0), ["sm_80", "compute_80"], True),
        ((7, 5), ["sm_80", "sm_90", "compute_90"], False),  # PTX newer than the GPU
        ((12, 0), ["sm_80", "sm_86", "sm_90"], False),  # no PTX, no Blackwell SASS
        ((9, 0), ["sm_90a"], True),
        ((10, 0), ["sm_90a"], False),  # arch-specific SASS doesn't carry forward
        ((10, 0), ["compute_90a"], False),
        ((9, 0), ["sm_80", "compute_90a"], True),  # arch-specific PTX on its own GPU
        ((8, 6), [], True),  # nothing to judge
    ],
)
def test_cuda_arch_supported(capability: tuple[int, int], arch_list: list[str], supported: bool) -> None:
    assert cuda_arch_supported(*capability, arch_list) is supported


def fake_torch(capability: tuple[int, int], arch_list: list[str]) -> types.SimpleNamespace:
    """A torch stand-in exposing only the public arch getter, like torch 2.x."""
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda _i=0: "Fake GPU",
        get_device_capability=lambda _i=0: capability,
        get_arch_list=lambda: list(arch_list),
        is_bf16_supported=lambda: True,
        mem_get_info=lambda _i=0: (20000 * 1024 * 1024, 24000 * 1024 * 1024),
        synchronize=lambda: None,
    )
    calls = []

    class Tensor:
        def __init__(self, value, size):
            self.value, self.size = value, size

        def __matmul__(self, other):
            return Tensor(self.value * other.value * self.size, self.size)

        def sum(self):
            return Tensor(self.value * self.size * self.size, 1)

        def item(self):
            return self.value

    def ones(shape, device="cpu"):
        calls.append(device)
        return Tensor(1.0, shape[0])

    return types.SimpleNamespace(
        cuda=cuda,
        version=types.SimpleNamespace(cuda="12.8", hip=None),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        ones=ones,
        probe_calls=calls,
    )


@pytest.fixture(autouse=True)
def clean_state(monkeypatch: pytest.MonkeyPatch):
    accelerator.reset()
    for var in ("VOICEBOX_FORCE_CPU", "VOICEBOX_DEVICE", "VOICEBOX_BACKEND_VARIANT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setitem(sys.modules, "intel_extension_for_pytorch", None)
    monkeypatch.setitem(sys.modules, "torch_directml", None)
    monkeypatch.setattr("backend.utils.platform_detect.get_backend_type", lambda: "pytorch")
    yield
    accelerator.reset()


def test_self_test_flags_an_unsupported_gpu_through_the_public_getter(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = fake_torch((6, 1), CU128_ARCHS)
    monkeypatch.setitem(sys.modules, "torch", torch)
    report = accelerator.run_self_test()

    assert report["status"] == "failed"
    assert report["reason_code"] == "unsupported_arch"
    assert "sm_75" in report["suggested_fix"]
    assert torch.probe_calls == []


def test_self_test_runs_a_gpu_covered_only_by_ptx(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = fake_torch((12, 1), ["sm_80", "sm_90", "compute_90"])
    monkeypatch.setitem(sys.modules, "torch", torch)
    report = accelerator.run_self_test()

    assert report["status"] == "passed"
    assert torch.probe_calls == ["cuda"]


def test_startup_check_flags_an_unsupported_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.backends.base import check_cuda_compatibility

    monkeypatch.setitem(sys.modules, "torch", fake_torch((12, 0), ["sm_80", "sm_86", "sm_90"]))
    compatible, warning = check_cuda_compatibility()

    assert compatible is False
    assert "sm_120" in warning
    assert "CUDA can't use this GPU" in warning
    assert "older than every" not in warning
    assert "pip install" not in warning


def test_startup_check_does_not_call_a_gpu_between_targets_old(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.backends.base import check_cuda_compatibility

    monkeypatch.setitem(sys.modules, "torch", fake_torch((10, 0), ["sm_90a", "sm_120"]))
    compatible, warning = check_cuda_compatibility()

    assert compatible is False
    assert "older than every" not in warning


def test_startup_check_accepts_a_gpu_covered_only_by_ptx(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.backends.base import check_cuda_compatibility

    monkeypatch.setitem(sys.modules, "torch", fake_torch((12, 0), ["sm_80", "sm_90", "compute_90"]))
    assert check_cuda_compatibility() == (True, None)
