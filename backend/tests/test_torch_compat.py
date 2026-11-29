from types import SimpleNamespace

from backend.utils import torch_compat


def test_intel_macos_installs_only_unavailable_xpu_probe(monkeypatch):
    monkeypatch.setattr(torch_compat, "is_intel_mac", lambda: True)
    torch_module = SimpleNamespace()

    assert torch_compat.install_intel_mac_xpu_compat(torch_module)
    assert torch_module.xpu.is_available() is False
    assert not hasattr(torch_module.xpu, "device")


def test_intel_macos_does_not_replace_existing_xpu(monkeypatch):
    monkeypatch.setattr(torch_compat, "is_intel_mac", lambda: True)
    existing_xpu = SimpleNamespace(is_available=lambda: True)
    torch_module = SimpleNamespace(xpu=existing_xpu)

    assert not torch_compat.install_intel_mac_xpu_compat(torch_module)
    assert torch_module.xpu is existing_xpu


def test_non_intel_platform_does_not_install_xpu_probe(monkeypatch):
    monkeypatch.setattr(torch_compat, "is_intel_mac", lambda: False)
    torch_module = SimpleNamespace()

    assert not torch_compat.install_intel_mac_xpu_compat(torch_module)
    assert not hasattr(torch_module, "xpu")


def test_mps_is_unavailable_outside_apple_silicon(monkeypatch):
    monkeypatch.setattr(torch_compat, "is_apple_silicon", lambda: False)
    torch_module = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))

    assert not torch_compat.is_mps_available(torch_module)


def test_mps_requires_a_present_available_backend_on_apple_silicon(monkeypatch):
    monkeypatch.setattr(torch_compat, "is_apple_silicon", lambda: True)
    available = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))
    unavailable = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
    missing = SimpleNamespace(backends=SimpleNamespace())

    assert torch_compat.is_mps_available(available)
    assert not torch_compat.is_mps_available(unavailable)
    assert not torch_compat.is_mps_available(missing)
