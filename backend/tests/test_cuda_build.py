"""build_binary.py --cuda on Linux bundles NVRTC's runtime-loaded builtins (#1377)."""

import os
import types
from unittest.mock import patch

import pytest

from backend import build_binary


def _fake_nvrtc_package(tmp_path, names):
    lib = tmp_path / "nvidia" / "cuda_nvrtc" / "lib"
    lib.mkdir(parents=True)
    for name in names:
        (lib / name).write_bytes(b"")
    return types.SimpleNamespace(submodule_search_locations=[str(lib.parent)])


def test_bundles_builtins_into_top_level_dir(tmp_path):
    spec = _fake_nvrtc_package(
        tmp_path,
        [
            "libnvrtc.so.12",
            "libnvrtc.alt.so.12",
            "libnvrtc-builtins.so.12.8",
            "libnvrtc-builtins.alt.so.12.8",
        ],
    )
    with patch("importlib.util.find_spec", return_value=spec):
        args = build_binary.nvrtc_builtins_binaries()
    builtins = tmp_path / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc-builtins.so.12.8"
    assert args == ["--add-binary", f"{builtins}{os.pathsep}."]


def test_missing_builtins_fails_the_build(tmp_path):
    spec = _fake_nvrtc_package(tmp_path, ["libnvrtc.so.12"])
    with patch("importlib.util.find_spec", return_value=spec), pytest.raises(RuntimeError):
        build_binary.nvrtc_builtins_binaries()


def test_without_the_nvrtc_package_bundles_nothing():
    with patch("importlib.util.find_spec", side_effect=ModuleNotFoundError("nvidia")):
        assert build_binary.nvrtc_builtins_binaries() == []


def _build_args(system):
    with (
        patch.object(build_binary.PyInstaller.__main__, "run") as mock_run,
        patch.object(build_binary.platform, "system", return_value=system),
        patch.object(build_binary.os, "chdir"),
        patch.object(build_binary, "nvrtc_builtins_binaries", return_value=["--add-binary", "builtins:."]),
    ):
        build_binary.build_server(cuda=True)
        return mock_run.call_args[0][0]


def test_linux_cuda_build_adds_builtins():
    assert "builtins:." in _build_args("Linux")


def test_windows_cuda_build_leaves_torch_lib_alone():
    assert "builtins:." not in _build_args("Windows")
