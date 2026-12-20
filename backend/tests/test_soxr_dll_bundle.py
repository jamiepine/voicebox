"""
Regression guard for #1353: the frozen Windows build must bundle soxr.libs.

soxr's Windows wheel keeps the msvcp140-<hash>.dll that soxr_ext.pyd needs in
site-packages/soxr.libs/. backend/pyi_hooks/hook-soxr.py collects it, and both
build_binary.py and the committed spec must point PyInstaller at that hooks
directory.
"""

import ast
import runpy
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest

BACKEND_DIR = Path(__file__).parent.parent


def _load_build_binary():
    pyinstaller = ModuleType("PyInstaller")
    pyinstaller.__path__ = []
    pyinstaller_main = ModuleType("PyInstaller.__main__")
    pyinstaller_main.run = Mock()
    pyinstaller.__main__ = pyinstaller_main

    spec = spec_from_file_location("soxr_test_build_binary", BACKEND_DIR / "build_binary.py")
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {"PyInstaller": pyinstaller, "PyInstaller.__main__": pyinstaller_main},
    ):
        spec.loader.exec_module(module)
    return module


def test_soxr_hook_collects_delvewheel_libs():
    hook_path = BACKEND_DIR / "pyi_hooks" / "hook-soxr.py"
    assert hook_path.is_file()

    tree = ast.parse(hook_path.read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "collect_delvewheel_libs_directory"
    ]
    assert [ast.literal_eval(call.args[0]) for call in calls] == ["soxr"]

    datas = [("soxr.libs", "soxr.libs")]
    binaries = [("soxr.dll", "soxr.libs")]
    collect = Mock(return_value=(datas, binaries))
    pyinstaller = ModuleType("PyInstaller")
    pyinstaller.__path__ = []
    utils = ModuleType("PyInstaller.utils")
    utils.__path__ = []
    hooks = ModuleType("PyInstaller.utils.hooks")
    hooks.collect_delvewheel_libs_directory = collect
    pyinstaller.utils = utils
    utils.hooks = hooks
    with patch.dict(
        sys.modules,
        {
            "PyInstaller": pyinstaller,
            "PyInstaller.utils": utils,
            "PyInstaller.utils.hooks": hooks,
        },
    ):
        namespace = runpy.run_path(str(hook_path))

    collect.assert_called_once_with("soxr")
    assert namespace["datas"] == datas
    assert namespace["binaries"] == binaries


@pytest.mark.parametrize("variant", ["cpu", "cuda", "rocm"])
def test_every_build_variant_uses_pyi_hooks_dir(variant):
    build_binary = _load_build_binary()
    with (
        patch.object(build_binary.PyInstaller.__main__, "run") as mock_run,
        patch.object(build_binary.platform, "system", return_value="Linux"),
        patch.object(build_binary.os, "chdir"),
    ):
        build_binary.build_server(cuda=variant == "cuda", rocm=variant == "rocm")
    args = mock_run.call_args[0][0]
    assert args[args.index("--additional-hooks-dir") + 1] == "pyi_hooks"


def test_committed_spec_uses_pyi_hooks_dir():
    tree = ast.parse((BACKEND_DIR / "voicebox-server.spec").read_text())
    hookspath = next(
        keyword.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Analysis"
        for keyword in node.keywords
        if keyword.arg == "hookspath"
    )
    assert "pyi_hooks" in ast.literal_eval(hookspath)
