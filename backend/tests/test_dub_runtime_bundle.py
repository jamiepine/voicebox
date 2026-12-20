"""
Bundling guards for the dubbing runtimes (onnxruntime, python-stretch).

Both ship native libraries that are loaded by path, so the frozen builds rely
on backend/pyi_hooks/hook-onnxruntime.py and hook-python_stretch.py. On
Windows a delvewheel-repaired wheel keeps its MSVC runtime DLLs in a sibling
<package>.libs folder (see test_onnx_dll_bundle.py and #1264); the hooks must
collect that folder as well as the package's own libraries, for the CPU
onefile build and the CUDA/ROCm onedir builds alike.
"""

import ast
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from build_binary import build_server  # noqa: E402


def _calls(hook_name):
    tree = ast.parse((BACKEND_DIR / "pyi_hooks" / hook_name).read_text())
    return {
        node.func.id: [ast.literal_eval(arg) for arg in node.args]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


@pytest.mark.parametrize(
    ("hook_name", "package"),
    [("hook-onnxruntime.py", "onnxruntime"), ("hook-python_stretch.py", "python_stretch")],
)
def test_hook_collects_native_libs_and_delvewheel_dir(hook_name, package):
    calls = _calls(hook_name)
    assert calls["collect_dynamic_libs"] == [package]
    assert calls["collect_delvewheel_libs_directory"] == [package]


@pytest.mark.parametrize("variant", [{}, {"cuda": True}, {"rocm": True}])
def test_every_server_build_imports_dub_runtimes(variant):
    with (
        patch("build_binary.PyInstaller.__main__.run") as mock_run,
        patch("build_binary.platform.system", return_value="Linux"),
        patch("build_binary.os.chdir"),
    ):
        build_server(**variant)
    args = mock_run.call_args[0][0]
    assert args[args.index("--additional-hooks-dir") + 1] == "pyi_hooks"
    hidden = {args[i + 1] for i, a in enumerate(args) if a == "--hidden-import"}
    assert {"onnxruntime", "python_stretch"} <= hidden
