"""
Collect onnxruntime's native runtime for the frozen server (dubbing D1).

onnxruntime/capi holds the pybind module plus libonnxruntime / onnxruntime.dll
and the providers_shared library, which are loaded by path, not imported, so
PyInstaller's import analysis alone misses them. This hook replaces the stock
pyinstaller-hooks-contrib one: it collects those libraries, the package's
licence notices (MIT + ThirdPartyNotices.txt), and, should a Windows wheel
ever be delvewheel-repaired, its onnxruntime.libs folder (see hook-onnx.py
and #1264 for why that folder matters).
"""

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_delvewheel_libs_directory,
    collect_dynamic_libs,
)

hiddenimports = ["onnxruntime.capi._pybind_state", "onnxruntime.capi.onnxruntime_pybind11_state"]
binaries = collect_dynamic_libs("onnxruntime")
datas = collect_data_files("onnxruntime", includes=["LICENSE", "ThirdPartyNotices.txt", "Privacy.md"])
datas, binaries = collect_delvewheel_libs_directory("onnxruntime", datas=datas, binaries=binaries)
