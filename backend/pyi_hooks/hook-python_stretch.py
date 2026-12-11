"""
Collect python-stretch (Signalsmith Stretch bindings, MIT) for the frozen server.

The time-stretcher is a single abi3 extension (python_stretch/Signalsmith*);
collect it explicitly plus a delvewheel python_stretch.libs folder on Windows
if the wheel carries one, and the wheel's licence file.
"""

from PyInstaller.utils.hooks import (
    collect_delvewheel_libs_directory,
    collect_dynamic_libs,
    copy_metadata,
)

hiddenimports = ["python_stretch.Signalsmith"]
binaries = collect_dynamic_libs("python_stretch")
datas = copy_metadata("python-stretch")
datas, binaries = collect_delvewheel_libs_directory("python_stretch", datas=datas, binaries=binaries)
