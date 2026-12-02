"""
Collect the soxr.libs directory from soxr's delvewheel-repaired Windows wheel.

soxr_ext.pyd links against a hash-named msvcp140-<hash>.dll that the wheel
ships in site-packages/soxr.libs/, outside the soxr package, and soxr's
delvewheel patch registers that folder with os.add_dll_directory(). PyInstaller
has no soxr hook, so the folder was never bundled and the DLL only loaded if
another package had already put an identical copy in the process. See #1353.
"""

from PyInstaller.utils.hooks import collect_delvewheel_libs_directory

datas, binaries = collect_delvewheel_libs_directory("soxr")
