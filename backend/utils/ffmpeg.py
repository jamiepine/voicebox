"""Locate ffmpeg and transcode WAV exports into compressed containers.

Desktop builds ship an LGPL ffmpeg/ffprobe next to the server binary for
dubbing; the Tauri shell also passes their folder as ``VOICEBOX_FFMPEG_DIR``.
Source runs and Docker use whatever the user has installed. Export paths that
need ffmpeg raise a clear ``RuntimeError`` when it is missing so the API can
turn that into an actionable 503.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

# GUI-launched apps on macOS get a minimal PATH (/usr/bin:/bin:/usr/sbin:/sbin),
# so a Homebrew or MacPorts ffmpeg is invisible to shutil.which. Windows package
# managers likewise drop shims in per-user dirs the sidecar may not see.
_EXTRA_DIRS = [
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/opt/local/bin",
]
if sys.platform == "win32":
    _local = os.environ.get("LOCALAPPDATA")
    if _local:
        _EXTRA_DIRS.append(str(Path(_local) / "Microsoft" / "WinGet" / "Links"))
    _EXTRA_DIRS.append(r"C:\ffmpeg\bin")

MISSING_MESSAGE = (
    "ffmpeg is required for MP3/M4B export but was not found. Install it "
    "(macOS: brew install ffmpeg; Windows: winget install Gyan.FFmpeg; "
    "Linux: apt or zypper install ffmpeg) and restart Voicebox, or export as WAV."
)


def tool_env() -> dict[str, str] | None:
    """Environment for running an external tool such as ffmpeg.

    A frozen Linux build starts with ``LD_LIBRARY_PATH`` pointing at its own
    ``_internal`` folder, and a child process inherits it. A system ffmpeg then
    loads the bundled libraries (libtinfo, libstdc++ and friends) instead of the
    distro's, and fails when they need a newer glibc than the host has (#1400).
    PyInstaller saves the original value as ``LD_LIBRARY_PATH_ORIG``; restore it,
    or drop the variable when there was none. Returns None (inherit) elsewhere.
    """
    if not getattr(sys, "frozen", False) or "LD_LIBRARY_PATH" not in os.environ:
        return None
    env = dict(os.environ)
    original = env.pop("LD_LIBRARY_PATH_ORIG", None)
    if original:
        env["LD_LIBRARY_PATH"] = original
    else:
        env.pop("LD_LIBRARY_PATH", None)
    return env


ENCODERS = {
    # The 'ipod' muxer is ffmpeg's name for the .m4b container.
    "m4b": ["-c:a", "aac", "-b:a", "128k", "-f", "ipod"],
    # 160k is the MPEG-2 LSF ceiling, so LAME keeps the 24 kHz source rate
    # instead of resampling to 44.1 kHz to satisfy a higher bitrate.
    "mp3": ["-c:a", "libmp3lame", "-b:a", "160k", "-f", "mp3"],
}


def _exe_name(name: str) -> str:
    return f"{name}.exe" if sys.platform == "win32" else name


def bundled_dirs() -> list[Path]:
    """Folders that may hold the ffmpeg shipped with the app, most specific first."""
    dirs: list[Path] = []
    override = os.environ.get("VOICEBOX_FFMPEG_DIR")
    if override:
        dirs.append(Path(override))
    if getattr(sys, "frozen", False):
        # Tauri puts externalBin sidecars beside the server sidecar.
        dirs.append(Path(sys.executable).resolve().parent)
    return dirs


def find_ffmpeg(name: str = "ffmpeg") -> str | None:
    """Return the path to ``name`` (ffmpeg/ffprobe) or None when not installed.

    The bundled copy wins over the user's PATH so every desktop install runs the
    same LGPL build.
    """
    for directory in bundled_dirs():
        candidate = directory / _exe_name(name)
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    for d in _EXTRA_DIRS:
        found = shutil.which(name, path=d)
        if found:
            return found
    return None


def encode_audio(
    wav_path: Path,
    out_path: Path,
    fmt: str,
    metadata_path: Path | None = None,
    timeout: int = 600,
) -> None:
    """Transcode ``wav_path`` to ``fmt`` ("mp3" or "m4b") at ``out_path``.

    ``metadata_path`` is an optional FFMETADATA1 file whose tags and chapters
    are copied into the output. Raises ``ValueError`` for an unknown ``fmt``
    and ``RuntimeError`` when ffmpeg is missing, times out, or exits non-zero.
    """
    if fmt not in ENCODERS:
        raise ValueError(f"Unsupported export format: {fmt}")

    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(MISSING_MESSAGE)

    cmd: list[str] = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav_path)]
    if metadata_path is not None:
        cmd.extend(["-i", str(metadata_path), "-map_metadata", "1", "-map_chapters", "1"])
    cmd.extend(["-map", "0:a", *ENCODERS[fmt], str(out_path)])

    try:
        # Hard ceiling so a stuck ffmpeg can't pin server resources forever;
        # ten minutes covers a multi-hour audiobook on slow hardware.
        result = subprocess.run(cmd, capture_output=True, check=False, timeout=timeout, env=tool_env())
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ffmpeg timed out during audio export") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg exited {result.returncode}: {stderr}")
