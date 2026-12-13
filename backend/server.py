"""
Entry point for PyInstaller-bundled voicebox server.

This module provides an entry point that works with PyInstaller by using
absolute imports instead of relative imports.
"""

import sys
import os
import re

# On Windows with --noconsole (PyInstaller), sys.stdout/stderr are None.
# They can also be broken file objects in some edge cases.
# Redirect to devnull to prevent crashes from print()/tqdm/logging.
def _is_writable(stream):
    """Check if a stream is usable for writing."""
    if stream is None:
        return False
    try:
        stream.write("")
        return True
    except Exception:
        return False

if not _is_writable(sys.stdout):
    sys.stdout = open(os.devnull, 'w')
if not _is_writable(sys.stderr):
    sys.stderr = open(os.devnull, 'w')


class _PipeSafeStream:
    """Falls back to devnull once the pipe to the Tauri app is gone.

    The app reads our stdout/stderr through a pipe. When the server outlives
    it (keep-running mode, or a sidecar the next launch reuses), every later
    print()/tqdm write raises "[Errno 32] Broken pipe" and fails whatever
    request triggered it, e.g. POST /captures.
    """

    def __init__(self, stream):
        self._stream = stream

    def write(self, s):
        try:
            return self._stream.write(s)
        except (OSError, ValueError):
            self._stream = open(os.devnull, 'w')
            return len(s)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        try:
            self._stream.flush()
        except (OSError, ValueError):
            self._stream = open(os.devnull, 'w')

    def __getattr__(self, name):
        return getattr(self._stream, name)


sys.stdout = _PipeSafeStream(sys.stdout)
sys.stderr = _PipeSafeStream(sys.stderr)

# PyInstaller + multiprocessing: child processes re-execute the frozen binary
# with internal arguments. freeze_support() handles this and exits early.
import multiprocessing
multiprocessing.freeze_support()

# In frozen builds, piper_phonemize's espeak-ng C library falls back to
# /usr/share/espeak-ng-data/ which doesn't exist.  Point it at the bundled
# data directory instead.
if getattr(sys, 'frozen', False):
    _meipass = getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    _espeak_data = os.path.join(_meipass, 'piper_phonemize', 'espeak-ng-data')
    if os.path.isdir(_espeak_data):
        os.environ.setdefault('ESPEAK_DATA_PATH', _espeak_data)

    # The bundled OpenSSL looks for CA certificates at the build machine's path.
    # Fall back to certifi's bundle only when that file is missing or empty.
    from backend.utils.ca_bundle import configure_frozen_ca_bundle
    configure_frozen_ca_bundle()

# Fast path: handle --version before any heavy imports so the Rust
# version check doesn't block for 30+ seconds loading torch etc.
if "--version" in sys.argv:
    from backend import __version__
    print(f"voicebox-server {__version__}")
    sys.exit(0)

# Child of the startup ROCm runtime check (backend/utils/gpu_runtime_guard.py):
# starts the GPU runtime in a throwaway process so a native crash can't take
# the server down with it.
if "--probe-gpu-runtime" in sys.argv:
    from backend.utils.gpu_runtime_guard import probe_child_main

    probe_child_main()


def _self_test_runtimes():
    """Check the dubbing runtimes a frozen build must carry; print JSON, exit 0/1.

    Imports onnxruntime (MIT) and python_stretch (MIT), the Parakeet runtime
    (onnx-asr, or parakeet-mlx on Apple Silicon), and runs the ffmpeg and
    ffprobe the server would use (VOICEBOX_FFMPEG_DIR first). No models load.
    """
    import json
    import subprocess

    report = {"ok": True}

    def check(name, fn):
        try:
            report[name] = fn()
        except Exception as e:  # every failure is reported
            report[name] = {"error": f"{type(e).__name__}: {e}"}
            report["ok"] = False

    def onnxruntime_info():
        import onnxruntime

        return {"version": onnxruntime.__version__, "providers": onnxruntime.get_available_providers()}

    def python_stretch_info():
        import python_stretch

        return {"version": getattr(python_stretch, "__version__", None)}

    def parakeet_info():
        """The Parakeet runtime this build uses, with its bundled data (no weights)."""
        import platform

        import numpy as np

        if sys.platform == "darwin" and platform.machine() == "arm64":
            import parakeet_mlx

            return {"runtime": "parakeet-mlx", "model_class": parakeet_mlx.ParakeetTDT.__name__}

        import onnx_asr
        from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor

        features, _lens = OnnxPreprocessor("nemo128", {})(
            np.zeros((1, 16000), dtype=np.float32), np.array([16000], dtype=np.int64)
        )
        return {"runtime": "onnx-asr", "version": onnx_asr.__version__, "features": list(features.shape)}

    def tool_info(name):
        from backend.utils.ffmpeg import find_ffmpeg

        path = find_ffmpeg(name)
        if path is None:
            raise FileNotFoundError(f"{name} not found (VOICEBOX_FFMPEG_DIR={os.environ.get('VOICEBOX_FFMPEG_DIR')!r})")
        out = subprocess.run([path, "-hide_banner", "-version"], capture_output=True, text=True, timeout=30, check=True)
        info = {"path": path, "version": out.stdout.splitlines()[0]}
        if name == "ffmpeg":
            enc = subprocess.run([path, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30, check=True)
            names = {line.split()[1] for line in enc.stdout.splitlines() if len(line.split()) > 1 and line.startswith(" A")}
            info["aac"] = "aac" in names
            info["libmp3lame"] = "libmp3lame" in names
            config = out.stdout
            info["lgpl"] = "--enable-gpl" not in config and "--enable-nonfree" not in config
            if not (info["aac"] and info["lgpl"]):
                raise RuntimeError(f"ffmpeg at {path} lacks aac or is not an LGPL build: {info}")
        return info

    def ffmpeg_features() -> dict[str, int | str]:
        """A chaptered M4B (FFMETADATA1 input, as Stories exports) and a preview-copy encode."""
        import tempfile

        from backend.utils.ffmpeg import find_ffmpeg
        from backend.utils.media import PROXY_ENCODERS

        ffmpeg, ffprobe = find_ffmpeg("ffmpeg"), find_ffmpeg("ffprobe")
        if ffmpeg is None or ffprobe is None:
            raise FileNotFoundError("ffmpeg or ffprobe not found")
        run = lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            meta = os.path.join(tmp, "chapters.txt")
            with open(meta, "w", encoding="utf-8") as fh:
                fh.write(";FFMETADATA1\ntitle=Self test\n\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\n"
                         "title=One\n\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=1000\nEND=2000\ntitle=Two\n")
            book = os.path.join(tmp, "book.m4b")
            run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=d=2", "-i", meta,
                 "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1", "-c:a", "aac", "-f", "ipod", book])
            probe = run([ffprobe, "-v", "error", "-show_chapters", "-of", "json", book])
            chapters = len(json.loads(probe.stdout).get("chapters", []))
            if chapters != 2:
                raise RuntimeError(f"chaptered export has {chapters} chapters, expected 2")
            listed = run([ffmpeg, "-hide_banner", "-encoders"]).stdout
            names = {line.split()[1] for line in listed.splitlines() if len(line.split()) > 1 and line.startswith(" V")}
            proxy = next((name for name, _, _ in PROXY_ENCODERS if name in names), None)
            if proxy is None:
                raise RuntimeError("no LGPL video encoder for dubbing preview copies")
            if proxy.startswith("libvpx"):
                run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
                     "-c:v", proxy, "-deadline", "realtime", "-pix_fmt", "yuv420p", os.path.join(tmp, "p.webm")])
        return {"chapters": chapters, "preview_encoder": proxy}

    check("onnxruntime", onnxruntime_info)
    check("python_stretch", python_stretch_info)
    check("parakeet", parakeet_info)
    check("ffmpeg", lambda: tool_info("ffmpeg"))
    check("ffprobe", lambda: tool_info("ffprobe"))
    check("ffmpeg_features", ffmpeg_features)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["ok"] else 1)


# Fast path for release smoke tests: no server, no torch.
if "--self-test-runtimes" in sys.argv:
    _self_test_runtimes()


def _self_test_engines():
    """Check that a frozen build carries the experimental engines' code; print JSON, exit 0/1.

    Imports the ZONOS3-Mini backend and its vendored model code (this loads
    torch and transformers), reads the vendored NOTICE, and normalizes a
    sentence with zyphra-textnorm. No weights are downloaded or loaded.
    """
    import json

    report = {"ok": True}

    def check(name, fn):
        try:
            report[name] = fn()
        except Exception as e:  # every failure is reported
            report[name] = {"error": f"{type(e).__name__}: {e}"}
            report["ok"] = False

    def zonos3_code():
        from importlib import resources

        from backend.backends import zonos3_backend
        from backend.vendor.zonos3_mini import Zonos3MiniConfig, Zonos3MiniForTextToSpeech

        notice = resources.files("backend.vendor.zonos3_mini").joinpath("NOTICE").read_text(encoding="utf-8")
        if "Apache License 2.0" not in notice:
            raise RuntimeError("vendored NOTICE is missing its weights licence line")
        return {
            "revision": zonos3_backend.ZONOS3_HF_REVISION,
            "model_type": Zonos3MiniConfig.model_type,
            "model_class": Zonos3MiniForTextToSpeech.__name__,
        }

    def zyphra_textnorm_info():
        import zyphra_textnorm

        spoken = zyphra_textnorm.Normalizer().normalize("It costs $5.", "en")
        if "five dollars" not in spoken:
            raise RuntimeError(f"unexpected normalization: {spoken!r}")
        return {"normalized": spoken}

    check("zonos3", zonos3_code)
    check("zyphra_textnorm", zyphra_textnorm_info)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["ok"] else 1)


# Release smoke test for the experimental engines; loads torch, no server.
if "--self-test-engines" in sys.argv:
    _self_test_engines()

# Detect backend variant from binary name BEFORE importing backend modules
# so that env-var guards in app.py (e.g. HSA_OVERRIDE_GFX_VERSION) fire at import time.
_binary_name = os.path.basename(sys.executable).lower()
if re.search(r"voicebox-server-rocm(\.exe)?$", _binary_name):
    os.environ["VOICEBOX_BACKEND_VARIANT"] = "rocm"
elif re.search(r"voicebox-server-cuda(\.exe)?$", _binary_name):
    os.environ["VOICEBOX_BACKEND_VARIANT"] = "cuda"
else:
    os.environ.setdefault("VOICEBOX_BACKEND_VARIANT", "cpu")


import logging

# Set up logging FIRST, before any imports that might fail
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stderr,  # Log to stderr so it's captured by Tauri
)
from backend.utils.redact import install_log_redaction

install_log_redaction()
logger = logging.getLogger(__name__)

# Log startup immediately to confirm binary execution
logger.info("=" * 60)
logger.info("voicebox-server starting up...")
logger.info(f"Python version: {sys.version}")
logger.info(f"Executable: {sys.executable}")
logger.info(f"Arguments: {sys.argv}")
logger.info("=" * 60)

try:
    logger.info("Importing argparse...")
    import argparse
    logger.info("Importing uvicorn...")
    import uvicorn
    logger.info("Standard library imports successful")

    # Import the FastAPI app from the backend package
    logger.info("Importing backend.config...")
    from backend import config
    logger.info("Importing backend.database...")
    from backend import database
    logger.info("Importing backend.main (this may take a while due to torch/transformers)...")
    from backend.main import app
    logger.info("Backend imports successful")
except Exception as e:
    logger.error(f"Failed to import required modules: {e}", exc_info=True)
    sys.exit(1)

_watchdog_disabled = False


def disable_watchdog():
    """Disable the parent watchdog so the server keeps running after parent exits."""
    global _watchdog_disabled
    _watchdog_disabled = True
    # Ignore SIGHUP so the server survives when the parent Tauri process exits.
    # On Unix, child processes receive SIGHUP when the parent's session leader
    # exits, which would kill the server even though we want it to persist.
    if sys.platform != "win32":
        import signal
        signal.signal(signal.SIGHUP, signal.SIG_IGN)


def _start_parent_watchdog(parent_pid, data_dir=None):
    """Monitor parent process and exit if it dies.

    This is the clean shutdown mechanism: instead of the Tauri app trying to
    forcefully kill the server (which spawns console windows on Windows),
    the server monitors its parent and shuts itself down gracefully.

    The Tauri app writes a .keep-running sentinel file to data_dir before
    exiting when "remain running after close" is enabled. This is a reliable
    fallback for the HTTP /watchdog/disable request, which can race with
    process exit on Windows.
    """
    import os
    import signal
    import threading
    import time

    # Set up a file logger so we can debug in production
    watchdog_logger = logging.getLogger("watchdog")
    if data_dir:
        try:
            log_dir = os.path.join(data_dir, "logs")
            os.makedirs(log_dir, exist_ok=True)
            fh = logging.FileHandler(os.path.join(log_dir, "watchdog.log"))
            fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            watchdog_logger.addHandler(fh)
        except Exception:
            pass
    watchdog_logger.setLevel(logging.INFO)

    def _is_pid_alive(pid):
        """Check if a process with the given PID exists (cross-platform)."""
        try:
            if sys.platform == "win32":
                import ctypes
                kernel32 = ctypes.windll.kernel32
                PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                if handle:
                    # Check if process has actually exited
                    STILL_ACTIVE = 259
                    exit_code = ctypes.c_ulong()
                    result = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                    kernel32.CloseHandle(handle)
                    if result and exit_code.value == STILL_ACTIVE:
                        return True
                    watchdog_logger.info(f"PID {pid}: exited with code {exit_code.value}")
                    return False
                # OpenProcess failed — check if it's an access error (process exists
                # but we can't open it) vs process not found
                error = ctypes.GetLastError()
                ACCESS_DENIED = 5
                if error == ACCESS_DENIED:
                    return True  # process exists, we just can't open it
                watchdog_logger.info(f"PID {pid}: OpenProcess failed, error={error}")
                return False
            else:
                os.kill(pid, 0)
                return True
        except (OSError, PermissionError):
            return False

    def _watch():
        watchdog_logger.info(f"Parent watchdog started, monitoring PID {parent_pid}, server PID {os.getpid()}")
        # Verify parent is alive before starting the loop
        alive = _is_pid_alive(parent_pid)
        watchdog_logger.info(f"Parent PID {parent_pid} initial check: alive={alive}")
        if not alive:
            watchdog_logger.warning(f"Parent PID {parent_pid} not found on first check — disabling watchdog")
            return
        # Clear any stale .keep-running sentinel from a previous session. The
        # sentinel is only removed by the watchdog when it's consumed during a
        # grace period; if the HTTP /watchdog/disable path wins the race on a
        # "keep running" exit, the sentinel is left on disk. Wipe it here so a
        # future session can't inherit that stale signal.
        if data_dir:
            stale = os.path.join(data_dir, ".keep-running")
            if os.path.exists(stale):
                try:
                    os.remove(stale)
                    watchdog_logger.info("Removed stale .keep-running sentinel from previous session")
                except OSError as e:
                    watchdog_logger.warning(f"Failed to remove stale sentinel: {e}")
        while True:
            if _watchdog_disabled:
                watchdog_logger.info("Watchdog disabled (keep server running), stopping monitor")
                return
            if not _is_pid_alive(parent_pid):
                # Parent is gone. Before shutting down, give the app a moment
                # to send /watchdog/disable — there is a race where the Tauri
                # RunEvent::Exit handler sends the disable request while we are
                # mid-iteration (already past the _watchdog_disabled check above).
                watchdog_logger.info(f"Parent process {parent_pid} gone, waiting for possible disable request...")
                time.sleep(1)
                if _watchdog_disabled:
                    watchdog_logger.info("Watchdog was disabled during grace period, keeping server alive")
                    return
                # Check for sentinel file written by Tauri before exit.
                # This catches the case where the HTTP disable request
                # didn't arrive before the parent process died (common
                # on Windows where process teardown is fast).
                sentinel = os.path.join(data_dir, ".keep-running") if data_dir else None
                if sentinel and os.path.exists(sentinel):
                    watchdog_logger.info("Found .keep-running sentinel file, keeping server alive")
                    try:
                        os.remove(sentinel)
                    except OSError:
                        pass
                    return
                watchdog_logger.info("Watchdog still enabled after grace period, shutting down server...")
                if sys.platform == "win32":
                    # sys.exit triggers SystemExit, allowing uvicorn to run
                    # shutdown handlers. os.kill(SIGTERM) on Windows calls
                    # TerminateProcess which hard-kills without cleanup.
                    os._exit(0)
                else:
                    os.kill(os.getpid(), signal.SIGTERM)
                return
            time.sleep(2)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description="voicebox backend server")
        parser.add_argument(
            "--host",
            type=str,
            default="127.0.0.1",
            help="Host to bind to (use 0.0.0.0 for remote access)",
        )
        parser.add_argument(
            "--port",
            type=int,
            default=8000,
            help="Port to bind to",
        )
        parser.add_argument(
            "--data-dir",
            type=str,
            default=None,
            help="Data directory for database, profiles, and generated audio",
        )
        parser.add_argument(
            "--parent-pid",
            type=int,
            default=None,
            help="PID of parent process to monitor; server exits when parent dies",
        )
        parser.add_argument(
            "--version",
            action="store_true",
            help="Print version and exit (handled above, kept for argparse help)",
        )
        args = parser.parse_args()

        if args.parent_pid is not None and args.parent_pid <= 0:
            parser.error("--parent-pid must be a positive integer")

        logger.info(f"Backend variant: {os.environ.get('VOICEBOX_BACKEND_VARIANT', 'cpu').upper()}")

        # Register parent watchdog to start after server is fully ready
        if args.parent_pid is not None:
            _parent_pid = args.parent_pid
            _data_dir = args.data_dir
            @app.on_event("startup")
            async def _on_startup():
                _start_parent_watchdog(_parent_pid, _data_dir)

        logger.info(f"Parsed arguments: host={args.host}, port={args.port}, data_dir={args.data_dir}")

        # Set data directory if provided
        if args.data_dir:
            logger.info(f"Setting data directory to: {args.data_dir}")
            config.set_data_dir(args.data_dir)

        # Initialize database after data directory is set
        logger.info("Initializing database...")
        database.init_db()
        logger.info("Database initialized successfully")

        logger.info(f"Starting uvicorn server on {args.host}:{args.port}...")
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level="info",
        )
    except Exception as e:
        logger.error(f"Server startup failed: {e}", exc_info=True)
        sys.exit(1)
