#!/usr/bin/env python3
"""Fetch or build the LGPL ffmpeg/ffprobe sidecars Tauri bundles.

Usage:
    python scripts/fetch_ffmpeg.py <rust-target-triple> [--dest DIR] [--cache-dir DIR]
                                   [--method auto|btbn|source] [--jobs N]

Produces <dest>/ffmpeg-<triple>[.exe], <dest>/ffprobe-<triple>[.exe] and
<dest>/FFMPEG-NOTICE.txt (rendered from tauri/src-tauri/licenses/FFMPEG-NOTICE.in.txt).

Every desktop target builds the official FFmpeg source tarball (plus LAME,
and zlib on Windows) with a minimal LGPL configure: audio processing,
stream-copy video, thumbnails, and the OS H.264 encoder (VideoToolbox on
macOS, Media Foundation on Windows). Windows builds natively under MSYS2
MINGW64 or cross-compiles from Linux with mingw-w64. --method btbn downloads
BtbN/FFmpeg-Builds' static LGPL build instead (Linux/Windows; ~270 MB,
LGPL-3.0), kept as a fallback.

Every result is verified: no --enable-gpl / --enable-nonfree in the embedded
configuration, the native "aac" encoder present, ffprobe runnable, and for
Windows only system DLLs imported. A Windows cross build runs under wine when
it is installed; other foreign binaries get the static configuration check.

Only the Python standard library is used, so CI can run it before any venv.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "tauri" / "src-tauri" / "binaries"
NOTICE_TEMPLATE = REPO_ROOT / "tauri" / "src-tauri" / "licenses" / "FFMPEG-NOTICE.in.txt"

# One FFmpeg release branch everywhere. BtbN publishes rolling static builds of
# the current release branches only (n7.1 is gone), so the pin is the branch;
# the exact revision is recorded in FFMPEG-NOTICE.txt.
FFMPEG_SERIES = "8.1"
FFMPEG_SOURCE_VERSION = "8.1.4"
FFMPEG_SOURCE_URL = f"https://ffmpeg.org/releases/ffmpeg-{FFMPEG_SOURCE_VERSION}.tar.xz"
FFMPEG_SOURCE_SHA256 = "8155bdaf6640bfcec206d543a152832d1737a225eb64edf7d9e4f912f0f04bac"
# LAME (LGPL-2.0-or-later) for MP3 export; FFmpeg's libmp3lame wrapper stays LGPL.
LAME_VERSION = "3.100"
LAME_SOURCE_URL = f"https://downloads.sourceforge.net/project/lame/lame/{LAME_VERSION}/lame-{LAME_VERSION}.tar.gz"
LAME_SOURCE_SHA256 = "ddfe36cab873794038ae2c1210557ad34857a4b6bdc515785d1da9e175b1da1e"
# zlib (Zlib licence) for Windows only; macOS and Linux use the system libz.
ZLIB_VERSION = "1.3.1"
ZLIB_SOURCE_URL = f"https://zlib.net/fossils/zlib-{ZLIB_VERSION}.tar.gz"
ZLIB_SOURCE_SHA256 = "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23"
# libvpx (BSD-3-Clause) on Linux, for the dubbing editor's web-playable preview
# copies; macOS and Windows use the OS H.264 encoder instead.
LIBVPX_VERSION = "1.17.0"
LIBVPX_SOURCE_URL = f"https://github.com/webmproject/libvpx/archive/refs/tags/v{LIBVPX_VERSION}.tar.gz"
LIBVPX_SOURCE_SHA256 = "1020f184046187baa2985dbde38e0691f49c44088bca7a1842b0236c6081dc0a"
MINGW_PREFIX = "x86_64-w64-mingw32-"
BTBN_TAG = os.environ.get("FFMPEG_BTBN_TAG", "latest")
BTBN_BASE = "https://github.com/BtbN/FFmpeg-Builds/releases/download"

BTBN_ASSETS = {
    "x86_64-unknown-linux-gnu": f"ffmpeg-n{FFMPEG_SERIES}-latest-linux64-lgpl-{FFMPEG_SERIES}.tar.xz",
    "aarch64-unknown-linux-gnu": f"ffmpeg-n{FFMPEG_SERIES}-latest-linuxarm64-lgpl-{FFMPEG_SERIES}.tar.xz",
    "x86_64-pc-windows-msvc": f"ffmpeg-n{FFMPEG_SERIES}-latest-win64-lgpl-{FFMPEG_SERIES}.zip",
    "aarch64-pc-windows-msvc": f"ffmpeg-n{FFMPEG_SERIES}-latest-winarm64-lgpl-{FFMPEG_SERIES}.zip",
}
# Built from source by default. Linux and Windows can fall back to BtbN
# (--method btbn), but BtbN's static LGPL builds are ~270-285 MB for
# ffmpeg+ffprobe and LGPL-3.0 (--enable-version3); the minimal build here is
# ~25 MB and LGPL-2.1. Windows builds natively under MSYS2 MINGW64 or as a
# mingw-w64 cross build from Linux.
SOURCE_TRIPLES = {
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "x86_64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc",
}

# Minimal LGPL configure. Video is always stream-copied, so only parsers and
# bitstream filters are needed for it, plus decoders for probing/thumbnails.
COMPONENTS = {
    "protocol": "file,pipe",
    "indev": "lavfi",
    "demuxer": "mov,matroska,mp3,wav,w64,flac,ogg,aac,ac3,eac3,aiff,caf,avi,mpegts,concat,s16le,f32le,image2,ffmetadata",
    "muxer": "mp4,mov,ipod,matroska,webm,wav,w64,mp3,adts,flac,ogg,opus,s16le,f32le,null,image2,streamhash",
    "decoder": "aac,aac_latm,mp3,mp3float,opus,vorbis,flac,alac,ac3,eac3,pcm_*,h264,hevc,vp8,vp9,mjpeg,png,rawvideo,wrapped_avframe",
    "encoder": "aac,libmp3lame,pcm_s16le,pcm_s24le,pcm_f32le,flac,mjpeg,rawvideo,wrapped_avframe",
    "parser": "aac,aac_latm,ac3,flac,mpegaudio,opus,vorbis,h264,hevc,vp8,vp9,mjpeg,png",
    "bsf": "aac_adtstoasc,h264_mp4toannexb,hevc_mp4toannexb,extract_extradata,vp9_superframe",
    "filter": (
        "aresample,atempo,aformat,volume,amix,adelay,loudnorm,alimiter,apad,atrim,"
        "concat,scale,format,null,anull,trim,asetpts,setpts,anullsrc,asplit,amerge,pan,"
        "afade,acrossfade,silencedetect,volumedetect,ebur128,channelsplit,sine,color"
    ),
}
FORBIDDEN_FLAGS = (
    "--enable-gpl",
    "--enable-nonfree",
    "--enable-libx264",
    "--enable-libx265",
    "--enable-libfdk-aac",
    "--enable-librubberband",
)
DARWIN_MIN_VERSION = "11.0"  # tauri.conf.json bundle.macOS.minimumSystemVersion


def log(msg):
    print(f"[fetch_ffmpeg] {msg}", flush=True)


def exe_suffix(triple):
    return ".exe" if "windows" in triple else ""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, attempts=4, sha256=None):
    if dest.exists() and dest.stat().st_size > 0 and (sha256 is None or sha256_file(dest) == sha256):
        log(f"cached {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            log(f"downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "voicebox-fetch-ffmpeg"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, 1 << 20)
            if sha256 is not None and sha256_file(tmp) != sha256:
                tmp.unlink()
                raise SystemExit(f"{url}: sha256 mismatch (expected {sha256})")
            tmp.replace(dest)
            return dest
        except OSError as e:
            log(f"download failed ({e}), attempt {attempt}/{attempts}")
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)
    return dest


def darwin_cross(triple):
    arch = triple.split("-")[0]
    host_arch = {"arm64": "aarch64", "x86_64": "x86_64"}.get(platform.machine(), platform.machine())
    return sys.platform == "darwin" and host_arch != arch


def windows_cross(triple):
    return "windows" in triple and sys.platform not in ("win32", "cygwin", "msys")


def arch_cflags(triple):
    arch = triple.split("-")[0]
    if "apple-darwin" in triple:
        clang_arch = "arm64" if arch == "aarch64" else arch
        return f"-arch {clang_arch} -mmacosx-version-min={DARWIN_MIN_VERSION}"
    return ""


def source_configure_flags(triple, deps_prefix="DEPS_PREFIX"):
    arch = triple.split("-")[0]
    cflags = f"{arch_cflags(triple)} -I{deps_prefix}/include".strip()
    ldflags = f"{arch_cflags(triple)} -L{deps_prefix}/lib".strip()
    if "windows" in triple:
        # No libgcc/winpthreads/zlib DLLs: ffmpeg uses Win32 threads and
        # everything else links statically.
        ldflags += " -static -static-libgcc"
    flags = [
        "--disable-everything",
        "--disable-autodetect",
        "--disable-network",
        "--disable-doc",
        "--disable-debug",
        "--disable-ffplay",
        "--enable-avdevice",
        "--enable-ffmpeg",
        "--enable-ffprobe",
        "--enable-static",
        "--disable-shared",
        "--enable-pic",
        "--enable-zlib",
        "--enable-libmp3lame",
        f"--extra-cflags={cflags}",
        f"--extra-ldflags={ldflags}",
    ]
    for kind, names in COMPONENTS.items():
        flags.append(f"--enable-{kind}={names}")
    if "apple-darwin" in triple:
        flags += [
            "--enable-videotoolbox",
            "--enable-encoder=h264_videotoolbox,hevc_videotoolbox",
        ]
        if darwin_cross(triple):
            flags += ["--enable-cross-compile", f"--arch={arch}", "--target-os=darwin"]
    if "linux" in triple:
        flags += ["--enable-libvpx", "--enable-encoder=libvpx_vp8,libvpx_vp9"]
    if "windows" in triple:
        flags += [
            "--enable-w32threads",
            "--enable-mediafoundation",
            # mfenc.c in 8.1 needs the D3D11 hwcontext types even for system-memory input.
            "--enable-d3d11va",
            "--enable-encoder=h264_mf",
        ]
        if windows_cross(triple):
            flags += ["--enable-cross-compile", f"--cross-prefix={MINGW_PREFIX}", "--target-os=mingw32", f"--arch={arch}"]
    if arch == "x86_64" and not shutil.which("nasm"):
        flags.append("--disable-x86asm")
    assert not set(flags) & set(FORBIDDEN_FLAGS)
    return flags


def build_zlib(triple, work, cache_dir, prefix, jobs):
    tarball = download(ZLIB_SOURCE_URL, cache_dir / Path(ZLIB_SOURCE_URL).name, sha256=ZLIB_SOURCE_SHA256)
    with tarfile.open(tarball) as tf:
        tf.extractall(work, filter="data")
    src_dir = work / f"zlib-{ZLIB_VERSION}"
    log("building zlib " + ZLIB_VERSION)
    tool_prefix = MINGW_PREFIX if windows_cross(triple) else ""
    subprocess.run(
        ["make", f"-j{jobs}", "-f", "win32/Makefile.gcc", f"PREFIX={tool_prefix}", "libz.a"],
        cwd=src_dir,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    (prefix / "include").mkdir(parents=True, exist_ok=True)
    (prefix / "lib").mkdir(parents=True, exist_ok=True)
    for header in ("zlib.h", "zconf.h"):
        shutil.copy2(src_dir / header, prefix / "include" / header)
    shutil.copy2(src_dir / "libz.a", prefix / "lib" / "libz.a")
    return (src_dir / "LICENSE").read_text(errors="replace")


def build_libvpx(triple: str, work: Path, cache_dir: Path, prefix: Path, jobs: int) -> str:
    """Build static libvpx into ``prefix``; returns its LICENSE and PATENTS text."""
    tarball = download(LIBVPX_SOURCE_URL, cache_dir / f"libvpx-{LIBVPX_VERSION}.tar.gz", sha256=LIBVPX_SOURCE_SHA256)
    with tarfile.open(tarball) as tf:
        tf.extractall(work, filter="data")
    src_dir = work / f"libvpx-{LIBVPX_VERSION}"
    configure = [
        "sh", "./configure", f"--prefix={prefix}", "--enable-static", "--disable-shared", "--enable-pic",
        "--disable-examples", "--disable-tools", "--disable-docs", "--disable-unit-tests",
        "--disable-decode-perf-tests", "--disable-encode-perf-tests", "--enable-vp8", "--enable-vp9",
    ]
    if shutil.which("nasm"):
        configure.append("--as=nasm")
    else:
        log("nasm not found; building libvpx without assembly (slower previews only)")
        configure.append("--target=generic-gnu")
    log("building libvpx " + LIBVPX_VERSION)
    subprocess.run(configure, cwd=src_dir, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["make", f"-j{jobs}", "install"], cwd=src_dir, check=True, stdout=subprocess.DEVNULL)
    return (src_dir / "LICENSE").read_text(errors="replace") + "\n\n" + (src_dir / "PATENTS").read_text(errors="replace")


def build_lame(triple, work, cache_dir, prefix, jobs):
    tarball = download(LAME_SOURCE_URL, cache_dir / Path(LAME_SOURCE_URL).name, sha256=LAME_SOURCE_SHA256)
    with tarfile.open(tarball) as tf:
        tf.extractall(work, filter="data")
    src_dir = work / f"lame-{LAME_VERSION}"
    # Same fix Homebrew applies: the export list names a symbol 3.100 no
    # longer defines, which breaks linking on macOS.
    sym = src_dir / "include" / "libmp3lame.sym"
    sym.write_text(sym.read_text().replace("lame_init_old\n", ""))
    pic = "" if "windows" in triple else "-fPIC"
    env = dict(os.environ, CFLAGS=f"-O2 {pic} {arch_cflags(triple)}".strip())
    configure = [
        "sh",
        "./configure",
        f"--prefix={prefix}",
        "--enable-static",
        "--disable-shared",
        "--disable-frontend",
        "--disable-gtktest",
    ]
    if darwin_cross(triple):
        configure.append(f"--host={triple.split('-')[0]}-apple-darwin")
    if windows_cross(triple):
        configure.append(f"--host={MINGW_PREFIX.rstrip('-')}")
    log("building LAME " + LAME_VERSION)
    subprocess.run(configure, cwd=src_dir, env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["make", f"-j{jobs}", "install"], cwd=src_dir, env=env, check=True, stdout=subprocess.DEVNULL)
    return (src_dir / "COPYING").read_text(errors="replace")


def build_from_source(triple, work, cache_dir, jobs):
    tarball = download(FFMPEG_SOURCE_URL, cache_dir / Path(FFMPEG_SOURCE_URL).name, sha256=FFMPEG_SOURCE_SHA256)
    digest = sha256_file(tarball)
    deps_prefix = work / "deps"
    lame_licence = build_lame(triple, work, cache_dir, deps_prefix, jobs)
    zlib_licence = build_zlib(triple, work, cache_dir, deps_prefix, jobs) if "windows" in triple else None
    vpx_licence = build_libvpx(triple, work, cache_dir, deps_prefix, jobs) if "linux" in triple else None
    flags = source_configure_flags(triple, deps_prefix.as_posix())
    if "--disable-x86asm" in flags:
        log("nasm not found; building without x86 assembly (slower video decode only)")
    src_dir = work / f"ffmpeg-{FFMPEG_SOURCE_VERSION}"
    log(f"extracting {tarball.name}")
    with tarfile.open(tarball) as tf:
        tf.extractall(work, filter="data")
    log("configure " + " ".join(flags))
    try:
        pkg_path = os.pathsep.join(filter(None, [str(deps_prefix / "lib" / "pkgconfig"), os.environ.get("PKG_CONFIG_PATH")]))
        env = dict(os.environ, PKG_CONFIG_PATH=pkg_path)
        subprocess.run(["sh", "./configure", *flags, "--pkg-config-flags=--static"], cwd=src_dir, check=True, env=env)
    except subprocess.CalledProcessError:
        config_log = src_dir / "ffbuild" / "config.log"
        if config_log.exists():
            sys.stderr.write("".join(config_log.read_text(errors="replace").splitlines(True)[-60:]))
        raise
    suffix = exe_suffix(triple)
    subprocess.run(["make", f"-j{jobs}", f"ffmpeg{suffix}", f"ffprobe{suffix}"], cwd=src_dir, check=True)
    licence_text = (
        (src_dir / "COPYING.LGPLv2.1").read_text()
        + f"\n\n------------------------------------------------------------------------\n"
        + f"LAME {LAME_VERSION} (libmp3lame, statically linked into ffmpeg)\n"
        + f"Source code: {LAME_SOURCE_URL}\n\n"
        + lame_licence
    )
    sources = f"{FFMPEG_SOURCE_URL} and {LAME_SOURCE_URL}"
    if zlib_licence:
        licence_text += (
            "\n\n------------------------------------------------------------------------\n"
            + f"zlib {ZLIB_VERSION} (statically linked into ffmpeg and ffprobe)\n"
            + f"Source code: {ZLIB_SOURCE_URL}\n\n"
            + zlib_licence
        )
        sources += f" and {ZLIB_SOURCE_URL}"
    if vpx_licence:
        licence_text += (
            "\n\n------------------------------------------------------------------------\n"
            + f"libvpx {LIBVPX_VERSION} (BSD-3-Clause, statically linked into ffmpeg)\n"
            + f"Source code: {LIBVPX_SOURCE_URL}\n\n"
            + vpx_licence
        )
        sources += f" and {LIBVPX_SOURCE_URL}"
    return {
        "ffmpeg": src_dir / f"ffmpeg{suffix}",
        "ffprobe": src_dir / f"ffprobe{suffix}",
        "licence_text": licence_text,
        "origin": "built from the official source tarball by scripts/fetch_ffmpeg.py",
        "source_url": sources,
        "sha256": digest,
    }


def fetch_btbn(triple, work, cache_dir):
    asset = BTBN_ASSETS[triple]
    url = f"{BTBN_BASE}/{BTBN_TAG}/{asset}"
    archive = download(url, cache_dir / BTBN_TAG / asset)
    digest = sha256_file(archive)
    suffix = exe_suffix(triple)
    wanted = {f"bin/ffmpeg{suffix}": "ffmpeg", f"bin/ffprobe{suffix}": "ffprobe", "LICENSE.txt": "licence"}
    found = {}
    log(f"extracting {asset} (sha256 {digest})")
    if asset.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                rel = name.split("/", 1)[-1]
                if rel in wanted:
                    out = work / Path(rel).name
                    with zf.open(name) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    out.chmod(0o755)
                    found[wanted[rel]] = out
    else:
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                rel = member.name.split("/", 1)[-1]
                if rel in wanted and member.isfile():
                    out = work / Path(rel).name
                    with tf.extractfile(member) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    out.chmod(0o755)
                    found[wanted[rel]] = out
    missing = {"ffmpeg", "ffprobe", "licence"} - found.keys()
    if missing:
        raise SystemExit(f"{asset} is missing {sorted(missing)}")
    return {
        "ffmpeg": found["ffmpeg"],
        "ffprobe": found["ffprobe"],
        "licence_text": found["licence"].read_text(errors="replace"),
        "origin": f"{url} (BtbN/FFmpeg-Builds, LGPL static variant; build scripts https://github.com/BtbN/FFmpeg-Builds)",
        "source_url": None,  # filled from the embedded version once known
        "sha256": digest,
    }


def embedded_configuration(binary):
    """Return (version, configuration) read straight from the executable's bytes."""
    data = Path(binary).read_bytes()
    version = None
    for m in re.finditer(rb"\x00(n?(\d+\.\d+)(?:\.\d+)?(?:-[\x21-\x7e]+)?)\x00", data):
        if m.group(2).decode() == FFMPEG_SERIES:
            version = m.group(1).decode()
            break
    configs = [s for s in re.findall(rb"[\x20-\x7e]{40,}", data) if s.count(b" --") >= 4 and b"--enable" in s]
    configuration = max(configs, key=len).decode() if configs else None
    return version, configuration


def host_runner(triple):
    """Command prefix that runs the target's binaries here (wine for a Windows cross build)."""
    if windows_cross(triple) and shutil.which("wine"):
        return ["wine"]
    return []


def try_run(cmd):
    try:
        env = dict(os.environ, WINEDEBUG="-all")
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    except OSError:
        return None


# MinGW runtime and third-party DLLs a self-contained ffmpeg.exe must not import.
FOREIGN_DLL = re.compile(r"^(lib.*|zlib.*|.*mp3lame.*)\.dll$", re.I)


def check_windows_imports(binary):
    objdump = shutil.which(f"{MINGW_PREFIX}objdump") or shutil.which("objdump")
    if not objdump:
        log(f"objdump not found; skipped the DLL import check for {binary.name}")
        return None
    out = subprocess.run([objdump, "-p", str(binary)], capture_output=True, text=True, check=True).stdout
    dlls = sorted(set(re.findall(r"DLL Name: (\S+)", out)), key=str.lower)
    foreign = [d for d in dlls if FOREIGN_DLL.match(d)]
    if foreign:
        raise SystemExit(f"{binary.name} imports non-system DLLs: {foreign}")
    log(f"{binary.name} imports only system DLLs: {', '.join(dlls)}")
    return dlls


def verify(ffmpeg, ffprobe, triple):
    _, configuration = embedded_configuration(ffmpeg)
    if "windows" in triple:
        for binary in (ffmpeg, ffprobe):
            check_windows_imports(binary)
    runner = host_runner(triple)
    run = try_run([*runner, str(ffmpeg), "-hide_banner", "-version"])
    runnable = run is not None and run.returncode == 0
    version_line = None
    licence = None
    if runnable:
        lines = run.stdout.splitlines()
        version_line = lines[0].split(" Copyright")[0]
        cfg = next((l for l in lines if l.startswith("configuration:")), None)
        configuration = cfg.split(":", 1)[1].strip() if cfg else configuration
        print("\n".join(lines[:3]))
        enc = try_run([*runner, str(ffmpeg), "-hide_banner", "-encoders"])
        if enc is None or not re.search(r"^\s*A\S*\s+aac\s", enc.stdout, re.M):
            raise SystemExit("ffmpeg has no native aac encoder")
        encoders = sorted(set(re.findall(r"^\s*[AV]\S*\s+(aac|libmp3lame|h264_mf|h264_videotoolbox|libvpx|libvpx-vp9|mjpeg)\s", enc.stdout, re.M)))
        log(f"encoders of note: {', '.join(encoders)}")
        if "linux" in triple and "libvpx" not in encoders:
            raise SystemExit("the Linux build has no libvpx encoder for preview copies")
        demux = try_run([*runner, str(ffmpeg), "-hide_banner", "-demuxers"])
        if demux is None or not re.search(r"^\s*D\S*\s+ffmetadata\s", demux.stdout, re.M):
            raise SystemExit("ffmpeg can't read FFMETADATA1 files (Stories chapter exports)")
        probe = try_run([*runner, str(ffprobe), "-hide_banner", "-version"])
        if probe is None or probe.returncode != 0:
            raise SystemExit("ffprobe does not run")
        lic = try_run([*runner, str(ffmpeg), "-hide_banner", "-L"])
        if lic is not None:
            m = re.search(r"GNU (Lesser )?General Public License.*?version ([\d.]+)( of the License, or)?", lic.stdout, re.S)
            if m:
                if not m.group(1):
                    raise SystemExit("ffmpeg -L reports the GPL, not the LGPL")
                number = m.group(2) if "." in m.group(2) else f"{m.group(2)}.0"
                licence = f"LGPL-{number}{'-or-later' if m.group(3) else ''}"
    else:
        log(f"{ffmpeg.name} cannot run on this host; static configuration check only")
        if not (b"aac" in Path(ffmpeg).read_bytes()):
            raise SystemExit("no aac encoder string in ffmpeg")
        version, _ = embedded_configuration(ffmpeg)
        version_line = f"ffmpeg version {version}" if version else "ffmpeg (version string not found)"
    if not configuration:
        raise SystemExit(f"could not read the configure flags of {ffmpeg}")
    tokens = set(configuration.split())
    for bad in FORBIDDEN_FLAGS:
        if bad in tokens:
            raise SystemExit(f"licence check failed: {bad} in configuration")
    if licence is None:
        licence = "LGPL-3.0-or-later" if "--enable-version3" in configuration else "LGPL-2.1-or-later"
    return {"runnable": runnable, "version_line": version_line, "configuration": configuration, "licence": licence}


def render_notice(dest, triple, result, check):
    version_line = check["version_line"]
    source_url = result["source_url"]
    if source_url is None:
        m = re.search(r"version (n\d+(?:\.\d+)+)", version_line or "")
        tag = m.group(1) if m else f"release/{FFMPEG_SERIES}"
        source_url = f"https://github.com/FFmpeg/FFmpeg/tree/{tag} (also https://ffmpeg.org/releases/)"
    configuration = "\n".join("  " + flag for flag in re.findall(r"(?:'[^']*'|\S)+", check["configuration"]))
    text = NOTICE_TEMPLATE.read_text().format(
        licence=check["licence"],
        version_line=version_line,
        triple=triple,
        origin=result["origin"],
        source_url=source_url,
        sha256=result["sha256"],
        configuration=configuration,
        licence_text=result["licence_text"].strip(),
    )
    (dest / "FFMPEG-NOTICE.txt").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("triple", help="Rust target triple, e.g. x86_64-unknown-linux-gnu")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "voicebox-ffmpeg")
    parser.add_argument("--method", choices=["auto", "btbn", "source"], default="auto")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = parser.parse_args()

    triple = args.triple
    method = args.method
    if method == "auto":
        method = "source" if triple in SOURCE_TRIPLES else "btbn"
    if method == "btbn" and triple not in BTBN_ASSETS:
        raise SystemExit(f"no BtbN LGPL build for {triple}; use --method source")
    if method == "source" and triple != "x86_64-pc-windows-msvc" and "windows" in triple:
        raise SystemExit(f"no source recipe for {triple}")

    suffix = exe_suffix(triple)
    dest = args.dest.resolve()
    cache_dir = args.cache_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)

    build_key = None
    built_cache = None
    if method == "source":
        build_key = hashlib.sha256(
            json.dumps(
                [FFMPEG_SOURCE_VERSION, LAME_VERSION, ZLIB_VERSION, LIBVPX_VERSION, LIBVPX_SOURCE_SHA256, triple,
                 source_configure_flags(triple)]
            ).encode()
        ).hexdigest()[:16]
        built_cache = cache_dir / "built" / f"{triple}-{build_key}"

    with tempfile.TemporaryDirectory(prefix="voicebox-ffmpeg-") as tmp:
        work = Path(tmp)
        if built_cache and (built_cache / "result.json").exists():
            log(f"using cached build {built_cache}")
            result = json.loads((built_cache / "result.json").read_text())
            result["ffmpeg"] = built_cache / f"ffmpeg{suffix}"
            result["ffprobe"] = built_cache / f"ffprobe{suffix}"
        elif method == "source":
            result = build_from_source(triple, work, cache_dir, args.jobs)
        else:
            result = fetch_btbn(triple, work, cache_dir)

        check = verify(Path(result["ffmpeg"]), Path(result["ffprobe"]), triple)

        if built_cache and not (built_cache / "result.json").exists():
            built_cache.mkdir(parents=True, exist_ok=True)
            for name in ("ffmpeg", "ffprobe"):
                shutil.copy2(result[name], built_cache / f"{name}{suffix}")
            meta = {k: v for k, v in result.items() if k not in ("ffmpeg", "ffprobe")}
            (built_cache / "result.json").write_text(json.dumps(meta))

        outputs = []
        for name in ("ffmpeg", "ffprobe"):
            out = dest / f"{name}-{triple}{suffix}"
            shutil.copyfile(result[name], out)
            out.chmod(0o755)
            outputs.append(out)
        render_notice(dest, triple, result, check)

    for out in outputs:
        log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    log(f"wrote {dest / 'FFMPEG-NOTICE.txt'}")
    print(
        f"LICENCE OK: ffmpeg {check['version_line'].removeprefix('ffmpeg version ').split(' ')[0]} "
        f"for {triple} is {check['licence']} (no --enable-gpl, no --enable-nonfree; "
        f"{'runtime' if check['runnable'] else 'static'} check; via {method})"
    )


if __name__ == "__main__":
    main()
