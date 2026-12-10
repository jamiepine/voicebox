#!/usr/bin/env python3
"""Generate THIRD_PARTY_NOTICES.md from the dependencies the installers bundle.

Python sidecar : pip-licenses, run against the environment this script runs in
                 (build it exactly as release.yml does: backend/requirements.txt,
                 then backend/requirements-nodeps.txt).
JavaScript app : license-checker-rseidelsohn over the app, web and tauri
                 workspaces (production dependencies only; needs `bun install`).
Tauri shell    : cargo metadata --locked on tauri/src-tauri (normal, non-dev,
                 non-build dependencies).

Usage:
    python scripts/generate-third-party-notices.py            # write the file
    python scripts/generate-third-party-notices.py --check-inputs
        # cheap staleness check for CI: only compares the input hash recorded
        # in the file with the current requirements files and lockfiles.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "THIRD_PARTY_NOTICES.md"
HASH_RE = re.compile(r"^<!-- inputs-sha256: ([0-9a-f]{64}) -->$", re.M)

INPUT_FILES = [
    "backend/requirements.txt",
    "backend/requirements-nodeps.txt",
    "backend/requirements-mlx.txt",
    "backend/requirements-rocm.txt",
    "bun.lock",
    "tauri/src-tauri/Cargo.lock",
    "tauri/src-tauri/Cargo.toml",
    "legal/gpl-source-pins.env",
]

COPYLEFT = re.compile(r"GPL|LGPL|AGPL|MPL|EPL|CDDL|Mozilla", re.I)
WORKSPACE_PACKAGES = {"@voicebox/app", "@voicebox/web", "@voicebox/tauri", "voicebox"}

GPL_COMPONENTS = [
    ("pedalboard", "GPL-3.0", "https://github.com/spotify/pedalboard"),
    ("espeak-ng (bundled by espeakng-loader)", "GPL-3.0-or-later", "https://github.com/espeak-ng/espeak-ng"),
    ("espeak-ng fork (statically linked into piper_phonemize)", "GPL-3.0-or-later", "https://github.com/csukuangfj/espeak-ng"),
    ("phonemizer-fork", "GPL-3.0", "https://github.com/bootphon/phonemizer"),
    ("pykakasi", "GPL-3.0-or-later", "https://codeberg.org/miurahr/pykakasi"),
    ("piper_phonemize", "GPL-3.0", "https://github.com/rhasspy/piper-phonemize"),
]

PINS = dict(
    line.split("=", 1)
    for line in (ROOT / "legal" / "gpl-source-pins.env").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
)

# Wheels whose version depends on the platform and backend being built.
PLATFORM_VERSIONED = {"torch", "torchaudio", "torchvision"}

# Packages whose metadata is missing or misleading. Keys are normalised names.
LICENCE_OVERRIDES = {
    "pedalboard": "GPL-3.0",
    "piper-phonemize": "GPL-3.0 (LICENSE.md in the wheel; bundles espeak-ng)",
    "espeakng-loader": "MIT wrapper; bundles espeak-ng (GPL-3.0-or-later)",
}

APPLE_SILICON_PACKAGES = [
    ("mlx", "MIT", "https://github.com/ml-explore/mlx"),
    ("mlx-lm", "MIT", "https://github.com/ml-explore/mlx-lm"),
    ("mlx-audio", "MIT", "https://github.com/Blaizzy/mlx-audio"),
    ("miniaudio", "MIT", "https://github.com/irmen/pyminiaudio"),
    ("parakeet-mlx", "Apache-2.0", "https://github.com/senstella/parakeet-mlx"),
    ("dacite", "MIT", "https://github.com/konradhalas/dacite"),
]

# Downloaded model weights whose licence requires attribution. The installers
# carry no weights; these notices travel with the app because it fetches them.
# (model, licence, creator and original, copy Voicebox downloads, changes made to it)
ATTRIBUTED_WEIGHTS = [
    (
        "Parakeet TDT 0.6B v3 (speech to text)",
        "CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)",
        "NVIDIA Corporation, https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3",
        "Apple Silicon: https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3; "
        "other platforms: https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx",
        "Converted to MLX (cast to bfloat16 when loaded) and to ONNX with 8-bit integer quantization; "
        "not otherwise modified",
    ),
]


def ffmpeg_components() -> list[tuple[str, str, str, str]]:
    """The desktop app's FFmpeg sidecars, from the pins in scripts/fetch_ffmpeg.py."""
    spec = importlib.util.spec_from_file_location("fetch_ffmpeg", ROOT / "scripts" / "fetch_ffmpeg.py")
    pins = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pins)
    return [
        ("FFmpeg (ffmpeg, ffprobe)", pins.FFMPEG_SOURCE_VERSION, "LGPL-2.1-or-later", pins.FFMPEG_SOURCE_URL),
        ("LAME (MP3 export)", pins.LAME_VERSION, "LGPL-2.0-or-later", pins.LAME_SOURCE_URL),
        ("zlib (Windows build only)", pins.ZLIB_VERSION, "Zlib", pins.ZLIB_SOURCE_URL),
        ("libvpx (Linux build only)", pins.LIBVPX_VERSION, "BSD-3-Clause", pins.LIBVPX_SOURCE_URL),
    ]


def inputs_hash() -> str:
    digest = hashlib.sha256()
    for name in INPUT_FILES:
        path = ROOT / name
        digest.update(name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") if path.exists() else b"-")
    digest.update(repr(ffmpeg_components()).encode())
    return digest.hexdigest()


def run(cmd, cwd=None) -> str:
    return subprocess.run(
        cmd, cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def python_packages():
    pip_licenses = shutil.which("pip-licenses")
    if not pip_licenses:
        sys.exit("pip-licenses not found: pip install pip-licenses in the sidecar environment")
    raw = run([pip_licenses, "--format=json", "--with-urls", "--from=mixed"])
    skip = {"pip-licenses", "prettytable", "wcwidth", "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pip", "setuptools", "wheel"}
    rows = []
    for item in json.loads(raw):
        if item["Name"].lower() in skip:
            continue
        lines = [ln.strip() for ln in item["License"].splitlines() if ln.strip()]
        licence = lines[0][:80] if lines else "UNKNOWN"
        if len(lines) > 1:
            licence += " (text in package)"
        key = re.sub(r"[-_.]+", "-", item["Name"]).lower()
        licence = LICENCE_OVERRIDES.get(key, licence)
        version = item["Version"]
        if key in PLATFORM_VERSIONED:
            version = "varies by platform build"
        rows.append((item["Name"], version, licence, "" if item.get("URL") in (None, "UNKNOWN") else item["URL"]))
    return sorted(set(rows), key=lambda r: r[0].lower())


def js_packages():
    rows = {}
    for workspace in ("app", "web", "tauri"):
        raw = run(
            ["npx", "--yes", "license-checker-rseidelsohn", "--production", "--json"],
            cwd=ROOT / workspace,
        )
        for key, info in json.loads(raw).items():
            name, _, version = key.rpartition("@")
            if name in WORKSPACE_PACKAGES:
                continue
            repo = info.get("repository") or info.get("url") or ""
            rows[(name, version)] = (name, version, str(info.get("licenses", "UNKNOWN")), repo)
    return sorted(rows.values(), key=lambda r: r[0].lower())


def rust_packages():
    meta = json.loads(
        run(
            ["cargo", "metadata", "--locked", "--format-version", "1"],
            cwd=ROOT / "tauri" / "src-tauri",
        )
    )
    by_id = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    seen, stack = set(), [meta["resolve"]["root"]]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        for dep in nodes[current]["deps"]:
            if any(k["kind"] is None for k in dep["dep_kinds"]):
                stack.append(dep["pkg"])
    rows = []
    for pid in seen:
        pkg = by_id[pid]
        if pkg.get("source") is None:
            continue
        rows.append(
            (pkg["name"], pkg["version"], pkg.get("license") or "UNKNOWN", pkg.get("repository") or "")
        )
    return sorted(set(rows), key=lambda r: r[0].lower())


def cell(text: str) -> str:
    text = str(text).replace("|", "\\|").replace("\n", " ").strip()
    return text or "-"


def table(rows) -> str:
    lines = ["| Package | Version | Licence | Source |", "| --- | --- | --- | --- |"]
    for name, version, licence, url in rows:
        lines.append(f"| {cell(name)} | {cell(version)} | {cell(licence)} | {cell(url)} |")
    return "\n".join(lines)


def copyleft_list(rows):
    return [r for r in rows if COPYLEFT.search(r[2])]


def ffmpeg_section() -> list[str]:
    return [
        "## FFmpeg sidecars in the desktop app",
        "",
        "The desktop installers ship `ffmpeg` and `ffprobe` as separate executables, built",
        "from source with an LGPL configuration (no `--enable-gpl`, no `--enable-nonfree`).",
        "`FFMPEG-NOTICE.txt` records the exact configure line. It is in the app's resource",
        "folder: `Contents/Resources` on macOS, the install folder on Windows, the app's",
        "folder under `/usr/lib` for the `.deb`, and inside the AppImage (unpack it with",
        "`./Voicebox_*_amd64.AppImage --appimage-extract` and look in `squashfs-root/usr/lib`).",
        "",
        table(ffmpeg_components()),
        "",
    ]


def render() -> str:
    py, js, rs = python_packages(), js_packages(), rust_packages()
    out = [
        "# Third-party notices",
        "",
        f"<!-- inputs-sha256: {inputs_hash()} -->",
        "",
        "Voicebox's own source code is MIT licensed (see `LICENSE`). The distributed",
        "desktop installers and server archives bundle the third-party software below.",
        "Several components are licensed under the GNU General Public License,",
        "version 3 (`legal/GPL-3.0.txt`), so **the distributed binaries are distributed",
        "under GPL-3.0**. See `legal/SOURCE_OFFER.md` for where to get the source.",
        "",
        "The Python table was taken from a Linux x86_64 CPU build of the sidecar.",
        "Platform-specific wheels (PyTorch and friends, CUDA and ROCm libraries, the MLX",
        "packages on Apple Silicon) differ per installer; check each package's own licence for those.",
        "",
        "This file is generated by `scripts/generate-third-party-notices.py`. Do not",
        "edit it by hand. Licence names are as declared by each package's metadata.",
        "Each package's licence text and copyright notice travel with its source or",
        "wheel; follow the link in the Source column to read them.",
        "",
        "## GPL-3.0 components in the sidecar",
        "",
        "| Component | Version | Licence | Upstream |",
        "| --- | --- | --- | --- |",
    ]
    versions = {re.sub(r"[-_.]+", "-", r[0]).lower(): r[1] for r in py}
    for name, licence, url in GPL_COMPONENTS:
        key = re.sub(r"[-_.]+", "-", name).lower()
        if name.startswith("espeak-ng ("):
            version = PINS["ESPEAK_NG_TAG"]
        elif name.startswith("espeak-ng fork"):
            version = f"commit {PINS['ESPEAK_NG_FORK_COMMIT'][:12]}"
        else:
            version = versions.get(key, "?")
        out.append(f"| {name} | {version} | {licence} | {url} |")
    out += [
        "",
        "The exact source of these components is attached to each GitHub release as",
        "`gpl-sources-<version>.tar.gz`.",
        "",
    ]
    out += ffmpeg_section()
    out += [
        "## Other copyleft and weak-copyleft packages",
        "",
    ]
    for label, rows in (("Python", py), ("JavaScript", js), ("Rust", rs)):
        found = copyleft_list(rows)
        out.append(f"**{label}:** " + (", ".join(f"{r[0]} {r[1]} ({r[2]})" for r in found) or "none"))
        out.append("")
    out += [
        f"## Python sidecar ({len(py)} packages)",
        "",
        table(py),
        "",
        "### Added in the Apple Silicon build (backend/requirements-mlx.txt)",
        "",
        "These install only on macOS arm64, so they are listed from upstream rather than",
        "read from an installed environment.",
        "",
        table([(n, "latest at build time", lic, url) for n, lic, url in APPLE_SILICON_PACKAGES]),
        "",
        "## Model weights downloaded on demand",
        "",
        "The installers bundle no model weights. Voicebox downloads each model from",
        "Hugging Face the first time it is used, under that model's own licence (the",
        "Models page and README's model licence table name it). These weights are",
        "licensed under terms that require attribution:",
        "",
        "| Model | Licence | Creator and original | Copy Voicebox downloads | Changes |",
        "| --- | --- | --- | --- | --- |",
        *(
            f"| {cell(name)} | {cell(licence)} | {cell(creator)} | {cell(copy)} | {cell(changes)} |"
            for name, licence, creator, copy, changes in ATTRIBUTED_WEIGHTS
        ),
        "",
        "The weights are provided as-is, without warranties of any kind, as their licences state.",
        "",
        f"## JavaScript app ({len(js)} packages)",
        "",
        table(js),
        "",
        f"## Rust / Tauri shell ({len(rs)} crates)",
        "",
        table(rs),
        "",
    ]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()

    if args.check_inputs:
        match = HASH_RE.search(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else None
        if not match or match.group(1) != inputs_hash():
            sys.exit(
                "THIRD_PARTY_NOTICES.md is stale: dependencies changed. Regenerate it with "
                "scripts/generate-third-party-notices.py (see the script's docstring)."
            )
        print("THIRD_PARTY_NOTICES.md matches the current dependency inputs")
        return

    OUTPUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
