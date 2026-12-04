"""
Package the PyInstaller --onedir CUDA build into two archives.

Takes the PyInstaller --onedir output directory and splits it into
(names carry a platform token, e.g. linux-x86_64, via --platform):
  1. voicebox-server-cuda-{platform}.tar.gz  — server core (exe + non-NVIDIA deps)
  2. cuda-libs-{platform}-{version}.tar.gz   — NVIDIA runtime libraries only
  3. cuda-libs.json                          — version manifest for the CUDA libs

An archive larger than RELEASE_PART_BYTES (1900 MiB) is replaced by
<archive>.part001, .part002, ... because GitHub rejects release assets of
2 GiB or more. Its .sha256 still covers the whole archive.

Usage:
    python scripts/package_cuda.py backend/dist/voicebox-server-cuda/
    python scripts/package_cuda.py backend/dist/voicebox-server-cuda/ --output release-assets/
    python scripts/package_cuda.py backend/dist/voicebox-server-cuda/ --cuda-libs-version cu128-v1
"""

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

# DLL name prefixes that identify NVIDIA CUDA runtime libraries.
# These DLLs may appear in different locations depending on the torch
# and PyInstaller version:
#   - nvidia/ subdirectories (older torch with separate nvidia-* packages)
#   - _internal/torch/lib/ (torch 2.10+ bundles NVIDIA DLLs directly)
#   - Top-level directory (some PyInstaller versions)
NVIDIA_DLL_PREFIXES = (
    "cublas",
    "cublaslt",
    "cudart",
    "cudnn",
    "cufft",
    "cufftw",
    "curand",
    "cusolver",
    "cusolvermg",
    "cusparse",
    "nvjitlink",
    "nvrtc",
    "nccl",
    "caffe2_nvrtc",
)

# NVIDIA libraries that ship in the server core rather than the libs archive.
# libnvrtc-builtins was missing from cuda-libs cu128-v1 on Linux (#1377); in the
# core, which every app update downloads, it reaches installs that already
# have those libs without bumping CUDA_LIBS_VERSION and a 2.8 GB redownload.
NVIDIA_LIB_PREFIXES_IN_CORE = ("libnvrtc-builtins",)

# Files to keep in the server core even if they match NVIDIA prefixes.
# These are small Python modules or stubs, not the large runtime DLLs.
NVIDIA_KEEP_IN_CORE = {
    "torch/cuda/nccl.py",
    "torch/_inductor/codegen/cuda/cutlass_lib_extensions/cutlass_mock_imports/cuda/cudart.py",
}


def is_nvidia_file(rel_path: str) -> bool:
    """Check if a relative path belongs to the NVIDIA CUDA libs.

    Identifies large NVIDIA runtime DLLs (.dll/.so) regardless of where
    PyInstaller placed them. Excludes small Python stubs that happen to
    share NVIDIA-related names.
    """
    rel_lower = rel_path.lower().replace("\\", "/")

    # Never split out Python source files or small stubs
    if rel_lower in NVIDIA_KEEP_IN_CORE:
        return False
    if rel_lower.rsplit("/", 1)[-1].startswith(NVIDIA_LIB_PREFIXES_IN_CORE):
        return False

    # Files under nvidia/ subdirectory tree (older torch layout)
    if rel_lower.startswith("nvidia/") or "/nvidia/" in rel_lower:
        # Only DLLs/shared objects — not .py, .dist-info, etc.
        if rel_lower.endswith((".dll", ".so")):
            return True
        # Include entire nvidia/ namespace package tree
        for part in rel_lower.split("/"):
            if part == "nvidia":
                return True

    # NVIDIA shared objects anywhere (e.g. _internal/torch/lib/cublas64_12.dll).
    return matches_lib_prefix(rel_lower.rsplit("/", 1)[-1], NVIDIA_DLL_PREFIXES)


def matches_lib_prefix(name: str, prefixes: tuple) -> bool:
    """Whether a shared-library file name matches one of the GPU lib prefixes.

    Handles Windows (cublas64_12.dll) and Linux (libcublas.so, libcublas.so.12)
    naming — a leading "lib" and a version suffix the simple ".dll"/".so" split
    would otherwise miss. Shared with package_rocm.py.
    """
    if name.endswith(".dll") or ".so" in name:
        stem = name.split(".dll", 1)[0].split(".so", 1)[0].removeprefix("lib")
        return stem.startswith(prefixes)
    return False


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# GitHub rejects release assets of 2 GiB or more. Archives above this size are
# published as numbered parts that the app joins back together before
# checking the whole archive's .sha256 (backend/utils/release_assets.py).
RELEASE_PART_BYTES = 1900 * 1024**2


def split_for_release(archive: Path, part_bytes: int = RELEASE_PART_BYTES) -> list[Path]:
    """Split ``archive`` into ``<name>.part001``, ``.part002``, ... when it is too
    large for a GitHub release asset, removing the whole file. Returns the
    files to upload in place of ``archive``."""
    if archive.stat().st_size <= part_bytes:
        return [archive]
    parts = []
    with open(archive, "rb") as src:
        while True:
            data = src.read(part_bytes)
            if not data:
                break
            part = archive.with_name(f"{archive.name}.part{len(parts) + 1:03d}")
            part.write_bytes(data)
            parts.append(part)
    archive.unlink()
    print(f"  Split {archive.name} into {len(parts)} parts for upload")
    return parts


REPO_ROOT = Path(__file__).resolve().parent.parent

# GPL-3.0 text, notices and source offer ship inside every backend archive.
LEGAL_FILES = [
    ("legal/GPL-3.0.txt", "legal/GPL-3.0.txt"),
    ("legal/SOURCE_OFFER.md", "legal/SOURCE_OFFER.md"),
    ("THIRD_PARTY_NOTICES.md", "legal/THIRD_PARTY_NOTICES.md"),
]


def package(
    onedir_path: Path,
    output_dir: Path,
    cuda_libs_version: str,
    torch_compat: str,
    plat: str,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all files in the onedir output, split into core vs nvidia
    core_files = []
    nvidia_files = []

    for item in sorted(onedir_path.rglob("*")):
        if item.is_dir():
            continue
        rel = item.relative_to(onedir_path)
        rel_str = str(rel)
        if is_nvidia_file(rel_str):
            nvidia_files.append((rel_str, item))
        else:
            core_files.append((rel_str, item))

    core_size = sum(f.stat().st_size for _, f in core_files)
    nvidia_size = sum(f.stat().st_size for _, f in nvidia_files)

    print(f"Input directory: {onedir_path}")
    print(f"Core files:  {len(core_files)} ({core_size / (1024**2):.1f} MB)")
    print(f"NVIDIA files: {len(nvidia_files)} ({nvidia_size / (1024**2):.1f} MB)")

    if not nvidia_files:
        print(
            f"ERROR: No NVIDIA files found in {onedir_path}. "
            "Refusing to create an empty CUDA libs archive.",
            file=sys.stderr,
        )
        print(
            "Make sure you built with --cuda and the NVIDIA packages are present.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Create server core archive
    # Files are stored relative to the archive root (no parent directory prefix)
    # so extracting to backends/cuda/ puts everything at the right level.
    server_name = f"voicebox-server-cuda-{plat}.tar.gz"
    server_archive = output_dir / server_name
    print(f"\nCreating server core archive: {server_archive.name}")
    with tarfile.open(server_archive, "w:gz") as tar:
        for rel_str, full_path in core_files:
            tar.add(full_path, arcname=rel_str)
        for src, arc in LEGAL_FILES:
            tar.add(REPO_ROOT / src, arcname=arc)
    server_sha = sha256_file(server_archive)
    (output_dir / f"{server_name}.sha256").write_text(
        f"{server_sha}  {server_name}\n"
    )
    print(f"  Size: {server_archive.stat().st_size / (1024**2):.1f} MB")
    print(f"  SHA-256: {server_sha[:16]}...")

    # Create CUDA libs archive
    cuda_libs_name = f"cuda-libs-{plat}-{cuda_libs_version}.tar.gz"
    cuda_libs_archive = output_dir / cuda_libs_name
    print(f"\nCreating CUDA libs archive: {cuda_libs_archive.name}")
    with tarfile.open(cuda_libs_archive, "w:gz") as tar:
        for rel_str, full_path in nvidia_files:
            tar.add(full_path, arcname=rel_str)
    cuda_sha = sha256_file(cuda_libs_archive)
    (output_dir / f"{cuda_libs_name}.sha256").write_text(
        f"{cuda_sha}  {cuda_libs_name}\n"
    )
    print(f"  Size: {cuda_libs_archive.stat().st_size / (1024**2):.1f} MB")
    print(f"  SHA-256: {cuda_sha[:16]}...")

    # Write cuda-libs.json manifest
    manifest = {
        "version": cuda_libs_version,
        "platform": plat,
        "torch_compat": torch_compat,
        "archive": cuda_libs_archive.name,
        "sha256": cuda_sha,
    }
    manifest_path = output_dir / "cuda-libs.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nManifest: {manifest_path.name}")
    print(json.dumps(manifest, indent=2))

    # Summary
    total_input = core_size + nvidia_size
    total_output = server_archive.stat().st_size + cuda_libs_archive.stat().st_size
    print(f"\nTotal input:  {total_input / (1024**3):.2f} GB")
    print(f"Total output: {total_output / (1024**3):.2f} GB (compressed)")
    print(
        f"Server core:  {server_archive.stat().st_size / (1024**2):.1f} MB (redownloaded on app update)"
    )
    print(
        f"CUDA libs:    {cuda_libs_archive.stat().st_size / (1024**2):.1f} MB (cached until CUDA toolkit bump)"
    )

    split_for_release(server_archive)
    split_for_release(cuda_libs_archive)


def main():
    parser = argparse.ArgumentParser(
        description="Package PyInstaller --onedir CUDA build into server + CUDA libs archives"
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to PyInstaller --onedir output directory (e.g. backend/dist/voicebox-server-cuda/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for archives (default: same as input parent)",
    )
    parser.add_argument(
        "--cuda-libs-version",
        type=str,
        default="cu128-v1",
        help="Version string for the CUDA libs archive (default: cu128-v1)",
    )
    parser.add_argument(
        "--torch-compat",
        type=str,
        default=">=2.7.0,<2.11.0",
        help="Torch version compatibility range (default: >=2.6.0,<2.11.0)",
    )
    parser.add_argument(
        "--platform",
        type=str,
        required=True,
        help="Platform token for asset names, e.g. linux-x86_64. Explicit so a "
        "cross-platform CI runner can never mislabel an asset.",
    )
    args = parser.parse_args()

    if not args.input.is_dir():
        print(f"Error: {args.input} is not a directory", file=sys.stderr)
        print("Expected a PyInstaller --onedir output directory.", file=sys.stderr)
        sys.exit(1)

    output_dir = args.output or args.input.parent
    package(args.input, output_dir, args.cuda_libs_version, args.torch_compat, args.platform)


if __name__ == "__main__":
    main()
