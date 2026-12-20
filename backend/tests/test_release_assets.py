"""
Split release assets: scripts/package_cuda.py splits archives too large for a
GitHub release asset, and backend/utils/release_assets.py finds the pieces.
"""

import importlib.util
import types
from pathlib import Path

import pytest

from backend.utils.release_assets import part_url, resolve_asset_parts

_PACKAGE_CUDA = Path(__file__).resolve().parents[2] / "scripts" / "package_cuda.py"
_spec = importlib.util.spec_from_file_location("package_cuda", _PACKAGE_CUDA)
package_cuda = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(package_cuda)


def test_release_part_size_is_under_github_limit():
    assert package_cuda.RELEASE_PART_BYTES < 2 * 1024**3


def test_split_for_release_keeps_small_archive(tmp_path):
    archive = tmp_path / "cuda-libs-linux-x86_64-cu128-v1.tar.gz"
    archive.write_bytes(b"x" * 10)

    assert package_cuda.split_for_release(archive, part_bytes=10) == [archive]
    assert archive.read_bytes() == b"x" * 10


def test_split_for_release_writes_ordered_parts(tmp_path):
    archive = tmp_path / "rocm-libs-linux-x86_64-rocm7.2-v1.tar.gz"
    data = bytes(range(256)) * 10
    archive.write_bytes(data)

    parts = package_cuda.split_for_release(archive, part_bytes=1000)

    assert [p.name for p in parts] == [
        f"{archive.name}.part001",
        f"{archive.name}.part002",
        f"{archive.name}.part003",
    ]
    assert not archive.exists()
    assert all(p.stat().st_size <= 1000 for p in parts)
    assert b"".join(p.read_bytes() for p in parts) == data
    assert part_url(f"https://example/{archive.name}", 2).endswith(parts[1].name)


class _Client:
    def __init__(self, sizes: dict[str, int]):
        self.sizes = sizes

    async def head(self, url):
        if url not in self.sizes:
            return types.SimpleNamespace(status_code=404, headers={}, raise_for_status=lambda: None)
        return types.SimpleNamespace(
            status_code=200,
            headers={"content-length": str(self.sizes[url])},
            raise_for_status=lambda: None,
        )


@pytest.mark.asyncio
async def test_resolve_whole_asset():
    url = "https://example/a.tar.gz"
    assert await resolve_asset_parts(_Client({url: 5}), url) == [(url, 5)]


@pytest.mark.asyncio
async def test_resolve_split_asset_in_order():
    url = "https://example/a.tar.gz"
    client = _Client({f"{url}.part001": 3, f"{url}.part002": 3, f"{url}.part003": 1})
    assert await resolve_asset_parts(client, url) == [
        (f"{url}.part001", 3),
        (f"{url}.part002", 3),
        (f"{url}.part003", 1),
    ]


@pytest.mark.asyncio
async def test_resolve_missing_asset_raises():
    with pytest.raises(RuntimeError, match="not found"):
        await resolve_asset_parts(_Client({}), "https://example/a.tar.gz")


@pytest.mark.parametrize(
    "rel_path",
    [
        "_internal/libnvrtc-builtins.so.12.8",
        "_internal/nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.12.8",
    ],
)
def test_nvrtc_builtins_ship_in_server_core(rel_path):
    assert package_cuda.is_nvidia_file(rel_path) is False


@pytest.mark.parametrize(
    "rel_path",
    [
        "_internal/libnvrtc.so.12",
        "_internal/nvidia/cuda_nvrtc/lib/libnvrtc.so.12",
        "_internal/torch/lib/nvrtc-builtins64_128.dll",
        "_internal/torch/lib/libcaffe2_nvrtc.so",
    ],
)
def test_other_nvrtc_libs_stay_in_cuda_libs(rel_path):
    assert package_cuda.is_nvidia_file(rel_path) is True
