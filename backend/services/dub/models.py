"""Models only dubbing uses: what they are, their licences, and install/remove.

Jobs never download a model. A stage that needs a missing model fails with an
``install_model`` action, and the user (or an agent) installs it here.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

from ...utils.hf_offline_patch import force_offline_if_cached
from ...utils.tasks import get_task_manager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DubModel:
    name: str
    display_name: str
    role: str
    repo_id: str
    filename: str
    revision: str
    sha256: str
    size_mb: int
    licence: str
    credit: str
    source_url: str


SEPARATOR_STANDARD = "uvr-mdx-net-voc-ft"

DUB_MODELS: dict[str, DubModel] = {
    SEPARATOR_STANDARD: DubModel(
        name=SEPARATOR_STANDARD,
        display_name="Background separation (Standard)",
        role="separation",
        # Hosted by Anjok07, UVR's author, at a pinned commit.
        repo_id="Anjok/model-repo",
        filename="UVR-MDX-NET-Voc_FT.onnx",
        revision="048ddcf9a0db28453d71943c1e18a1e25291a642",
        sha256="534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
        size_mb=64,
        # UVR's code is MIT; the weights have no licence file of their own and UVR asks for credit.
        licence="Credit required",
        credit="UVR-MDX-NET-Voc_FT by the Ultimate Vocal Remover developers (Anjok07, aufr33). "
        "UVR's code is MIT-licensed; the model weights carry no separate licence and UVR asks to be credited.",
        source_url="https://github.com/Anjok07/ultimatevocalremovergui",
    ),
}


def _progress_name(model: DubModel) -> str:
    return f"dub-{model.name}"


def get(name: str) -> DubModel:
    if name not in DUB_MODELS:
        raise KeyError(name)
    return DUB_MODELS[name]


_verified: dict[tuple[str, int, int], bool] = {}


def _matches(path: Path, expected: str) -> bool:
    """Checksum the file once per (path, size, mtime)."""
    import hashlib

    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _verified:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        _verified[key] = digest.hexdigest() == expected
    return _verified[key]


def local_path(name: str) -> Path | None:
    """The verified model file in the Hugging Face cache, or None when it isn't installed or is damaged."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    model = get(name)
    try:
        path = Path(hf_hub_download(model.repo_id, model.filename, revision=model.revision, local_files_only=True))
        if not _matches(path, model.sha256):
            logger.warning("Cached %s doesn't match its checksum; it will be downloaded again", name)
            return None
    except (LocalEntryNotFoundError, FileNotFoundError, OSError):
        return None
    return path


def is_installed(name: str) -> bool:
    return local_path(name) is not None


def is_installing(name: str) -> bool:
    return get_task_manager().is_download_active(_progress_name(get(name)))


def _download(model: DubModel) -> Path:
    from huggingface_hub import hf_hub_download

    # Wait out cached voice loads before doing either network download.
    with force_offline_if_cached(False, _progress_name(model)):
        path = Path(hf_hub_download(model.repo_id, model.filename, revision=model.revision))
        if not _matches(path, model.sha256):
            # A damaged blob already in the shared cache: fetch it again over the top.
            path = Path(hf_hub_download(model.repo_id, model.filename, revision=model.revision, force_download=True))
            if not _matches(path, model.sha256):
                raise RuntimeError("The downloaded model didn't match its checksum; try installing again.")
        return path


async def install(name: str) -> None:
    """Download a dubbing model, reporting through the shared download tracker."""
    model = get(name)
    tasks = get_task_manager()
    progress_name = _progress_name(model)
    tasks.start_download(progress_name)
    try:
        await asyncio.to_thread(_download, model)
        tasks.complete_download(progress_name)
    except Exception as exc:
        logger.warning("Installing %s failed: %s", name, exc)
        tasks.error_download(progress_name, str(exc))
        raise


def remove(name: str) -> bool:
    path = local_path(name)
    if path is None:
        return False
    # The snapshot entry is a symlink into blobs/ on POSIX; remove both.
    target = path.resolve()
    path.unlink(missing_ok=True)
    if target != path:
        target.unlink(missing_ok=True)
    return True


def status(name: str) -> dict:
    model = get(name)
    return {
        "name": model.name,
        "display_name": model.display_name,
        "role": model.role,
        "size_mb": model.size_mb,
        "licence": model.licence,
        "credit": model.credit,
        "source_url": model.source_url,
        "installed": is_installed(name),
        "installing": is_installing(name),
        "progress_name": _progress_name(model),
    }
