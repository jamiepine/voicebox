"""Where a dub project's files live and how artifacts record what made them.

Everything for project ``<id>`` lives under ``<data>/dubs/<id>/``. Each
artifact is recorded on the project with the fingerprint of its inputs, so a
stage can tell whether its output on disk is still valid and skip the work on
resume.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from ... import config
from ...database import DubProject

FINGERPRINT_CHUNK = 1024 * 1024


def dubs_root() -> Path:
    return config.get_data_dir() / "dubs"


def project_dir(project_id: str) -> Path:
    path = dubs_root() / project_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def remove_project_dir(project_id: str) -> None:
    shutil.rmtree(dubs_root() / project_id, ignore_errors=True)


def file_fingerprint(path: str | Path) -> str:
    """Cheap identity for a media file: size plus the first and last megabyte.

    Hashing a multi-gigabyte video in full on every import would take longer
    than probing it; size + head + tail tells files apart in practice and is
    what "Locate…" relinks against.
    """
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as handle:
        digest.update(handle.read(FINGERPRINT_CHUNK))
        if size > FINGERPRINT_CHUNK:
            handle.seek(max(size - FINGERPRINT_CHUNK, FINGERPRINT_CHUNK))
            digest.update(handle.read(FINGERPRINT_CHUNK))
    return digest.hexdigest()[:32]


def fingerprint(*parts: object) -> str:
    """Stable hash of JSON-serialisable inputs."""
    blob = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def artifact_path(project: DubProject, name: str) -> Path | None:
    """Path of artifact ``name`` when it is recorded and still on disk."""
    entry = (project.artifacts or {}).get(name)
    if not entry:
        return None
    path = config.resolve_storage_path(entry.get("path"))
    return path if path is not None and path.exists() else None


def artifact_valid(project: DubProject, name: str, inputs_fingerprint: str) -> Path | None:
    """The artifact's path when it exists and was made from ``inputs_fingerprint``."""
    entry = (project.artifacts or {}).get(name)
    if not entry or entry.get("fingerprint") != inputs_fingerprint:
        return None
    return artifact_path(project, name)


def artifact_fingerprint(project: DubProject, name: str) -> str | None:
    entry = (project.artifacts or {}).get(name)
    return entry.get("fingerprint") if entry else None


def record_artifact(project: DubProject, name: str, path: str | Path, inputs_fingerprint: str, **extra) -> None:
    artifacts = dict(project.artifacts or {})
    artifacts[name] = {"path": config.to_storage_path(path), "fingerprint": inputs_fingerprint, **extra}
    project.artifacts = artifacts


def drop_artifact(project: DubProject, name: str, delete_file: bool = True) -> None:
    artifacts = dict(project.artifacts or {})
    entry = artifacts.pop(name, None)
    project.artifacts = artifacts
    if entry and delete_file:
        path = config.resolve_storage_path(entry.get("path"))
        if path is not None and path.is_file():
            path.unlink(missing_ok=True)


def write_json(path: Path, data: object) -> Path:
    """Write JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def source_path(project: DubProject) -> Path | None:
    """The project's source media path, or None when it is missing from disk."""
    if not project.source_path:
        return None
    path = config.resolve_storage_path(project.source_path)
    return path if path is not None and path.is_file() else None
