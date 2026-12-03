"""Export a dub: MP4 (video stream copied), WAV, SRT, VTT or TXT.

Files are written to a temporary name in the destination folder and renamed
when complete, so a failed or interrupted export never leaves a half file.
Free space is checked first. A path that already exists is refused unless
``overwrite`` is set, and two exports to one path at once are refused.
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
from pathlib import Path

import soundfile as sf
from sqlalchemy.orm import Session


from ...database import DubExport, DubProject
from ...utils import media
from ...utils.transcript import TranscriptSegment, to_srt, to_vtt
from . import projects, store
from .jobs import JobContext, StageError, stage
from .generate import usable_takes
from .mix import ensure_mix

TEXT_FORMATS = ("srt", "vtt", "txt")
MEDIA_FORMATS = ("mp4", "wav")
FORMATS = MEDIA_FORMATS + TEXT_FORMATS

_in_progress: set[str] = set()
_lock = threading.Lock()


class ExportError(projects.ProjectError):
    pass


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w\-. ]+", "_", name).strip() or "dub"


def default_path(project: DubProject, language: str | None, fmt: str) -> Path:
    folder = store.project_dir(project.id) / "exports"
    folder.mkdir(parents=True, exist_ok=True)
    ext = media.container_for(store.source_path(project) or "x.mp4") if fmt == "mp4" else f".{fmt}"
    suffix = f".{language}" if language else ""
    return folder / f"{_safe_name(project.name)}{suffix}{ext}"


def resolve_destination(project: DubProject, language: str | None, fmt: str, output_path: str | None,
                        overwrite: bool) -> Path:
    if output_path:
        dest = Path(output_path).expanduser()
        if not dest.is_absolute():
            raise ExportError("output_path must be an absolute path.", code="bad_path")
        if dest.is_dir():
            dest = dest / default_path(project, language, fmt).name
    else:
        dest = default_path(project, language, fmt)
    if dest.exists() and not overwrite:
        raise ExportError(f"{dest} already exists. Pass overwrite to replace it.", status=409, code="exists")
    if not dest.parent.exists():
        raise ExportError(f"The folder {dest.parent} doesn't exist.", code="bad_path")
    return dest


def claim(dest: Path) -> None:
    with _lock:
        key = str(dest.resolve())
        if key in _in_progress:
            raise ExportError(f"Another export is already writing {dest}.", status=409, code="busy")
        _in_progress.add(key)


def publish(tmp: Path, dest: Path, overwrite: bool) -> None:
    """Move a finished temp file to ``dest``; without ``overwrite`` this never replaces a file,
    including one that appeared while the export was rendering."""
    if overwrite:
        tmp.replace(dest)
        return
    try:
        os.link(tmp, dest)
    except FileExistsError:
        raise _exists(dest) from None
    except OSError:
        # No hard links on this filesystem (FAT, some network shares): rename without replacing.
        _rename_no_replace(tmp, dest)
        return
    tmp.unlink(missing_ok=True)


def _exists(dest: Path) -> ExportError:
    return ExportError(f"{dest} already exists. Pass overwrite to replace it.", status=409, code="exists")


def _rename_no_replace(tmp: Path, dest: Path) -> None:
    """Atomically rename ``tmp`` to ``dest``, failing if ``dest`` exists; never leaves a partial file."""
    if os.name == "nt":
        try:
            os.rename(tmp, dest)  # MoveFileEx without REPLACE_EXISTING refuses an existing file
        except FileExistsError:
            raise _exists(dest) from None
        return
    import ctypes
    import errno
    import sys

    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(tmp), os.fsencode(dest)
    err = errno.ENOSYS
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        if libc.renamex_np(src, dst, ctypes.c_uint(0x4)) == 0:  # RENAME_EXCL
            return
        err = ctypes.get_errno()
    elif hasattr(libc, "renameat2"):
        at_fdcwd = -100
        if libc.renameat2(at_fdcwd, src, at_fdcwd, dst, ctypes.c_uint(1)) == 0:  # RENAME_NOREPLACE
            return
        err = ctypes.get_errno()
    if err == errno.EEXIST:
        raise _exists(dest)
    if err not in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
        raise ExportError(f"Couldn't save {dest.name}: {os.strerror(err)}.", status=500, code="write_failed")
    raise ExportError(
        f"This folder's filesystem can't save {dest.name} without risking an existing file. "
        "Choose another folder or pass overwrite.",
        status=409,
        code="no_safe_publish",
    )


def release(dest: Path) -> None:
    with _lock:
        _in_progress.discard(str(dest.resolve()))


def _segments(db: Session, project: DubProject, language: str | None, text: str, speaker_prefix: bool):
    speakers = {s.id: s.name for s in projects.speakers_of(db, project.id)}
    translations = projects.translations_of(db, project.id, language) if language else {}
    segments = []
    for index, line in enumerate(projects.lines_of(db, project.id)):
        row = translations.get(line.id)
        target = row.text.strip() if row is not None else ""
        parts = []
        if text in ("target", "both") and target:
            parts.append(target)
        if text in ("source", "both") and line.source_text.strip():
            parts.append(line.source_text.strip())
        body = "\n".join(parts)
        if not body:
            continue
        if speaker_prefix and line.speaker_id in speakers:
            body = f"{speakers[line.speaker_id]}: {body}"
        segments.append(TranscriptSegment(id=index, start=line.start, end=line.end, text=body))
    return segments


def render_text(db: Session, project: DubProject, language: str | None, fmt: str, text: str = "target",
                speaker_prefix: bool = False) -> str:
    if text != "source" and not language:
        raise ExportError("Pick the language to export.", code="language_required")
    segments = _segments(db, project, language, text, speaker_prefix)
    if fmt == "srt":
        return to_srt(segments)
    if fmt == "vtt":
        return to_vtt(segments)
    return "\n".join(seg.text for seg in segments) + ("\n" if segments else "")


def _record(db: Session, project: DubProject, fmt: str, languages: list[str], path: Path,
            job_id: str | None = None) -> DubExport:
    row = DubExport(project_id=project.id, job_id=job_id, format=fmt, languages=languages, path=str(path),
                    size=path.stat().st_size)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def export_text(db: Session, project: DubProject, *, language: str | None, fmt: str, text: str = "target",
                speaker_prefix: bool = False, output_path: str | None = None, overwrite: bool = False) -> DubExport:
    """SRT, VTT and TXT need no job: they're written straight away."""
    body = render_text(db, project, language, fmt, text, speaker_prefix)
    lang_tag = language if text != "source" else (project.source_language or project.detected_language)
    dest = resolve_destination(project, lang_tag, fmt, output_path, overwrite)
    claim(dest)
    try:
        tmp = media.partial_path(dest)
        try:
            tmp.write_text(body, encoding="utf-8")
            publish(tmp, dest, overwrite)
        finally:
            tmp.unlink(missing_ok=True)
    finally:
        release(dest)
    return _record(db, project, fmt, [language] if language else [], dest)


def missing_takes(db: Session, project: DubProject, language: str) -> int:
    """Lines with a translation but no take that matches it (none, failed or stale)."""
    translations = projects.translations_of(db, project.id, language)
    usable = usable_takes(db, project, language)
    return sum(
        1 for line in projects.lines_of(db, project.id)
        if (row := translations.get(line.id)) is not None and row.text.strip() and line.id not in usable
    )


@stage("export", "Exporting")
async def run_export(ctx: JobContext) -> None:
    project = ctx.project()
    params = ctx.params
    fmt = params["format"]
    language = ctx.language
    dest = Path(params["path"])
    original_only = bool(params.get("original_only"))
    overwrite = bool(params.get("overwrite"))
    claim(dest)
    try:
        if dest.exists() and not overwrite:
            raise StageError(f"{dest} already exists. Export again with overwrite to replace it.", code="exists")
        if not original_only:
            missing = missing_takes(ctx.db, project, language)
            if missing and not params.get("skip_missing"):
                raise StageError(
                    f"{missing} line(s) have no dubbed audio, or audio that no longer matches the text. Generate them, or export with skip_missing.",
                    code="missing_takes",
                )
            await ctx.progress(0.1, "Mixing")
            mix_path = await ensure_mix(ctx, ctx.db, project, language)
        await ctx.progress(0.5, "Writing the file")
        if fmt == "wav":
            info = sf.info(str(mix_path))
            await asyncio.to_thread(media.ensure_free_space, dest.parent, int(info.frames * 2 * 3 * 1.2))
            tmp = media.partial_path(dest)
            try:
                await asyncio.to_thread(_write_wav24, mix_path, tmp)
                await asyncio.to_thread(publish, tmp, dest, overwrite)
            finally:
                tmp.unlink(missing_ok=True)
        else:
            src = store.source_path(project)
            if src is None or not (project.media_info or {}).get("video"):
                raise StageError("MP4 export needs the source video.", code="no_video")
            duration = float(project.media_info.get("duration") or 0)
            await asyncio.to_thread(media.ensure_free_space, dest.parent,
                                    int((src.stat().st_size + duration * 2 * 24_000) * 1.2))
            info = media.MediaInfo.from_dict(project.media_info)
            tracks = []
            if not original_only:
                tracks.append(media.AudioTrack(language=language, title=f"{language} (dub)", path=mix_path,
                                               default=True))
            if original_only or params.get("include_original", False):
                tracks.append(media.AudioTrack(
                    language=project.source_language or project.detected_language,
                    title="Original", source_stream=info.audio[0], default=original_only,
                ))
            staged = media.partial_path(dest)
            try:
                await asyncio.to_thread(media.mux_dub, src, tracks, staged)
                await asyncio.to_thread(publish, staged, dest, overwrite)
            except media.MediaError as exc:
                raise StageError(str(exc), code=exc.code) from exc
            finally:
                staged.unlink(missing_ok=True)
        record = _record(ctx.db, project, fmt, [language] if language else [], dest, ctx.job_id)
        job = ctx.job()
        job.result = {**(job.result or {}), "export_id": record.id, "path": str(dest)}
        ctx.db.commit()
    except media.MediaError as exc:
        raise StageError(str(exc), code=exc.code) from exc
    except ExportError as exc:
        raise StageError(str(exc), code=exc.code) from exc
    finally:
        release(dest)
    await ctx.progress(1.0)


def _write_wav24(src: Path, dest: Path) -> None:
    with sf.SoundFile(str(src)) as reader, sf.SoundFile(str(dest), "w", reader.samplerate, reader.channels,
                                                        "PCM_24", format="WAV") as writer:
        while True:
            block = reader.read(48000 * 10, dtype="float32", always_2d=True)
            if not len(block):
                break
            writer.write(block)


def export_file(db: Session, export_id: str) -> Path | None:
    row = db.get(DubExport, export_id)
    if row is None:
        return None
    path = Path(row.path)
    return path if path.is_file() else None


