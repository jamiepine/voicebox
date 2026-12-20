"""The prepare stage: probe the source and extract the audio every later stage reads."""

from __future__ import annotations

import asyncio

from ...utils import media
from . import store
from .jobs import JobContext, StageError, stage

ANALYSIS_RATE = 16000
HQ_RATE = 48000


def _bytes_needed(duration: float, extracts: list[str]) -> int:
    """Space for the extracts still to write (16 kHz mono s16, 48 kHz stereo f32), with 20% headroom."""
    per_second = {"analysis": ANALYSIS_RATE * 2, "hq": HQ_RATE * 2 * 4}
    return int(duration * sum(per_second[name] for name in extracts) * 1.2)


@stage("prepare", "Preparing")
async def run_prepare(ctx: JobContext) -> None:
    project = ctx.project()
    if project.source_kind == "subtitles":
        await ctx.progress(1.0)
        return

    src = store.source_path(project)
    if src is None:
        raise StageError(
            "The source file is missing. Locate it to continue.",
            code="source_missing",
            action={"kind": "locate_source"},
        )

    try:
        info = await asyncio.to_thread(media.probe, src)
    except media.MediaError as exc:
        raise StageError(str(exc), code=exc.code) from exc

    fp = await asyncio.to_thread(store.file_fingerprint, src)
    if project.source_fingerprint and project.source_fingerprint != fp:
        # A relinked file that differs: everything derived from the old one is void.
        project.artifacts = {}
    project.source_fingerprint = fp
    project.media_info = info.to_dict()
    project.source_kind = "video" if info.has_video else "audio"
    ctx.db.commit()

    folder = store.project_dir(project.id)
    steps = [
        ("analysis", "analysis.wav", dict(sample_rate=ANALYSIS_RATE, channels=1, codec="pcm_s16le")),
        ("hq", "hq.wav", dict(sample_rate=HQ_RATE, channels=2, codec="pcm_f32le")),
    ]
    missing = [name for name, _, _ in steps if store.artifact_valid(project, name, fp) is None]
    try:
        await asyncio.to_thread(media.ensure_free_space, folder, _bytes_needed(info.duration, missing))
    except media.MediaError as exc:
        raise StageError(str(exc), code=exc.code) from exc

    for index, (name, filename, kwargs) in enumerate(steps):
        ctx.check_cancel()
        if store.artifact_valid(project, name, fp) is None:
            await ctx.progress(index / (len(steps) + 1), "Extracting audio")
            try:
                out = await asyncio.to_thread(
                    media.extract_audio, src, folder / filename, stream_index=info.audio[0].index, **kwargs
                )
            except media.MediaError as exc:
                raise StageError(str(exc), code=exc.code) from exc
            store.record_artifact(project, name, out, fp)
            ctx.db.commit()

    if info.has_video:
        if store.artifact_valid(project, "thumbnail", fp) is None:
            thumb = await asyncio.to_thread(
                media.thumbnail, src, folder / "thumbnail.jpg", min(1.0, info.duration / 3)
            )
            if thumb is not None:
                store.record_artifact(project, "thumbnail", thumb, fp)
                ctx.db.commit()
        if not info.web_playable and store.artifact_valid(project, "proxy", fp) is None:
            await ctx.progress(len(steps) / (len(steps) + 1), "Making a preview copy")
            proxy = await asyncio.to_thread(media.make_proxy, src, folder / "proxy")
            if proxy is not None:
                store.record_artifact(project, "proxy", proxy, fp)
                ctx.db.commit()

    await ctx.progress(1.0)
