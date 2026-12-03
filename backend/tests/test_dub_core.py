"""Dub projects, the persistent job runner, resume, line edits and media routes."""

import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import ClassVar

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.tests.dub_helpers import make_client, make_video, wait_job  # noqa: E402

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


@pytest.fixture
def client(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch) as c:
        yield c


def _create(client, path, **extra):
    body = {"path": str(path), "target_languages": ["es"], "consent": True, **extra}
    return client.post("/dub/projects", json=body)


def test_consent_is_required(client, tmp_path):
    src = tmp_path / "a.wav"
    src.write_bytes(b"")
    res = client.post("/dub/projects", json={"path": str(src), "target_languages": ["es"]})
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "consent_required"


def test_rejects_unknown_extension_and_bad_language(client, tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("hi")
    assert _create(client, src).json()["detail"]["code"] == "unsupported"
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"")
    res = _create(client, wav, target_languages=["Spanish!"])
    assert res.status_code == 400


def test_subtitle_project_needs_library_voice(client, tmp_path):
    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n")
    res = _create(client, srt, source_language="en")
    assert res.json()["detail"]["code"] == "voice_required"


@needs_ffmpeg
def test_create_prepares_media_and_serves_ranges(client, tmp_path):
    src = make_video(tmp_path / "clip.mp4", seconds=2.0)
    res = _create(client, src)
    assert res.status_code == 200, res.text
    project = res.json()["project"]
    assert project["consent_at"] and project["status"] in ("preparing", "new")
    job = wait_job(client, res.json()["job"]["id"])
    assert job["status"] == "done", job
    assert job["done_steps"] == job["steps"]

    detail = client.get(f"/dub/projects/{project['id']}").json()
    assert detail["media"]["has_video"] and detail["media"]["video_codec"] == "mpeg4"
    assert "thumbnail" in detail["media"]["available"]
    assert detail["speakers"][0]["name"] == "Speaker 1"

    ranged = client.get(f"/dub/projects/{project['id']}/media/source", headers={"Range": "bytes=0-99"})
    assert ranged.status_code == 206 and len(ranged.content) == 100
    assert client.get(f"/dub/projects/{project['id']}/media/vocals").status_code == 404


@needs_ffmpeg
def test_resume_skips_finished_steps_and_valid_artifacts(client, tmp_path):
    from backend.database import DubJob, DubProject
    from backend.database import session as db_session
    from backend.services.dub import jobs

    src = make_video(tmp_path / "clip.mp4", seconds=2.0)
    res = _create(client, src)
    job_id = res.json()["job"]["id"]
    project_id = res.json()["project"]["id"]
    wait_job(client, job_id)

    db = db_session.SessionLocal()
    analysis_mtime = (tmp_path / "dubs" / project_id / "analysis.wav").stat().st_mtime_ns
    job = db.get(DubJob, job_id)
    job.status = "running"
    job.done_steps = []
    db.commit()
    assert jobs.recover_interrupted(db) == 1
    db.refresh(job)
    assert job.status == "interrupted"
    db.close()

    detail = client.get(f"/dub/projects/{project_id}").json()
    assert detail["status"] == "interrupted"
    resumed = client.post(f"/dub/jobs/{job_id}/resume").json()
    assert resumed["status"] in ("queued", "running", "done")
    assert wait_job(client, job_id)["status"] == "done"
    assert (tmp_path / "dubs" / project_id / "analysis.wav").stat().st_mtime_ns == analysis_mtime


def test_cancel_running_then_queued_job(client, tmp_path):
    from backend.database import DubProject
    from backend.database import session as db_session
    from backend.services.dub import jobs

    units = []

    @jobs.stage("test_units", "Counting")
    async def _units(ctx):
        for i in range(10_000):
            units.append(i)
            await ctx.progress(i / 10_000)
            await asyncio.sleep(0.005)

    db = db_session.SessionLocal()
    project = DubProject(name="x", source_kind="audio", target_languages=["es"], options={}, artifacts={},
                         warnings=[])
    db.add(project)
    db.commit()
    # Submit on the app's loop, where the worker's queue lives.
    running = client.portal.call(lambda: jobs.submit(db, project.id, "test", ["test_units"]))
    queued = client.portal.call(lambda: jobs.submit(db, project.id, "test", ["test_units"]))
    running_id, queued_id = running.id, queued.id
    db.close()

    import time

    deadline = time.monotonic() + 10
    while not units and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client.post(f"/dub/jobs/{queued_id}/cancel").json()["status"] == "cancelled"
    client.post(f"/dub/jobs/{running_id}/cancel")
    assert wait_job(client, running_id)["status"] == "cancelled"
    assert len(units) < 10_000
    assert wait_job(client, queued_id)["status"] == "cancelled"
    assert client.post(f"/dub/jobs/{running_id}/resume").json()["status"] in ("queued", "running")
    client.post(f"/dub/jobs/{running_id}/cancel")
    wait_job(client, running_id)


def test_missing_source_fails_with_locate_action(client, tmp_path):
    from backend.database import DubProject
    from backend.database import session as db_session
    from backend.services.dub import jobs, pipeline

    db = db_session.SessionLocal()
    project = DubProject(name="x", source_kind="video", source_path=str(tmp_path / "gone.mp4"),
                         target_languages=["es"], options={}, artifacts={}, warnings=[])
    db.add(project)
    db.commit()
    job_id = jobs.submit(db, project.id, "analyze", pipeline.analyze_steps(project)).id
    project_id = project.id
    db.close()
    job = wait_job(client, job_id)
    assert job["status"] == "failed" and job["error_code"] == "source_missing"
    assert job["result"]["action"] == {"kind": "locate_source"}
    detail = client.get(f"/dub/projects/{project_id}").json()
    assert detail["status"] == "needs_attention" and detail["source_missing"]
    resumed = client.post(f"/dub/jobs/{job_id}/resume").json()
    assert "action" not in (resumed["result"] or {})


def test_upload_refuses_unsupported_files_before_saving(client, tmp_path):
    import json

    res = client.post("/dub/projects", data={"payload": json.dumps({"target_languages": ["es"], "consent": True})},
                      files={"file": ("notes.exe", b"MZ" * 100, "application/octet-stream")})
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "unsupported"
    assert not list(tmp_path.glob("tmp*"))
    big = client.post("/dub/projects", headers={"content-length": str(20 * 1024**3), "content-type": "multipart/form-data; boundary=x"},
                      content=b"")
    assert big.status_code == 413


async def test_job_events_keep_their_name_and_payload():
    import threading

    from backend.services.dub import events

    queue = events.subscribe()
    try:
        events.publish("job", {"kind": "analyze", "id": "j1"})
        assert await queue.get() == {"event": "job", "data": {"kind": "analyze", "id": "j1"}}
        thread = threading.Thread(target=events.publish, args=("job", {"kind": "generate"}))
        thread.start()
        thread.join()
        assert (await asyncio.wait_for(queue.get(), 2))["data"]["kind"] == "generate"
    finally:
        events.unsubscribe(queue)


@needs_ffmpeg
def test_relink_requires_same_file(client, tmp_path):
    src = make_video(tmp_path / "clip.mp4", seconds=2.0)
    res = _create(client, src)
    project_id = res.json()["project"]["id"]
    wait_job(client, res.json()["job"]["id"])
    moved = tmp_path / "moved.mp4"
    shutil.copy(src, moved)
    other = make_video(tmp_path / "other.mp4", seconds=1.0)
    bad = client.patch(f"/dub/projects/{project_id}", json={"source_path": str(other)})
    assert bad.json()["detail"]["code"] == "fingerprint_mismatch"
    ok = client.patch(f"/dub/projects/{project_id}", json={"source_path": str(moved)})
    assert ok.status_code == 200 and ok.json()["source_path"] == str(moved.resolve())


@needs_ffmpeg
def test_upload_and_delete(client, tmp_path):
    import json

    src = make_video(tmp_path / "clip.mp4", seconds=1.0)
    payload = {"target_languages": ["ja"], "consent": True}
    with src.open("rb") as handle:
        res = client.post(
            "/dub/projects",
            data={"payload": json.dumps(payload)},
            files={"file": ("my clip.mp4", handle, "video/mp4")},
        )
    assert res.status_code == 200, res.text
    project = res.json()["project"]
    assert project["source_copied"] and project["name"] == "my clip"
    wait_job(client, res.json()["job"]["id"])
    folder = tmp_path / "dubs" / project["id"]
    assert (folder / "source.mp4").exists()
    assert client.delete(f"/dub/projects/{project['id']}").status_code == 200
    assert not folder.exists()
    assert src.exists()
    assert client.get(f"/dub/projects/{project['id']}").status_code == 404


def test_line_edits(client, tmp_path):
    from backend.database import DubProject
    from backend.database import session as db_session
    from backend.services.dub import projects

    db = db_session.SessionLocal()
    project = DubProject(name="x", source_kind="audio", target_languages=["es"], options={}, artifacts={},
                         warnings=[])
    db.add(project)
    db.commit()
    lines = projects.replace_lines(db, project, [
        {"start": 0.0, "end": 1.5, "text": "Hello there."},
        {"start": 2.0, "end": 3.0, "text": "Fine."},
    ])
    db.commit()
    ids = [line.id for line in lines]
    pid = project.id
    db.close()

    res = client.patch(f"/dub/projects/{pid}/lines", json={
        "language": "es",
        "edits": [{"id": ids[0], "translation": "Hola.", "locked": True}],
    })
    assert res.status_code == 200, res.text
    row = res.json()["lines"][0]
    assert row["locked"] and row["translation"]["text"] == "Hola."
    assert row["translation"]["origin"] == "manual"

    no_lang = client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": ids[1], "translation": "x"}]})
    assert no_lang.json()["detail"]["code"] == "language_required"
    bad = client.patch(f"/dub/projects/{pid}/lines", json={"edits": [{"id": ids[1], "end": 1.0}]})
    assert bad.json()["detail"]["code"] == "bad_times"
    from pydantic import ValidationError

    from backend.services.dub.schemas import DubLineEdit

    with pytest.raises(ValidationError):
        DubLineEdit.model_validate({"id": ids[1], "end": float("inf")})

    listed = client.get(f"/dub/projects/{pid}/lines", params={"lang": "es"}).json()["lines"]
    assert [line["source_text"] for line in listed] == ["Hello there.", "Fine."]
    assert listed[1]["translation"] is None


def test_create_request_schema_resolves_inside_the_openapi_document(client):
    spec = client.get("/openapi.json").json()
    body = spec["paths"]["/dub/projects"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    text = json.dumps(body)
    assert "$defs" not in text
    assert "#/components/schemas/DubOptions" not in text
    assert "voice" in json.dumps(body["properties"]["options"])


def test_cancelled_upload_leaves_no_temp_file(tmp_path, monkeypatch):
    import asyncio
    import threading

    from backend.routes import dub as dub_routes

    copying = threading.Event()
    release = threading.Event()

    class BlockingFile:
        def __init__(self):
            self.reads = 0

        def read(self, size):
            self.reads += 1
            if self.reads == 2:
                copying.set()  # the first chunk is on disk; hold the copy here
                assert release.wait(10)
            return b"x" * 1024 if self.reads < 5 else b""

    class Upload:
        filename = "clip.wav"
        file = BlockingFile()

        async def read(self, size=-1):
            return b""

    class FakeRequest:
        headers: ClassVar[dict[str, str]] = {"content-length": "0"}

        async def form(self):
            return {"payload": json.dumps({"target_languages": ["es"], "consent": True}), "file": Upload()}

    monkeypatch.setattr(dub_routes.config, "get_data_dir", lambda: tmp_path)

    async def main():
        task = asyncio.ensure_future(dub_routes._save_upload(FakeRequest()))
        assert await asyncio.to_thread(copying.wait, 10)
        assert len(list(tmp_path.iterdir())) == 1  # mid-copy, the temp file exists
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        for _ in range(100):  # the copy thread notices the cancel and removes the file
            if not list(tmp_path.iterdir()):
                break
            await asyncio.sleep(0.02)

    asyncio.run(main())
    assert list(tmp_path.iterdir()) == []
