"""Shared fixtures for the dubbing tests: a temp data dir, DB and a running job worker."""

import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend import config  # noqa: E402
from backend.database import Base  # noqa: E402
from backend.database import session as db_session  # noqa: E402


def make_client(tmp_path, monkeypatch, routers=None) -> TestClient:
    monkeypatch.setattr(config, "_data_dir", tmp_path)
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _pragmas(conn, _record):
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr(db_session, "SessionLocal", sessionmaker(autocommit=False, autoflush=False, bind=engine))

    from backend.routes.dub import router
    from backend.services import task_queue
    from backend.services.dub import jobs

    @asynccontextmanager
    async def lifespan(_app):
        task_queue.init_queue(force=True)
        jobs.init(force=True)
        yield

    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    for extra in routers or []:
        app.include_router(extra)
    return TestClient(app)


def wait_job(client: TestClient, job_id: str, timeout: float = 120) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/dub/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} still {job['status']} after {timeout}s: {job}")


def make_video(path: Path, seconds: float = 3.0, audio_file: Path | None = None) -> Path:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=25:duration={seconds}"]
    if audio_file is not None:
        cmd += ["-i", str(audio_file)]
    else:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=44100:duration={seconds}"]
    cmd += ["-c:v", "mpeg4", "-q:v", "5", "-c:a", "aac", "-b:a", "96k", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


def write_wav(path: Path, audio: np.ndarray, sr: int) -> Path:
    sf.write(path, audio.astype(np.float32), sr)
    return path
