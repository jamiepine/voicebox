"""
Generations record how long they took (#1242).

``run_generation`` stores the seconds from leaving the queue to saved audio
in ``generations.generation_seconds`` before marking the row completed, so
the history list never shows a completed row without its time. The column
is added to existing databases by migration, and the history list and
detail endpoints return it.
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import backend.app  # noqa: F401
from backend import config
from backend.database import Base, Generation as DBGeneration, VoiceProfile
from backend.database.migrations import run_migrations
from backend.models import HistoryQuery
from backend.routes import history as history_routes
from backend.services import generation as generation_service
from backend.services import history as history_service


@pytest.fixture
def engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(bind=engine)
    return engine


@pytest.fixture
def session_local(engine):
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _add_generation(db, generation_id="gen-1", status="generating", seconds=None):
    profile = VoiceProfile(id="profile-1", name="Timing Profile", language="en")
    db.add(profile)
    db.add(
        DBGeneration(
            id=generation_id,
            profile_id=profile.id,
            text="hello",
            language="en",
            audio_path="",
            duration=0,
            status=status,
            generation_seconds=seconds,
        )
    )
    db.commit()


def test_migration_adds_generation_seconds_to_existing_db(engine):
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE generations DROP COLUMN generation_seconds"))
    assert "generation_seconds" not in {c["name"] for c in inspect(engine).get_columns("generations")}

    run_migrations(engine)
    run_migrations(engine)

    assert "generation_seconds" in {c["name"] for c in inspect(engine).get_columns("generations")}


def test_record_generation_time_rounds_and_stores(session_local):
    db = session_local()
    _add_generation(db)

    generation_service._record_generation_time("gen-1", 79.64, db)

    assert db.query(DBGeneration).filter_by(id="gen-1").one().generation_seconds == 79.6
    db.close()


def test_record_generation_time_never_raises():
    class BrokenSession:
        rolled_back = False

        def query(self, *_args, **_kwargs):
            raise RuntimeError("database is locked")

        def rollback(self):
            self.rolled_back = True

    db = BrokenSession()
    generation_service._record_generation_time("gen-1", 1.0, db)
    assert db.rolled_back


def test_run_generation_stores_time_before_completing(session_local, tmp_path, monkeypatch):
    from backend import backends
    from backend.utils import audio as audio_utils
    from backend.utils import chunked_tts

    setup_db = session_local()
    _add_generation(setup_db)
    setup_db.close()

    monkeypatch.setattr(config, "_data_dir", tmp_path)
    monkeypatch.setattr(generation_service, "get_db", lambda: iter([session_local()]))
    monkeypatch.setattr(generation_service, "_notify_speak_end", lambda *_a, **_k: None)
    monkeypatch.setattr(generation_service, "release_generation_memory", lambda _m: None)
    monkeypatch.setattr(
        backends,
        "get_tts_backend_for_engine",
        lambda _engine: SimpleNamespace(is_loaded=lambda: True, device="cpu"),
    )

    async def fake_load(_engine, _size):
        return None

    async def fake_voice_prompt(*_args, **_kwargs):
        return {}

    async def fake_generate(*_args, **_kwargs):
        return np.zeros(2400, dtype=np.float32), 24000

    monkeypatch.setattr(backends, "load_engine_model", fake_load)
    monkeypatch.setattr(generation_service.profiles, "create_voice_prompt_for_profile", fake_voice_prompt)
    monkeypatch.setattr(chunked_tts, "generate_chunked_for_engine", fake_generate)
    monkeypatch.setattr(audio_utils, "save_audio", lambda *_args, **_kwargs: None)

    statuses = []
    real_update = history_service.update_generation_status

    async def spy_update(generation_id, status, db, **kwargs):
        row = db.query(DBGeneration).filter_by(id=generation_id).one()
        statuses.append((status, row.generation_seconds))
        return await real_update(generation_id, status, db, **kwargs)

    monkeypatch.setattr(generation_service.history, "update_generation_status", spy_update)

    asyncio.run(
        generation_service.run_generation(
            generation_id="gen-1",
            profile_id="profile-1",
            text="hello",
            language="en",
            engine="kokoro",
            model_size="default",
            seed=None,
            mode="generate",
        )
    )

    assert statuses[-1][0] == "completed"
    assert statuses[-1][1] is not None and statuses[-1][1] >= 0

    db = session_local()
    row = db.query(DBGeneration).filter_by(id="gen-1").one()
    assert row.status == "completed"
    assert row.generation_seconds is not None
    db.close()


def test_history_list_and_detail_return_generation_seconds(session_local):
    db = session_local()
    _add_generation(db, status="completed", seconds=42.5)

    listed = asyncio.run(history_service.list_generations(HistoryQuery(), db))
    assert [item.generation_seconds for item in listed.items] == [42.5]

    detail = asyncio.run(history_routes.get_generation("gen-1", db))
    assert detail.generation_seconds == 42.5
    db.close()
