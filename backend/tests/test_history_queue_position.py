"""
The history list and detail endpoints report each generation's queue position (#1243).

``GET /history`` and ``GET /history/{id}`` fill ``queue_position`` from the
task queue: 0 for the running job, the number of jobs ahead for a waiting
job, and None for a generation that is not in the queue.
"""

import asyncio
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import backend.app  # noqa: F401
from backend.database import Base, Generation as DBGeneration, VoiceProfile
from backend.routes import history as history_routes


@pytest.fixture
def db(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    session.add(VoiceProfile(id="profile-1", name="Queue Profile", language="en"))
    for generation_id, status in (
        ("gen-running", "generating"),
        ("gen-waiting", "generating"),
        ("gen-done", "completed"),
    ):
        session.add(
            DBGeneration(
                id=generation_id,
                profile_id="profile-1",
                text="hello",
                language="en",
                audio_path="",
                duration=0,
                status=status,
            )
        )
    session.commit()
    yield session
    session.close()


@pytest.fixture
def queue_positions(monkeypatch):
    positions = {"gen-running": 0, "gen-waiting": 1}
    monkeypatch.setattr(history_routes, "get_queue_position", positions.get)
    return positions


def test_history_list_fills_queue_position(db, queue_positions):
    result = asyncio.run(
        history_routes.list_history(
            profile_id=None, search=None, limit=50, offset=0, db=db
        )
    )

    by_id = {item.id: item.queue_position for item in result.items}
    assert by_id == {"gen-running": 0, "gen-waiting": 1, "gen-done": None}


def test_history_detail_fills_queue_position(db, queue_positions):
    assert asyncio.run(history_routes.get_generation("gen-waiting", db)).queue_position == 1
    assert asyncio.run(history_routes.get_generation("gen-done", db)).queue_position is None
