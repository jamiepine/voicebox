"""Tests for profile ``default_model_size`` persistence and generation fallback."""

from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database import Base
from backend.models import GenerationRequest, VoiceProfileCreate
from backend.routes.generations import _resolve_generation_model_size
from backend.services import profiles


@pytest.fixture
def db_session(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.get_profiles_dir", lambda: tmp_path / "profiles")
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.mark.asyncio
async def test_profile_persists_and_clears_default_model_size(db_session):
    created = await profiles.create_profile(
        VoiceProfileCreate(
            name="Nando",
            language="pt",
            default_engine="qwen",
            default_model_size="0.6B",
        ),
        db_session,
    )
    assert created.default_engine == "qwen"
    assert created.default_model_size == "0.6B"

    cleared = await profiles.update_profile(
        created.id,
        VoiceProfileCreate(
            name="Nando",
            language="pt",
            default_engine="",
            default_model_size="0.6B",
        ),
        db_session,
    )
    assert cleared.default_engine is None
    assert cleared.default_model_size is None


def test_generation_falls_back_to_profile_default_model_size():
    profile = SimpleNamespace(default_engine="qwen", default_model_size="0.6B", preset_engine=None)
    engine = profiles.default_engine_for_profile(profile)
    req_without_size = GenerationRequest(profile_id="p1", text="Olá", language="pt")
    assert _resolve_generation_model_size(req_without_size, profile, engine) == "0.6B"

    req_with_size = GenerationRequest(profile_id="p1", text="Olá", language="pt", model_size="1.7B")
    assert _resolve_generation_model_size(req_with_size, profile, engine) == "1.7B"


@pytest.mark.asyncio
async def test_profile_rejects_size_the_engine_does_not_ship(db_session):
    with pytest.raises(ValueError, match="not available for engine 'qwen'"):
        await profiles.create_profile(
            VoiceProfileCreate(name="Bad", language="en", default_engine="qwen", default_model_size="3B"),
            db_session,
        )


@pytest.mark.asyncio
async def test_switching_engine_drops_stale_size_and_keeps_valid_one(db_session):
    created = await profiles.create_profile(
        VoiceProfileCreate(name="Switch", language="en", default_engine="qwen", default_model_size="0.6B"),
        db_session,
    )

    # Same engine, size omitted from the payload: the pinned size survives.
    kept = await profiles.update_profile(
        created.id,
        VoiceProfileCreate(name="Switch", language="en", default_engine="qwen"),
        db_session,
    )
    assert kept.default_model_size == "0.6B"

    # New engine, size omitted: the Qwen size can't follow it to TADA.
    switched = await profiles.update_profile(
        created.id,
        VoiceProfileCreate(name="Switch", language="en", default_engine="tada"),
        db_session,
    )
    assert switched.default_engine == "tada"
    assert switched.default_model_size is None


def test_generation_ignores_pinned_size_for_another_engine():
    profile = SimpleNamespace(default_engine="tada", default_model_size="3B", preset_engine=None)
    req = GenerationRequest(profile_id="p1", text="Hi", language="en", engine="qwen")
    assert _resolve_generation_model_size(req, profile, "qwen") == "1.7B"


def test_generation_treats_explicit_none_as_omitted():
    # The MCP speak tool forwards model_size=None explicitly.
    profile = SimpleNamespace(default_engine="qwen", default_model_size="0.6B", preset_engine=None)
    req = GenerationRequest(profile_id="p1", text="Hi", language="en", model_size=None)
    assert _resolve_generation_model_size(req, profile, "qwen") == "0.6B"


def test_openai_compat_alias_uses_pinned_size():
    from backend.routes.openai_compat import resolve_model

    pinned = SimpleNamespace(voice_type="cloned", default_engine="qwen", default_model_size="0.6B", preset_engine=None)
    assert resolve_model("tts-1", pinned) == ("qwen", "0.6B")
    # An explicit model id still names its own size.
    assert resolve_model("qwen-tts-1.7B", pinned) == ("qwen", "1.7B")
    # A pin for another engine doesn't leak into a bare engine name.
    assert resolve_model("tada", pinned) == ("tada", "1B")


@pytest.mark.asyncio
async def test_update_distinguishes_omitted_size_from_explicit_null(db_session):
    created = await profiles.create_profile(
        VoiceProfileCreate(name="Null", language="en", default_engine="qwen", default_model_size="0.6B"),
        db_session,
    )
    kept = await profiles.update_profile(
        created.id,
        VoiceProfileCreate(name="Null", language="en"),
        db_session,
    )
    assert kept.default_model_size == "0.6B"

    cleared = await profiles.update_profile(
        created.id,
        VoiceProfileCreate(name="Null", language="en", default_model_size=None),
        db_session,
    )
    assert cleared.default_model_size is None
