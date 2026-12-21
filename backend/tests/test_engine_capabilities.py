"""Engine capabilities and the controls /generate refuses instead of dropping.

The Generate box greys out or disables a control from ``GET /engines``; the
server backs that up by refusing a request that sets a control the engine
can't honour, so no control is ever silently ignored. Generation output also
records its sample rate for the render metadata under each take.
"""

import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import backend.app  # noqa: F401
from backend import config
from backend.backends import TTS_ENGINES, get_tts_model_configs
from backend.database import Base, Generation as DBGeneration, VoiceProfile
from backend.database.migrations import run_migrations
from backend.models import GenerationRequest, HistoryQuery, VoiceProfileCreate
from backend.routes import discovery
from backend.services import engine_capabilities as caps
from backend.services import generation as generation_service
from backend.services import history as history_service
from backend.services.profiles import create_profile

REPO = Path(__file__).resolve().parents[2]


def _by_engine():
    return {e["engine"]: e for e in caps.build_engine_capabilities()}


# ── GET /engines ────────────────────────────────────────────────────


def test_every_engine_is_described():
    assert list(_by_engine()) == list(TTS_ENGINES)


def test_instruct_follows_model_configs():
    configs = get_tts_model_configs()
    for engine, entry in _by_engine().items():
        expected = any(c.supports_instruct for c in configs if c.engine == engine)
        assert entry["instruct"] is expected, engine
        assert (entry["instruct_style"] is not None) is expected, engine
    assert _by_engine()["omnivoice"]["instruct_style"] == "attributes"
    assert _by_engine()["qwen"]["instruct"] is False


def test_voice_types_and_tags():
    engines = _by_engine()
    assert engines["kokoro"]["voice_types"] == ["preset"]
    assert engines["qwen_custom_voice"]["voice_types"] == ["preset"]
    assert engines["qwen_voice_design"]["voice_types"] == ["designed"]
    assert engines["chatterbox"]["voice_types"] == ["cloned"]
    assert engines["chatterbox_turbo"]["paralinguistic_tags"] == list(caps.PARALINGUISTIC_TAGS)
    for engine, entry in engines.items():
        if engine != "chatterbox_turbo":
            assert entry["paralinguistic_tags"] == [], engine
        assert entry["voice_types"], engine


def test_languages_are_per_model():
    tada = {m["model_size"]: m["languages"] for m in _by_engine()["tada"]["models"]}
    assert tada["1B"] == ["en"]
    assert "de" in tada["3B"]
    assert _by_engine()["kokoro"]["models"][0]["model_size"] is None


def test_engines_route():
    app = FastAPI()
    app.include_router(discovery.router)

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://voicebox.test") as client:
            return await client.get("/engines")

    resp = asyncio.run(go())
    assert resp.status_code == 200
    assert [e["engine"] for e in resp.json()["engines"]] == list(TTS_ENGINES)


def test_tag_vocabulary_matches_the_composer():
    source = (REPO / "app/src/components/Generation/ParalinguisticInput.tsx").read_text()
    app_tags = re.findall(r"\{ tag: '\[([^\]]+)\]'", source)
    assert app_tags == list(caps.PARALINGUISTIC_TAGS)


def test_app_language_lists_match_the_server():
    source = (REPO / "app/src/lib/constants/languages.ts").read_text()
    block = source.split("export const ENGINE_LANGUAGES", 1)[1].split("} as const;", 1)[0]
    app = {
        engine: set(re.findall(r"'([a-z]{2})'", body))
        for engine, body in re.findall(r"(\w+): \[([^\]]*)\]", block)
    }
    for engine, entry in _by_engine().items():
        server = set().union(*(m["languages"] for m in entry["models"]))
        assert app[engine] == server, engine


# ── check_generation_controls ───────────────────────────────────────


def _check(engine, *, model_size=None, language="en", instruct=None, personality=False, persona=None):
    caps.check_generation_controls(
        engine=engine,
        model_size=model_size,
        language=language,
        instruct=instruct,
        personality=personality,
        profile=SimpleNamespace(personality=persona),
    )


def test_instruct_refused_by_engines_that_drop_it():
    for engine in ("qwen", "luxtts", "chatterbox", "chatterbox_turbo", "tada", "kokoro"):
        with pytest.raises(ValueError, match="delivery instructions"):
            _check(engine, model_size="1.7B" if engine == "qwen" else "1B", instruct="whisper it")
    for engine in ("qwen_custom_voice", "qwen_voice_design", "omnivoice"):
        _check(engine, model_size="1.7B", instruct="whisper it")


def test_blank_instruct_is_not_a_control():
    _check("kokoro", instruct="   ")


def test_language_must_be_one_the_engine_speaks():
    with pytest.raises(ValueError, match="Choose one of: en"):
        _check("tada", model_size="1B", language="de")
    _check("tada", model_size="3B", language="de")
    with pytest.raises(ValueError, match="can't speak language 'he'"):
        _check("kokoro", language="he")


def test_personality_needs_a_persona():
    with pytest.raises(ValueError, match="no personality"):
        _check("kokoro", personality=True, persona="  ")
    _check("kokoro", personality=True, persona="A pirate.")


# ── /generate and /generate/stream ──────────────────────────────────


@pytest.fixture
def test_db(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    yield db
    db.close()


@pytest.fixture
def generations_route(monkeypatch, tmp_path):
    from backend.routes import generations

    monkeypatch.setattr(config, "get_profiles_dir", lambda: tmp_path)
    monkeypatch.setattr(generations, "enqueue_generation", lambda _id, coro: coro.close())
    return generations


async def _kokoro_profile(db):
    return await create_profile(
        VoiceProfileCreate(
            name="Heart",
            language="en",
            voice_type="preset",
            preset_engine="kokoro",
            preset_voice_id="af_heart",
            default_engine="kokoro",
        ),
        db,
    )


@pytest.mark.asyncio
async def test_generate_refuses_instruct_for_kokoro(generations_route, test_db):
    profile = await _kokoro_profile(test_db)
    request = GenerationRequest(profile_id=profile.id, text="hi", engine="kokoro", instruct="angrily")
    with pytest.raises(HTTPException) as exc:
        await generations_route.generate_speech_endpoint(request, test_db)
    assert exc.value.status_code == 400
    assert "Kokoro doesn't follow delivery instructions" in exc.value.detail
    assert test_db.query(DBGeneration).count() == 0


@pytest.mark.asyncio
async def test_generate_refuses_personality_without_persona(generations_route, test_db):
    profile = await _kokoro_profile(test_db)
    request = GenerationRequest(profile_id=profile.id, text="hi", engine="kokoro", personality=True)
    with pytest.raises(HTTPException) as exc:
        await generations_route.generate_speech_endpoint(request, test_db)
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_generate_accepts_supported_controls(generations_route, test_db):
    profile = await _kokoro_profile(test_db)
    request = GenerationRequest(profile_id=profile.id, text="hi", engine="kokoro", language="fr")
    generation = await generations_route.generate_speech_endpoint(request, test_db)
    assert generation.status == "generating"


@pytest.mark.asyncio
async def test_agent_paths_keep_their_lenient_defaults(generations_route, test_db):
    # MCP and /speak bindings default personality on for every voice; those
    # callers go through generate_speech without strict_controls.
    profile = await _kokoro_profile(test_db)
    request = GenerationRequest(profile_id=profile.id, text="hi", engine="kokoro", personality=True)
    generation = await generations_route.generate_speech(request, test_db, source="mcp")
    assert generation.status == "generating"


@pytest.mark.asyncio
async def test_stream_refuses_instruct_before_loading(generations_route, test_db, monkeypatch):
    from backend import backends

    async def must_not_load(*_a, **_k):
        raise AssertionError("model loaded before the request was checked")

    monkeypatch.setattr(backends, "ensure_model_cached_or_raise", must_not_load)
    profile = await _kokoro_profile(test_db)
    request = GenerationRequest(profile_id=profile.id, text="hi", engine="kokoro", instruct="angrily")
    with pytest.raises(HTTPException) as exc:
        await generations_route.stream_speech(request, test_db)
    assert exc.value.status_code == 400


# ── sample rate ─────────────────────────────────────────────────────


def test_migration_adds_sample_rate(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE generations DROP COLUMN sample_rate"))
    run_migrations(engine)
    run_migrations(engine)
    assert "sample_rate" in {c["name"] for c in inspect(engine).get_columns("generations")}


def test_sample_rate_is_recorded_and_listed(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 's.db'}")
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    db.add(VoiceProfile(id="p", name="P", language="en"))
    db.add(DBGeneration(id="g", profile_id="p", text="x", language="en", audio_path="", duration=1.0, status="completed"))
    db.commit()

    generation_service._record_generation_time("g", 2.04, db, sample_rate=24000)

    listed = asyncio.run(history_service.list_generations(HistoryQuery(), db))
    assert [(i.generation_seconds, i.sample_rate) for i in listed.items] == [(2.0, 24000)]
    db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["sl", "lt"])
async def test_lenient_agent_paths_refuse_omnivoice_only_languages_for_other_engines(
    generations_route, test_db, language
):
    profile = await _kokoro_profile(test_db)
    request = GenerationRequest(profile_id=profile.id, text="hi", engine="kokoro", language=language)
    with pytest.raises(HTTPException) as exc:
        await generations_route.generate_speech(request, test_db, source="mcp")
    assert exc.value.status_code == 400
    assert f"can't speak language '{language}'" in exc.value.detail
    assert test_db.query(DBGeneration).count() == 0
