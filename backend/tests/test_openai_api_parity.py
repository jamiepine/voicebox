"""Tests for the 0.8.0 OpenAI-compatible additions: ``/v1/audio/voices``,
``/v1/audio/transcriptions``, ``/.well-known/voicebox`` and the OpenAI error
envelope on every ``/v1`` path.

Routes are mounted the way ``backend/routes/__init__.py`` mounts them, behind
the real Host/Origin guard, and driven with the official ``openai`` SDK where
the SDK has a method for the route. Whisper is replaced by a stub; the voice
list reads a real SQLite database.
"""

import io
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.testclient import TestClient

import backend.backends as backends
import backend.services.transcribe as transcribe_svc
from backend.database import Base, VoiceProfile, get_db
from backend.routes import discovery, openai_compat
from backend.utils.request_guard import configure_request_security

openai = pytest.importorskip("openai", reason="the openai SDK is a test-only dependency (installed by `just setup`)")
AsyncOpenAI, BadRequestError, NotFoundError = openai.AsyncOpenAI, openai.BadRequestError, openai.NotFoundError

SAMPLE_RATE = 16000


class _FakeWhisper:
    def __init__(self, cached=True, text=" Hello from Voicebox. "):
        self.model_size = "turbo"
        self.cached = cached
        self.text = text
        self.calls = []

    def is_loaded(self):
        return False

    def _is_model_cached(self, model_size):
        return self.cached

    async def transcribe(self, path, language, model_size):
        self.calls.append(
            {"path": path, "language": language, "model_size": model_size, "exists": Path(path).is_file()}
        )
        return self.text


@pytest.fixture
def db_sessions():
    temp_dir = tempfile.mkdtemp()
    engine = create_engine(f"sqlite:///{Path(temp_dir) / 'test.db'}")
    Base.metadata.create_all(bind=engine)
    sessions = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    now = datetime(2026, 11, 1)
    with sessions() as db:
        db.add_all(
            [
                VoiceProfile(id="p-cloned", name="Morgan", language="en", voice_type="cloned", created_at=now),
                VoiceProfile(
                    id="p-designed",
                    name="Narrator",
                    language="en",
                    voice_type="designed",
                    design_prompt="A calm narrator.",
                    created_at=now + timedelta(days=1),
                ),
                VoiceProfile(
                    id="p-preset",
                    name="Heart",
                    language="en",
                    voice_type="preset",
                    preset_engine="kokoro",
                    preset_voice_id="af_heart",
                    created_at=now + timedelta(days=2),
                ),
            ]
        )
        db.commit()
    yield sessions
    engine.dispose()
    shutil.rmtree(temp_dir)


@pytest.fixture
def whisper(monkeypatch):
    fake = _FakeWhisper()

    async def fake_load_stt_model(backend, model_size):
        fake.loaded = model_size

    monkeypatch.setattr(transcribe_svc, "get_whisper_model", lambda: fake)
    monkeypatch.setattr(backends, "load_stt_model", fake_load_stt_model)
    return fake


@pytest.fixture
def app(db_sessions, whisper):
    application = FastAPI()
    configure_request_security(application)
    application.include_router(openai_compat.router)
    application.include_router(discovery.router)
    openai_compat.install_error_handlers(application)

    @application.get("/v1/boom")
    async def boom():
        raise RuntimeError("kaboom")

    @application.get("/not-v1")
    async def not_v1(count: int):
        return {"count": count}

    def isolated_db():
        with db_sessions() as db:
            yield db

    application.dependency_overrides[get_db] = isolated_db
    return application


@pytest.fixture
def client(app):
    return AsyncOpenAI(
        base_url="http://127.0.0.1:17493/v1",
        api_key="not-used",
        http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app)),
    )


@pytest.fixture
def raw(app):
    return TestClient(app, base_url="http://127.0.0.1:17493", raise_server_exceptions=False)


def _wav_bytes(seconds=1.5):
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False)
    buffer = io.BytesIO()
    sf.write(buffer, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SAMPLE_RATE, format="WAV")
    return buffer.getvalue()


def _error(response):
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"message", "type", "param", "code"}
    return body["error"]


# ─── GET /v1/audio/voices ─────────────────────────────────────────────────


async def test_voices_lists_profiles_then_presets(client):
    body = await client.get("/audio/voices", cast_to=object)
    assert body["object"] == "list"
    data = body["data"]
    profiles = [v for v in data if v["source"] == "profile"]
    assert [v["id"] for v in profiles] == ["p-preset", "p-designed", "p-cloned"]
    by_id = {v["id"]: v for v in data}
    assert by_id["p-cloned"] | {} == {
        "id": "p-cloned",
        "object": "voice",
        "name": "Morgan",
        "language": "en",
        "engine": "qwen",
        "kind": "cloned",
        "source": "profile",
        "description": None,
    }
    assert by_id["p-designed"]["engine"] == "qwen_voice_design"
    assert by_id["p-designed"]["kind"] == "designed"
    assert by_id["p-preset"]["engine"] == "kokoro"
    heart = by_id["kokoro:af_heart"]
    assert heart["kind"] == "preset"
    assert heart["source"] == "engine"
    assert heart["gender"] == "female"
    assert any(v["engine"] == "qwen_custom_voice" for v in data if v["source"] == "engine")


# ─── POST /v1/audio/transcriptions ────────────────────────────────────────


async def test_transcription_json_with_openai_alias_uses_configured_size(client, whisper):
    result = await client.audio.transcriptions.create(model="whisper-1", file=("clip.wav", _wav_bytes()))
    assert result.text == "Hello from Voicebox."
    call = whisper.calls[0]
    assert call["model_size"] == "turbo"
    assert call["language"] is None
    assert call["exists"]


@pytest.mark.parametrize(
    ("model", "size"), [("small", "small"), ("whisper-base", "base"), ("gpt-4o-transcribe", "turbo")]
)
async def test_transcription_model_ids(client, whisper, model, size):
    await client.audio.transcriptions.create(model=model, file=("clip.wav", _wav_bytes()), language="EN")
    assert whisper.calls[0]["model_size"] == size
    assert whisper.calls[0]["language"] == "en"


async def test_transcription_text_format(client):
    result = await client.audio.transcriptions.create(
        model="whisper-1", file=("clip.wav", _wav_bytes()), response_format="text"
    )
    assert result.strip() == "Hello from Voicebox."


async def test_transcription_srt_and_vtt_carry_one_cue_for_the_clip(client):
    srt = await client.audio.transcriptions.create(
        model="whisper-1", file=("clip.wav", _wav_bytes(1.5)), response_format="srt"
    )
    assert srt == "1\n00:00:00,000 --> 00:00:01,500\nHello from Voicebox.\n"
    vtt = await client.audio.transcriptions.create(
        model="whisper-1", file=("clip.wav", _wav_bytes(1.5)), response_format="vtt"
    )
    assert vtt == "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello from Voicebox.\n"


async def test_transcription_verbose_json(client):
    result = await client.audio.transcriptions.create(
        model="whisper-1", file=("clip.wav", _wav_bytes(1.5)), response_format="verbose_json", language="de"
    )
    assert result.text == "Hello from Voicebox."
    assert result.language == "german"
    assert result.duration == pytest.approx(1.5)
    assert len(result.segments) == 1
    assert result.segments[0].end == pytest.approx(1.5)


async def test_transcription_non_wav_upload_is_reencoded_for_whisper(client, whisper):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, format="FLAC")
    await client.audio.transcriptions.create(model="whisper-1", file=("clip.flac", buffer.getvalue()))
    assert whisper.calls[0]["path"].endswith(".stt.wav")
    assert whisper.calls[0]["exists"]


async def test_transcription_accepts_and_ignores_prompt_and_temperature(client):
    result = await client.audio.transcriptions.create(
        model="whisper-1", file=("clip.wav", _wav_bytes()), prompt="Voicebox", temperature=0.2
    )
    assert result.text == "Hello from Voicebox."


async def test_transcription_unknown_model_is_404_listing_models(client):
    with pytest.raises(NotFoundError) as exc_info:
        await client.audio.transcriptions.create(model="whisper-9", file=("clip.wav", _wav_bytes()))
    err = exc_info.value
    assert err.code == "model_not_found"
    assert err.param == "model"
    assert "whisper-1" in err.message
    assert "turbo" in err.message


@pytest.mark.parametrize(
    ("fields", "files", "code", "param", "needle"),
    [
        ({"model": "whisper-1"}, None, "missing_file", "file", "'file'"),
        ({}, {"file": ("clip.wav", b"RIFF")}, "missing_model", "model", "whisper-1"),
        (
            {"model": "whisper-1", "response_format": "docx"},
            {"file": ("c.wav", b"x")},
            "unsupported_format",
            "response_format",
            "verbose_json",
        ),
        (
            {"model": "whisper-1", "language": "klingon"},
            {"file": ("c.wav", b"x")},
            "unsupported_language",
            "language",
            "en",
        ),
        ({"model": "whisper-1"}, {"file": ("clip.exe", b"x")}, "unsupported_file", "file", "webm"),
        ({"model": "whisper-1"}, {"file": ("clip.wav", b"")}, "empty_file", "file", "empty"),
        ({"model": "whisper-1"}, {"file": ("clip.wav", b"not audio at all")}, "invalid_audio", "file", "decode"),
    ],
)
def test_transcription_request_errors(raw, fields, files, code, param, needle):
    response = raw.post("/v1/audio/transcriptions", data=fields, files=files or {"_": ("x", b"")})
    assert response.status_code == 400
    error = _error(response)
    assert (error["code"], error["param"], error["type"]) == (code, param, "invalid_request_error")
    assert needle in error["message"]


def test_transcription_requires_multipart(raw):
    response = raw.post("/v1/audio/transcriptions", json={"model": "whisper-1"})
    assert response.status_code == 400
    assert _error(response)["code"] == "invalid_content_type"


def test_transcription_too_large(raw, monkeypatch):
    monkeypatch.setattr(openai_compat, "MAX_TRANSCRIPTION_BYTES", 1024)
    response = raw.post(
        "/v1/audio/transcriptions", data={"model": "whisper-1"}, files={"file": ("c.wav", _wav_bytes())}
    )
    assert response.status_code == 413
    assert _error(response)["code"] == "file_too_large"


def test_transcription_model_not_downloaded(raw, whisper):
    whisper.cached = False
    response = raw.post("/v1/audio/transcriptions", data={"model": "small"}, files={"file": ("c.wav", _wav_bytes())})
    assert response.status_code == 400
    error = _error(response)
    assert error["code"] == "model_not_downloaded"
    assert "whisper-small" in error["message"]
    assert whisper.calls == []


# ─── GET /.well-known/voicebox ────────────────────────────────────────────


def test_well_known_document(raw):
    response = raw.get("/.well-known/voicebox")
    assert response.status_code == 200
    doc = response.json()
    assert doc["name"] == "Voicebox"
    assert doc["schema_version"] == 1
    assert doc["base_url"] == "http://127.0.0.1:17493"
    assert doc["openai"]["base_url"] == "http://127.0.0.1:17493/v1"
    assert doc["mcp"]["url"] == "http://127.0.0.1:17493/mcp"
    assert doc["auth"]["mode"] == "none"
    paths = {(e["method"], e["path"]) for e in doc["openai"]["endpoints"]}
    assert {("POST", "/v1/audio/speech"), ("POST", "/v1/audio/transcriptions"), ("GET", "/v1/audio/voices")} <= paths
    assert "wav" in doc["speech"]["response_formats"]
    assert doc["transcription"]["response_formats"] == ["json", "text", "srt", "vtt", "verbose_json"]
    assert "whisper-1" in doc["transcription"]["models"]


def test_well_known_endpoints_all_exist(raw):
    routes = {(m, r.path) for r in openai_compat.router.routes for m in r.methods}
    for endpoint in raw.get("/.well-known/voicebox").json()["openai"]["endpoints"]:
        assert (endpoint["method"], endpoint["path"]) in routes


# ─── Host / Origin guard covers the new routes ────────────────────────────


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/v1/audio/voices"), ("POST", "/v1/audio/transcriptions"), ("GET", "/.well-known/voicebox")],
)
def test_guard_rejects_rebound_host(raw, method, path):
    response = raw.request(method, path, headers={"Host": "attacker.example"})
    assert response.status_code == 403


@pytest.mark.parametrize(("method", "path"), [("GET", "/v1/audio/voices"), ("POST", "/v1/audio/transcriptions")])
def test_guard_rejects_foreign_origin_with_openai_envelope(raw, method, path):
    response = raw.request(method, path, headers={"Origin": "https://evil.example"})
    assert response.status_code == 403
    assert _error(response)["code"] == "forbidden_origin"


def test_guard_rejection_outside_v1_keeps_detail(raw):
    response = raw.get("/.well-known/voicebox", headers={"Origin": "https://evil.example"})
    assert response.status_code == 403
    assert "detail" in response.json()


def test_guard_allows_app_origin(raw):
    response = raw.get("/v1/audio/voices", headers={"Origin": "tauri://localhost"})
    assert response.status_code == 200


# ─── OpenAI error envelope across /v1 ─────────────────────────────────────


def test_unknown_v1_path_lists_endpoints(raw):
    response = raw.get("/v1/audio/translations")
    assert response.status_code == 404
    error = _error(response)
    assert error["code"] == "unknown_url"
    assert "POST /v1/audio/transcriptions" in error["message"]
    assert "GET /v1/audio/voices" in error["message"]


def test_wrong_method_on_v1(raw):
    response = raw.get("/v1/audio/speech")
    assert response.status_code == 405
    error = _error(response)
    assert error["code"] == "method_not_allowed"
    assert "POST" in error["message"]


def test_unhandled_error_on_v1_is_server_error_envelope(raw):
    response = raw.get("/v1/boom")
    assert response.status_code == 500
    error = _error(response)
    assert error["type"] == "server_error"
    assert "kaboom" in error["message"]


def test_non_v1_errors_keep_fastapi_shape(raw):
    assert raw.get("/nope").json() == {"detail": "Not Found"}
    response = raw.get("/not-v1", params={"count": "many"})
    assert response.status_code == 422
    assert "detail" in response.json()


async def test_sdk_surfaces_envelope_messages(client):
    with pytest.raises(NotFoundError) as exc_info:
        await client.models.retrieve("eleven-v9")
    assert "Available models:" in exc_info.value.message
    assert "whisper-1" in exc_info.value.message
