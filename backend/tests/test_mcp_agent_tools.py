"""Tests for the MCP tools added in 0.8.0 and the ``history://recent`` resource.

The server is built with ``build_mcp_server`` (what ``app.py`` mounts) and
driven through FastMCP's in-memory client, so the tests see the same
``tools/list`` schemas and error results an MCP client sees. Data lives in a
temporary SQLite database; model status, health and Whisper are stubbed.
"""

import base64
import io
import json
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastmcp import Client
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import backend.routes.health as health_routes
import backend.routes.models as model_routes
from backend import config
from backend.database import Base, Generation, ProfileSample, VoiceProfile
from backend.mcp_server import agent_tools, resolve, tools
from backend.mcp_server.server import build_mcp_server

ORIGINAL_TOOLS = ["voicebox_speak", "voicebox_transcribe", "voicebox_list_captures", "voicebox_list_profiles"]
NEW_TOOLS = [
    "voicebox_list_voices",
    "voicebox_list_languages",
    "voicebox_health",
    "voicebox_capabilities",
    "voicebox_describe_voice",
    "voicebox_design_voice",
    "voicebox_clone_voice",
]
DUB_TOOLS = ["voicebox_dub_start", "voicebox_dub_status", "voicebox_dub_get_lines", "voicebox_dub_export"]


@pytest.fixture
def sessions(monkeypatch, tmp_path):
    temp_dir = tempfile.mkdtemp()
    engine = create_engine(f"sqlite:///{Path(temp_dir) / 'test.db'}")
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def fake_get_db():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(agent_tools, "get_db", fake_get_db)
    monkeypatch.setattr(tools, "get_db", fake_get_db)
    monkeypatch.setattr(config, "get_profiles_dir", lambda: tmp_path)
    with factory() as db:
        db.add(VoiceProfile(id="p-morgan", name="Morgan", language="en", voice_type="cloned"))
        db.commit()
    yield factory
    engine.dispose()
    shutil.rmtree(temp_dir)


@pytest.fixture
def mcp():
    return build_mcp_server()


async def _call(mcp, name, args=None):
    async with Client(mcp) as client:
        return await client.call_tool(name, args or {}, raise_on_error=False)


def _error(result):
    assert result.is_error
    return json.loads(result.content[0].text)["error"]


def _wav_b64(seconds=3.0, sr=24000):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    buffer = io.BytesIO()
    sf.write(buffer, (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), sr, format="WAV")
    return base64.b64encode(buffer.getvalue()).decode()


# ─── tools/list ───────────────────────────────────────────────────────────


async def test_tools_list_keeps_original_four_first_and_adds_new_tools(mcp):
    async with Client(mcp) as client:
        listed = await client.list_tools()
    names = [t.name for t in listed]
    assert names[:4] == ORIGINAL_TOOLS
    assert names[4:] == NEW_TOOLS + DUB_TOOLS
    assert len(names) >= 9
    for tool in listed:
        assert tool.inputSchema["type"] == "object"
        assert tool.description


async def test_original_tool_schemas_are_unchanged(mcp):
    async with Client(mcp) as client:
        schemas = {t.name: t.inputSchema for t in await client.list_tools()}
    assert set(schemas["voicebox_speak"]["properties"]) == {
        "text",
        "profile",
        "engine",
        "personality",
        "language",
        "model_size",
    }
    assert schemas["voicebox_speak"]["required"] == ["text"]
    # D0 added the optional `format`; nothing new is required, so old calls still validate.
    assert set(schemas["voicebox_transcribe"]["properties"]) == {"audio_base64", "audio_path", "language", "model", "format"}
    assert not schemas["voicebox_transcribe"].get("required")
    assert schemas["voicebox_transcribe"]["properties"]["format"]["enum"] == ["text", "json", "srt", "vtt"]
    assert set(schemas["voicebox_list_captures"]["properties"]) == {"limit", "offset"}
    assert schemas["voicebox_list_profiles"].get("properties", {}) == {}


async def test_new_tool_schemas(mcp):
    async with Client(mcp) as client:
        schemas = {t.name: t.inputSchema for t in await client.list_tools()}
    assert schemas["voicebox_design_voice"]["required"] == ["name", "description"]
    assert schemas["voicebox_describe_voice"]["required"] == ["description"]
    assert schemas["voicebox_clone_voice"]["required"] == ["name"]
    assert set(schemas["voicebox_clone_voice"]["properties"]) == {
        "name",
        "audio_base64",
        "audio_path",
        "ref_text",
        "language",
    }
    assert set(schemas["voicebox_list_voices"]["properties"]) == {"engine", "kind"}


# ─── voicebox_list_voices ─────────────────────────────────────────────────


async def test_list_voices_returns_profiles_and_presets(mcp, sessions):
    data = (await _call(mcp, "voicebox_list_voices")).data
    ids = [v["id"] for v in data["voices"]]
    assert ids[0] == "p-morgan"
    assert "kokoro:af_heart" in ids
    assert data["total"] == len(ids)


async def test_list_voices_filters(mcp, sessions):
    kokoro = (await _call(mcp, "voicebox_list_voices", {"engine": "kokoro"})).data["voices"]
    assert kokoro
    assert all(v["engine"] == "kokoro" for v in kokoro)
    cloned = (await _call(mcp, "voicebox_list_voices", {"kind": "cloned"})).data["voices"]
    assert [v["id"] for v in cloned] == ["p-morgan"]


async def test_list_voices_unknown_engine_names_choices(mcp, sessions):
    error = _error(await _call(mcp, "voicebox_list_voices", {"engine": "eleven"}))
    assert error["code"] == "engine_not_found"
    assert error["param"] == "engine"
    assert "kokoro" in error["message"]


# ─── voicebox_list_languages ──────────────────────────────────────────────


async def test_list_languages(mcp):
    data = (await _call(mcp, "voicebox_list_languages")).data
    by_code = {lang["code"]: lang for lang in data["languages"]}
    assert by_code["en"]["name"] == "English"
    assert "kokoro" in by_code["en"]["engines"]
    assert "en" in data["profile_languages"]
    assert "ja" in data["profile_languages"]
    assert "de" in data["transcription_languages"]


# ─── voicebox_health / voicebox_capabilities ──────────────────────────────


@pytest.fixture
def stub_status(monkeypatch):
    def status(name, engine, downloaded, loaded=False, available=True):
        return SimpleNamespace(
            model_name=name,
            engine=engine,
            downloaded=downloaded,
            loaded=loaded,
            downloading=False,
            available=available,
            unavailable_reason=None if available else "Needs a newer PyTorch.",
        )

    async def fake_model_status():
        return SimpleNamespace(
            models=[
                status("kokoro", "kokoro", True, loaded=True),
                status("omnivoice", "omnivoice", True, available=False),
                status("whisper-base", "whisper", False),
                status("qwen3-0.6b", "qwen_llm", False),
            ]
        )

    async def fake_health():
        return SimpleNamespace(
            status="healthy",
            backend_type="pytorch",
            backend_variant="cpu",
            gpu_available=False,
            gpu_type=None,
            gpu_compatibility_warning=None,
        )

    monkeypatch.setattr(model_routes, "get_model_status", fake_model_status)
    monkeypatch.setattr(health_routes, "health", fake_health)


async def test_health_reports_per_capability_readiness(mcp, sessions, stub_status, monkeypatch):
    monkeypatch.setattr(resolve, "resolve_profile", lambda explicit, client_id, db: SimpleNamespace(name="Morgan"))
    data = (await _call(mcp, "voicebox_health")).data
    assert data["status"] == "healthy"
    assert data["device"]["backend"] == "pytorch"
    tts, stt, llm = (data["capabilities"][k] for k in ("tts", "stt", "llm"))
    assert tts["ready"] is True
    assert tts["downloaded"] == ["kokoro"]
    assert tts["loaded"] == ["kokoro"]
    assert tts["unavailable"] == {"omnivoice": "Needs a newer PyTorch."}
    assert tts["hint"] is None
    assert stt["ready"] is False
    assert "whisper-turbo" in stt["hint"]
    assert llm["ready"] is False
    assert data["voices"] == {"profiles": 1, "default_voice": "Morgan"}


async def test_capabilities_matches_well_known_document(mcp):
    data = (await _call(mcp, "voicebox_capabilities")).data
    assert data["name"] == "Voicebox"
    assert data["mcp"]["url"] == "http://127.0.0.1:17493/mcp"
    assert data["openai"]["base_url"] == "http://127.0.0.1:17493/v1"


# ─── voicebox_describe_voice / voicebox_design_voice ──────────────────────


async def test_describe_voice_returns_attributes_and_saves_nothing(mcp, sessions):
    data = (
        await _call(
            mcp, "voicebox_describe_voice", {"description": "A warm, gravelly older man with a slow Scottish lilt."}
        )
    ).data
    assert data["attributes"] == {
        "gender": "male",
        "age": "elderly",
        "pitch": None,
        "pace": "slow",
        "accent": "scottish",
        "tone": ["warm", "gravelly"],
    }
    assert data["tips"] == []
    assert data["saved"] is False
    assert data["engine"] == "qwen_voice_design"
    with sessions() as db:
        assert db.query(VoiceProfile).count() == 1


async def test_describe_voice_tips_for_vague_description(mcp):
    data = (await _call(mcp, "voicebox_describe_voice", {"description": "robot"})).data
    assert len(data["tips"]) == 3


async def test_describe_voice_empty_is_structured_error(mcp):
    error = _error(await _call(mcp, "voicebox_describe_voice", {"description": "   "}))
    assert error["code"] == "invalid_description"
    assert error["type"] == "invalid_request_error"


async def test_design_voice_saves_designed_profile(mcp, sessions):
    data = (
        await _call(
            mcp,
            "voicebox_design_voice",
            {"name": "Narrator", "description": "A calm, deep middle-aged woman.", "language": "de"},
        )
    ).data
    assert data["name"] == "Narrator"
    assert data["kind"] == "designed"
    assert data["engine"] == "qwen_voice_design"
    assert data["language"] == "de"
    assert data["attributes"]["gender"] == "female"
    with sessions() as db:
        row = db.query(VoiceProfile).filter_by(name="Narrator").one()
        assert row.design_prompt == "A calm, deep middle-aged woman."


@pytest.mark.parametrize(
    ("args", "code", "param", "needle"),
    [
        ({"name": "Morgan", "description": "A deep voice."}, "name_taken", "name", "Morgan"),
        ({"name": "X", "description": "A deep voice.", "language": "xx"}, "unsupported_language", "language", "en, "),
        ({"name": "X", "description": ""}, "invalid_description", "description", "empty"),
        ({"name": "X", "description": "a" * 2001}, "invalid_description", "description", "2000"),
    ],
)
async def test_design_voice_errors(mcp, sessions, args, code, param, needle):
    error = _error(await _call(mcp, "voicebox_design_voice", args))
    assert (error["code"], error["param"]) == (code, param)
    assert needle in error["message"]


# ─── voicebox_clone_voice ─────────────────────────────────────────────────


async def test_clone_voice_with_ref_text(mcp, sessions):
    data = (
        await _call(
            mcp,
            "voicebox_clone_voice",
            {"name": "Sam", "audio_base64": _wav_b64(), "ref_text": "Hello there, this is Sam."},
        )
    ).data
    assert data["kind"] == "cloned"
    assert data["engine"] == "qwen"
    assert data["reference_text"] == "Hello there, this is Sam."
    assert data["reference_text_transcribed"] is False
    with sessions() as db:
        sample = db.query(ProfileSample).filter_by(profile_id=data["id"]).one()
        assert sample.reference_text == "Hello there, this is Sam."


async def test_clone_voice_transcribes_when_ref_text_missing(mcp, sessions, monkeypatch):
    seen = {}

    async def fake_transcribe(path, language, model):
        seen["exists"] = Path(path).is_file()
        seen["language"] = language
        return {"text": " Transcribed words. "}

    monkeypatch.setattr(tools, "_transcribe_file", fake_transcribe)
    data = (
        await _call(mcp, "voicebox_clone_voice", {"name": "Sam", "audio_base64": _wav_b64(), "language": "fr"})
    ).data
    assert data["reference_text"] == "Transcribed words."
    assert data["reference_text_transcribed"] is True
    assert seen == {"exists": True, "language": "fr"}


async def test_clone_voice_whisper_missing_reuses_model_not_downloaded(mcp, sessions, monkeypatch):
    async def fake_transcribe(path, language, model):
        raise ValueError("Whisper model 'turbo' is not yet downloaded. Open Voicebox → Settings → Models.")

    monkeypatch.setattr(tools, "_transcribe_file", fake_transcribe)
    error = _error(await _call(mcp, "voicebox_clone_voice", {"name": "Sam", "audio_base64": _wav_b64()}))
    assert error["code"] == "model_not_downloaded"
    assert "ref_text" in error["message"]
    with sessions() as db:
        assert db.query(VoiceProfile).count() == 1


async def test_clone_voice_bad_audio_rolls_back_profile(mcp, sessions):
    error = _error(
        await _call(mcp, "voicebox_clone_voice", {"name": "Sam", "audio_base64": _wav_b64(0.5), "ref_text": "Hi."})
    )
    assert error["code"] == "invalid_audio"
    assert "too short" in error["message"]
    with sessions() as db:
        assert db.query(VoiceProfile).filter_by(name="Sam").count() == 0


async def test_clone_voice_sample_write_failure_rolls_back_profile(mcp, sessions, monkeypatch):
    import backend.services.profiles as profiles_svc

    def failing_save(audio, path, sr):
        raise OSError("disk full")

    monkeypatch.setattr(profiles_svc, "save_audio", failing_save)
    error = _error(
        await _call(mcp, "voicebox_clone_voice", {"name": "Sam", "audio_base64": _wav_b64(), "ref_text": "Hi."})
    )
    assert error["code"] == "sample_save_failed"
    assert error["type"] == "server_error"
    assert "disk full" in error["message"]
    with sessions() as db:
        assert db.query(VoiceProfile).filter_by(name="Sam").count() == 0
    retry = await _call(mcp, "voicebox_clone_voice", {"name": "Sam", "audio_base64": _wav_b64(), "ref_text": "Hi."})
    assert _error(retry)["code"] == "sample_save_failed"


async def test_list_voices_description_marks_engine_presets_http_only(mcp):
    async with Client(mcp) as client:
        tool = next(t for t in await client.list_tools() if t.name == "voicebox_list_voices")
    assert "only as `voice` in POST /v1/audio/speech" in tool.description


async def test_clone_voice_audio_path_loopback_only(mcp, sessions, tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(base64.b64decode(_wav_b64()))
    error = _error(
        await _call(mcp, "voicebox_clone_voice", {"name": "Sam", "audio_path": str(clip), "ref_text": "Hi."})
    )
    assert error["code"] == "audio_path_not_allowed"


async def test_clone_voice_audio_path_from_loopback(mcp, sessions, tmp_path, monkeypatch):
    monkeypatch.setattr(agent_tools, "request_is_loopback", lambda: True)
    clip = tmp_path / "clip.wav"
    clip.write_bytes(base64.b64decode(_wav_b64()))
    data = (await _call(mcp, "voicebox_clone_voice", {"name": "Sam", "audio_path": str(clip), "ref_text": "Hi."})).data
    assert data["name"] == "Sam"
    assert clip.exists()


@pytest.mark.parametrize(
    ("args", "code"),
    [
        ({"name": "Sam"}, "invalid_audio_input"),
        ({"name": "Sam", "audio_base64": "%%%"}, "invalid_audio_input"),
        ({"name": "Morgan", "audio_base64": "AAAA", "ref_text": "Hi."}, "name_taken"),
        ({"name": "Sam", "audio_base64": "AAAA", "language": "klingon"}, "unsupported_language"),
    ],
)
async def test_clone_voice_errors(mcp, sessions, args, code):
    assert _error(await _call(mcp, "voicebox_clone_voice", args))["code"] == code


# ─── history://recent ─────────────────────────────────────────────────────


async def test_history_recent_resource(mcp, sessions):
    start = datetime(2026, 11, 1)
    with sessions() as db:
        for i in range(25):
            db.add(
                Generation(
                    id=f"g{i:02d}",
                    profile_id="p-morgan",
                    text=f"line {i}",
                    engine="kokoro",
                    created_at=start + timedelta(minutes=i),
                )
            )
        db.commit()
    async with Client(mcp) as client:
        resources = await client.list_resources()
        assert [str(r.uri) for r in resources] == ["history://recent"]
        contents = await client.read_resource("history://recent")
    payload = json.loads(contents[0].text)
    assert payload["total"] == 25
    assert len(payload["generations"]) == 20
    assert payload["generations"][0]["id"] == "g24"
    assert payload["generations"][0]["profile_name"] == "Morgan"
