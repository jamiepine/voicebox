"""The dubbing MCP tools, driven through FastMCP's in-memory client."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastmcp import Client
from fastmcp.exceptions import ToolError

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.mcp_server.server import build_mcp_server
from backend.tests.dub_helpers import make_video
from backend.tests.test_dub_voice import (  # noqa: F401 - fixtures
    HAS_FFMPEG,
    client,
    fake_tts,
    llm,
    speechy,
)

DUB_TOOLS = ["voicebox_dub_start", "voicebox_dub_status", "voicebox_dub_get_lines", "voicebox_dub_export"]


def _call(client, name: str, args: dict):  # noqa: F811
    """Run one tool call on the app's event loop, where the dub worker lives."""
    mcp = build_mcp_server()

    async def run():
        async with Client(mcp) as mcp_client:
            result = await mcp_client.call_tool(name, args)
        return result.structured_content or json.loads(result.content[0].text)

    return client.portal.call(run)


def _error(client, name: str, args: dict) -> dict:  # noqa: F811
    with pytest.raises(ToolError) as info:
        _call(client, name, args)
    return json.loads(str(info.value))["error"]


@pytest.fixture
def talk(tmp_path, monkeypatch):
    from backend.mcp_server import dub_tools
    from backend.tests import dub_helpers

    monkeypatch.setattr(dub_tools, "request_is_loopback", lambda: True)

    speech = tmp_path / "speech.wav"
    sf.write(speech, speechy(6.0, 44100), 44100)
    src = make_video(tmp_path / "talk.mp4", seconds=6.0, audio_file=speech)

    async def transcribe(self, path, language=None, model_size=None, word_timestamps=False):
        from backend.utils.transcript import TimedTranscript, TranscriptSegment

        return TimedTranscript(text="", language="en", segments=[
            TranscriptSegment(id=0, start=0.2, end=3.0, text="This is the first sentence."),
            TranscriptSegment(id=1, start=3.2, end=6.0, text="And here is the second one."),
        ])

    monkeypatch.setattr(dub_helpers.FakeSTT, "transcribe_timed", transcribe)
    return src


async def test_dub_tools_are_listed_with_schemas():
    async with Client(build_mcp_server()) as mcp_client:
        listed = {t.name: t for t in await mcp_client.list_tools()}
    for name in DUB_TOOLS:
        assert listed[name].description
    start = listed["voicebox_dub_start"].inputSchema
    assert set(start["required"]) == {"path", "target_languages", "consent"}
    assert listed["voicebox_dub_get_lines"].inputSchema["properties"]["format"]["enum"] == ["json", "srt"]


def test_start_refuses_without_consent_or_file(client, tmp_path, monkeypatch):  # noqa: F811
    from backend.mcp_server import dub_tools

    monkeypatch.setattr(dub_tools, "request_is_loopback", lambda: True)
    talk = tmp_path / "talk.wav"
    sf.write(talk, np.zeros(16000, dtype=np.float32), 16000)

    err = _error(client, "voicebox_dub_start", {"path": str(talk), "target_languages": ["es"], "consent": False})
    assert err["code"] == "consent_required"
    err = _error(client, "voicebox_dub_start",
                 {"path": str(tmp_path / "missing.mp4"), "target_languages": ["es"], "consent": True})
    assert err["code"] == "file_not_found"
    err = _error(client, "voicebox_dub_start",
                 {"path": str(talk), "target_languages": ["es"], "consent": True, "voice": "Nobody"})
    assert err["code"] == "voice_not_found"
    assert _error(client, "voicebox_dub_status", {"project_id": "nope"})["code"] == "not_found"
    monkeypatch.setattr(dub_tools, "request_is_loopback", lambda: False)
    err = _error(client, "voicebox_dub_start", {"path": str(talk), "target_languages": ["es"], "consent": True})
    assert err["code"] == "path_not_allowed"


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_mcp_flow_returns_a_playable_mp4(client, talk, tmp_path):  # noqa: F811
    from backend.database import VoiceProfile, session as db_session
    from backend.utils import media

    db = db_session.SessionLocal()
    db.add(VoiceProfile(name="Me", voice_type="cloned"))
    db.commit()
    db.close()

    started = _call(client, "voicebox_dub_start", {
        "path": str(talk), "target_languages": ["es"], "consent": True, "voice": "Me", "auto_generate": True,
    })
    assert started["expected_stages"][-1] == "mix@es"
    assert started["estimate_seconds"] > 0
    pid = started["project_id"]

    deadline = time.monotonic() + 180
    while True:
        status = _call(client, "voicebox_dub_status", {"project_id": pid})
        if status["status"] not in ("preparing", "generating", "working"):
            break
        assert time.monotonic() < deadline, status
        time.sleep(0.1)
    assert status["status"] == "ready", status
    assert status["languages"]["es"]["takes"]["ready"] == 2
    assert status["languages"]["es"]["mixed"] is True

    lines = _call(client, "voicebox_dub_get_lines", {"project_id": pid, "language": "es"})["lines"]
    assert len(lines) == 2
    assert all(line["translation"]["text"] for line in lines)
    srt = _call(client, "voicebox_dub_get_lines", {"project_id": pid, "language": "es", "format": "srt"})["srt"]
    assert srt.startswith("1\n00:00:00")
    assert _call(client, "voicebox_dub_get_lines", {"project_id": pid, "language": "es", "only_issues": True})[
        "lines"] == []
    assert _error(client, "voicebox_dub_get_lines", {"project_id": pid, "language": "de"})["code"] == "unknown_language"

    out = tmp_path / "out" / "talk.es.mp4"
    out.parent.mkdir()
    exported = _call(client, "voicebox_dub_export",
                     {"project_id": pid, "format": "mp4", "output_path": str(out)})
    if exported["status"] != "done":
        deadline = time.monotonic() + 120
        while (job := _call(client, "voicebox_dub_status", {"project_id": pid, "job_id": exported["job_id"]})[
                "requested_job"])["status"] != "done":
            assert job["status"] in ("queued", "running"), job
            assert time.monotonic() < deadline
            time.sleep(0.1)
    assert exported["path"] == str(out)
    assert out.is_file()
    assert media.video_stream_hash(out) == media.video_stream_hash(talk)
    assert str(out) in [e["path"] for e in _call(client, "voicebox_dub_status", {"project_id": pid})["exports"]]

    err = _error(client, "voicebox_dub_export", {"project_id": pid, "format": "mp4", "output_path": str(out)})
    assert err["code"] == "exists"
    srt_out = _call(client, "voicebox_dub_export", {"project_id": pid, "format": "srt", "language": "ES"})
    assert Path(srt_out["path"]).read_text(encoding="utf-8").startswith("1\n")
    assert srt_out["path"] in [e["path"] for e in _call(client, "voicebox_dub_status", {"project_id": pid})["exports"]]
    err = _error(client, "voicebox_dub_get_lines", {"project_id": pid, "language": "es", "format": "srt",
                                                    "only_issues": True})
    assert err["code"] == "invalid_request"


def test_language_matches_regional_tags_and_returns_the_stored_spelling():
    from types import SimpleNamespace

    from backend.mcp_server.dub_tools import _language

    project = SimpleNamespace(target_languages=["pt-BR", "es"])
    assert _language(project, "pt-br") == "pt-BR"
    assert _language(project, "PT_BR") == "pt-BR"
    with pytest.raises(ToolError):
        _language(project, "pt")


def test_an_exact_stored_tag_wins_over_a_case_insensitive_match():
    from types import SimpleNamespace

    from backend.mcp_server.dub_tools import _language

    project = SimpleNamespace(target_languages=["pt-BR", "pt-br"])
    assert _language(project, "pt-br") == "pt-br"
    assert _language(project, "pt-BR") == "pt-BR"
