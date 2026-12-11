"""The agent speak surfaces strip markdown before generation.

POST /speak and the MCP ``voicebox_speak`` tool both pass their text through
``to_speakable`` (see ``backend/utils/speakable.py``) so engines don't read
``**`` or ``#`` aloud. The OpenAI-compatible route is covered in
``test_openai_compat.py``. POST /generate is intentionally untouched.
"""

import pytest
from fastapi import HTTPException

import backend.routes.generations as generations
import backend.routes.speak as speak_route
from backend import models
from backend.mcp_server import tools

MARKDOWN = "## Done\n\nFixed **two** bugs in `api.py`:\n\n- one\n- two\n\n```py\nprint(1)\n```"
SPOKEN = "Done.\n\nFixed two bugs in api.py:\n\none.\ntwo."


class _FakeGeneration:
    id = "gen-test"
    status = "generating"

    def model_dump(self, mode="json"):
        return {"id": self.id, "status": self.status}


class _FakeProfile:
    id = "p1"
    name = "Morgan"
    language = "en"
    personality = None


class _FakeQuery:
    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return None


class _FakeDB:
    def query(self, *args, **kwargs):
        return _FakeQuery()

    def close(self):
        pass


class _FakeRequest:
    def __init__(self):
        self.headers = {}


@pytest.fixture
def captured_request(monkeypatch):
    captured = {}

    async def fake_generate_speech(req, db, source=None):
        captured["req"] = req
        return _FakeGeneration()

    monkeypatch.setattr(generations, "generate_speech", fake_generate_speech)
    monkeypatch.setattr(speak_route.mcp_events, "publish", lambda *a, **k: None)
    monkeypatch.setattr(tools.mcp_events, "publish", lambda *a, **k: None)
    monkeypatch.setattr(speak_route, "resolve_profile", lambda profile, client_id, db: _FakeProfile())
    monkeypatch.setattr(tools, "resolve_profile", lambda profile, client_id, db: _FakeProfile())
    monkeypatch.setattr(tools, "get_db", lambda: iter([_FakeDB()]))
    return captured


async def _call_mcp(text):
    from fastmcp import FastMCP

    mcp = FastMCP("test")
    tools.register_tools(mcp)
    await mcp.call_tool("voicebox_speak", {"text": text})


async def test_rest_speak_strips_markdown(captured_request):
    await speak_route.speak(models.SpeakRequest(text=MARKDOWN), _FakeRequest(), _FakeDB())
    assert captured_request["req"].text == SPOKEN


async def test_rest_speak_rejects_markdown_with_nothing_speakable(captured_request):
    with pytest.raises(HTTPException) as exc_info:
        await speak_route.speak(models.SpeakRequest(text="```\ncode only\n```"), _FakeRequest(), _FakeDB())
    assert exc_info.value.status_code == 400
    assert "req" not in captured_request


async def test_mcp_speak_strips_markdown(captured_request):
    await _call_mcp(MARKDOWN)
    assert captured_request["req"].text == SPOKEN


async def test_mcp_speak_rejects_markdown_with_nothing_speakable(captured_request):
    with pytest.raises(Exception, match="Nothing left to speak"):
        await _call_mcp("![](diagram.png)")
    assert "req" not in captured_request
