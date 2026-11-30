import asyncio
import io
import json
import unittest
from unittest.mock import patch

import httpx

from backend.mcp_shim import __main__ as shim


class TestMainConfiguresUtf8Stdio(unittest.TestCase):
    def test_main_configures_utf8_stdio_before_reading_json_rpc(self):
        text = "ação, coração, você"
        request = {
            "jsonrpc": "2.0",
            "method": "voicebox_speak",
            "params": {"text": text, "language": "pt"},
        }
        stdin = io.TextIOWrapper(
            io.BytesIO((json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")),
            encoding="cp1252",
        )
        stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")

        original_run = asyncio.run

        def read_stdin_without_running_proxy(coroutine):
            coroutine.close()
            return original_run(shim._read_stdin_line())

        with (
            patch.object(shim.sys, "stdin", stdin),
            patch.object(shim.sys, "stdout", stdout),
            patch.object(shim.asyncio, "run", read_stdin_without_running_proxy),
        ):
            result = shim.main()

        expected = json.dumps(request, ensure_ascii=False) + "\n"
        assert result == expected
        assert json.loads(result)["params"]["text"] == text
        assert stdout.encoding == "utf-8"


URL = "http://mcp.test/mcp/"
HEALTH_URL = "http://mcp.test/health"
INITIALIZE = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test-client", "version": "1"},
        },
    }
)
INITIALIZED = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
TOOLS_LIST = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})


class FakeMcpServer:
    """Streamable-HTTP MCP endpoint that can forget sessions or go offline."""

    def __init__(self):
        self.sessions: set[str] = set()
        self.counter = 0
        self.offline_posts = 0
        self.always_404 = False
        self.drop_next_response = False
        self.posts: list[tuple[str | None, dict]] = []

    def restart(self):
        self.sessions.clear()

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if self.offline_posts:
            self.offline_posts -= 1
            raise httpx.ConnectError("connection refused", request=request)
        body = json.loads(request.content)
        sid = request.headers.get(shim.SESSION_HEADER)
        self.posts.append((sid, body))
        if self.drop_next_response:
            self.drop_next_response = False
            raise httpx.RemoteProtocolError(
                "Server disconnected without sending a response.", request=request
            )
        if body.get("method") == "initialize":
            self.counter += 1
            new_sid = f"s{self.counter}"
            self.sessions.add(new_sid)
            return httpx.Response(
                200,
                headers={shim.SESSION_HEADER: new_sid},
                json={"jsonrpc": "2.0", "id": body["id"], "result": {"init": new_sid}},
            )
        if self.always_404 or sid not in self.sessions:
            return httpx.Response(
                404,
                json={
                    "jsonrpc": "2.0",
                    "id": "server-error",
                    "error": {"code": -32600, "message": "Session not found"},
                },
            )
        if "id" not in body:
            return httpx.Response(202)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                "event: message\n"
                f"data: {json.dumps({'jsonrpc': '2.0', 'id': body['id'], 'result': {'session': sid}})}\n\n"
            ),
        )

    def methods(self) -> list[tuple[str | None, str]]:
        return [(sid, body.get("method")) for sid, body in self.posts]


class TestSessionRecovery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = FakeMcpServer()
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self.server.handler))
        self.session = shim._Session()
        self.out: list[dict] = []
        patcher = patch.object(shim, "_write_stdout", self.out.append)
        patcher.start()
        self.addCleanup(patcher.stop)
        sleep_patcher = patch.object(shim.asyncio, "sleep", self._no_sleep)
        sleep_patcher.start()
        self.addCleanup(sleep_patcher.stop)

    async def _no_sleep(self, _delay):
        return None

    async def asyncTearDown(self):
        await self.client.aclose()

    async def send(self, raw: str):
        await shim._handle_request(
            self.client, URL, raw, {}, self.session, HEALTH_URL
        )

    async def handshake(self):
        await self.send(INITIALIZE)
        await self.send(INITIALIZED)
        self.out.clear()
        self.server.posts.clear()

    async def test_normal_path_is_unchanged(self):
        await self.send(INITIALIZE)
        await self.send(INITIALIZED)
        await self.send(TOOLS_LIST)

        assert self.out == [
            {"jsonrpc": "2.0", "id": 0, "result": {"init": "s1"}},
            {"jsonrpc": "2.0", "id": 1, "result": {"session": "s1"}},
        ]
        assert self.server.methods() == [
            (None, "initialize"),
            ("s1", "notifications/initialized"),
            ("s1", "tools/list"),
        ]

    async def test_404_reinitializes_and_retries_once(self):
        await self.handshake()
        self.server.restart()

        await self.send(TOOLS_LIST)

        assert self.out == [{"jsonrpc": "2.0", "id": 1, "result": {"session": "s2"}}]
        assert self.server.methods() == [
            ("s1", "tools/list"),
            (None, "initialize"),
            ("s2", "notifications/initialized"),
            ("s2", "tools/list"),
        ]
        assert self.server.posts[1][1] == json.loads(INITIALIZE)
        assert self.server.posts[2][1] == json.loads(INITIALIZED)
        assert self.session.id == "s2"

    async def test_connection_error_reinitializes_and_retries(self):
        await self.handshake()
        self.server.restart()
        self.server.offline_posts = 1

        await self.send(TOOLS_LIST)

        assert self.out == [{"jsonrpc": "2.0", "id": 1, "result": {"session": "s2"}}]
        assert self.server.methods() == [
            (None, "initialize"),
            ("s2", "notifications/initialized"),
            ("s2", "tools/list"),
        ]

    async def test_failed_retry_returns_one_error_without_looping(self):
        await self.handshake()
        self.server.always_404 = True

        await self.send(TOOLS_LIST)

        assert len(self.out) == 1
        assert self.out[0]["id"] == 1
        assert self.out[0]["error"]["code"] == -32000
        assert [m for _, m in self.server.methods()] == [
            "tools/list",
            "initialize",
            "notifications/initialized",
        ]

    async def test_unreachable_after_retry_returns_one_error(self):
        await self.handshake()
        self.server.offline_posts = 10

        await self.send(TOOLS_LIST)

        assert len(self.out) == 1
        assert self.out[0]["id"] == 1
        assert "error" in self.out[0]
        assert self.server.offline_posts == 8

    async def test_notification_recovers_silently(self):
        await self.handshake()
        self.server.restart()

        await self.send(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}})
        )

        assert self.out == []
        assert self.server.methods() == [
            ("s1", "notifications/cancelled"),
            (None, "initialize"),
            ("s2", "notifications/initialized"),
            ("s2", "notifications/cancelled"),
        ]

    async def test_failed_notification_retry_writes_nothing(self):
        await self.handshake()
        self.server.always_404 = True

        await self.send(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}})
        )

        assert self.out == []

    async def test_session_lost_before_initialize_returns_error(self):
        self.session.id = "stale"

        await self.send(TOOLS_LIST)

        assert len(self.out) == 1
        assert self.out[0]["id"] == 1
        assert "error" in self.out[0]
        assert self.server.methods() == [("stale", "tools/list")]

    async def test_next_request_recovers_after_failed_recovery(self):
        await self.handshake()
        self.server.restart()
        self.server.offline_posts = 10

        await self.send(TOOLS_LIST)
        assert len(self.out) == 1 and "error" in self.out[0]

        self.server.offline_posts = 0
        self.out.clear()
        self.server.posts.clear()
        await self.send(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))

        assert self.out == [{"jsonrpc": "2.0", "id": 2, "result": {"session": "s2"}}]
        assert self.server.methods() == [
            (None, "initialize"),
            ("s2", "notifications/initialized"),
            ("s2", "tools/list"),
        ]
        assert self.session.stale is False

        self.out.clear()
        self.server.posts.clear()
        await self.send(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}))
        assert self.server.methods() == [("s2", "tools/list")]

    async def test_protocol_error_is_not_retried(self):
        await self.handshake()
        self.server.drop_next_response = True

        await self.send(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "voicebox_speak", "arguments": {"text": "hi"}},
                }
            )
        )

        assert len(self.out) == 1
        assert self.out[0]["id"] == 7
        assert "error" in self.out[0]
        assert self.server.methods() == [("s1", "tools/call")]
