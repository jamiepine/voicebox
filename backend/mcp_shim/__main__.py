"""voicebox-mcp — stdio ↔ Streamable-HTTP MCP proxy.

Some MCP clients only speak stdio. They spawn this binary, we pipe each
JSON-RPC message to ``http://127.0.0.1:<port>/mcp/``, and stream the
server's response back. The Voicebox server does all the real work.

Environment variables:
  VOICEBOX_PORT       Voicebox server port (default 17493).
  VOICEBOX_HOST       Host (default 127.0.0.1).
  VOICEBOX_CLIENT_ID  Forwarded as X-Voicebox-Client-Id on every request.

Stdout is JSON-RPC only. Diagnostics go to stderr.
Exit 0 on clean EOF, 1 on transport error, 2 if backend never answers.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx


CLIENT_ID_HEADER = "X-Voicebox-Client-Id"
SESSION_HEADER = "mcp-session-id"
HEALTH_TIMEOUT_S = 30.0
DEFAULT_PORT = 17493
RECONNECT_TIMEOUT_S = 10.0
INITIALIZED_NOTIFICATION = '{"jsonrpc":"2.0","method":"notifications/initialized"}'
# Raised before the request reached the server, so it is safe to resend.
RETRYABLE_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)


def _err(msg: str) -> None:
    print(f"voicebox-mcp: {msg}", file=sys.stderr, flush=True)


def _base_url() -> tuple[str, str]:
    host = os.environ.get("VOICEBOX_HOST", "127.0.0.1")
    port = int(os.environ.get("VOICEBOX_PORT", str(DEFAULT_PORT)))
    return f"http://{host}:{port}/mcp/", f"http://{host}:{port}/health"


async def _wait_for_backend(
    client: httpx.AsyncClient,
    health_url: str,
    timeout: float = HEALTH_TIMEOUT_S,
) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        try:
            r = await client.get(health_url, timeout=2.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        await asyncio.sleep(0.5)
    return False


async def _read_stdin_line() -> str | None:
    """Async-read a single line from stdin. Returns None on EOF."""
    loop = asyncio.get_running_loop()
    line = await loop.run_in_executor(None, sys.stdin.readline)
    if not line:
        return None
    return line


def _write_stdout(obj: Any) -> None:
    """Write a JSON object to stdout as one line, flushed."""
    sys.stdout.write(json.dumps(obj, separators=(",", ":")))
    sys.stdout.write("\n")
    sys.stdout.flush()


@dataclass
class _Session:
    """MCP session state, plus the client's handshake for replay."""

    id: str | None = None
    initialize: str | None = None
    initialized: str | None = None
    # Set while a replayed handshake hasn't completed; the next message
    # replays it before being forwarded.
    stale: bool = False


class _SessionLost(Exception):
    """The server no longer knows our session id (e.g. it restarted)."""


class _Unreachable(Exception):
    """The request never reached the server."""


class _HttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


def _is_session_lost(status: int, body: bytes) -> bool:
    # The Streamable HTTP spec answers an unknown session with 404; older
    # MCP SDKs answered 400 "No valid session ID provided".
    if status == 404:
        return True
    return status == 400 and b"session" in body.lower()


def _write_error(request_id: Any, message: str) -> None:
    _write_stdout(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32000, "message": message},
        }
    )


async def _post(
    client: httpx.AsyncClient,
    url: str,
    raw: str,
    headers: dict[str, str],
    session: _Session,
    *,
    emit: bool,
) -> None:
    """POST one payload. Relays the response to stdout when ``emit``."""
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        **headers,
    }
    sent_session = session.id
    if sent_session:
        req_headers[SESSION_HEADER] = sent_session

    try:
        async with client.stream(
            "POST", url, headers=req_headers, content=raw.encode("utf-8")
        ) as response:
            if response.status_code >= 400:
                body = await response.aread()
                _err(
                    f"server {response.status_code}: "
                    f"{body.decode('utf-8', errors='replace')[:400]}"
                )
                if sent_session and _is_session_lost(response.status_code, body):
                    raise _SessionLost(f"session {sent_session} not found")
                raise _HttpError(response.status_code)

            # Capture session id on initialize.
            if session.id is None:
                sid = response.headers.get(SESSION_HEADER)
                if sid:
                    session.id = sid

            if response.status_code == 202:
                return  # notification acknowledged
            if not emit:
                await response.aread()
                return

            ctype = response.headers.get("content-type", "")
            if "text/event-stream" in ctype:
                # SSE frames: lines prefixed "data: ..." contain the JSON-RPC msg.
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        payload = line[5:].strip()
                        if not payload:
                            continue
                        try:
                            _write_stdout(json.loads(payload))
                        except json.JSONDecodeError:
                            _err(f"malformed SSE payload: {payload[:200]}")
            else:
                body = await response.aread()
                try:
                    _write_stdout(json.loads(body))
                except json.JSONDecodeError:
                    _err(
                        f"non-JSON response ({ctype}): "
                        f"{body.decode('utf-8', errors='replace')[:200]}"
                    )
    except RETRYABLE_ERRORS as exc:
        raise _Unreachable(repr(exc)) from exc


async def _reinitialize(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    session: _Session,
) -> None:
    """Open a fresh session by replaying the client's handshake silently."""
    session.id = None
    session.stale = True
    await _post(client, url, session.initialize, headers, session, emit=False)
    await _post(
        client,
        url,
        session.initialized or INITIALIZED_NOTIFICATION,
        headers,
        session,
        emit=False,
    )
    session.stale = False


async def _handle_request(
    client: httpx.AsyncClient,
    url: str,
    raw: str,
    headers: dict[str, str],
    session: _Session,
    health_url: str | None = None,
) -> None:
    """Forward one JSON-RPC payload to the server and relay the response.

    If the server lost our session (it restarted) or can't be reached, open
    a new session by replaying the client's handshake, then retry the
    payload once. A second failure becomes one JSON-RPC error.
    """
    try:
        message = json.loads(raw)
    except json.JSONDecodeError as exc:
        _err(f"invalid JSON on stdin: {exc}")
        return

    method = message.get("method") if isinstance(message, dict) else None
    request_id = message.get("id") if isinstance(message, dict) else None
    # Notifications (no "id") don't expect a response body. Server returns
    # 202 Accepted and we stay quiet.
    is_notification = isinstance(message, dict) and "id" not in message

    if method == "initialize":
        session.id = None
        session.initialize = raw
        session.initialized = None
        session.stale = False
    elif method == "notifications/initialized":
        session.initialized = raw

    def fail(reason: str) -> None:
        if not is_notification:
            _write_error(request_id, f"Voicebox MCP proxy: {reason}")

    if session.stale and session.initialize and method != "initialize":
        # An earlier recovery failed: this message gets the one handshake
        # replay instead of a fresh first attempt.
        await _reconnect_and_send(client, url, raw, headers, session, method, fail)
        return

    try:
        await _post(client, url, raw, headers, session, emit=True)
        return
    except _HttpError as exc:
        fail(f"got HTTP {exc.status}")
        return
    except (_SessionLost, _Unreachable) as exc:
        first_failure: Exception = exc
    except httpx.HTTPError as exc:
        _err(f"request failed: {exc!r}")
        fail(f"request failed ({type(exc).__name__})")
        return

    _err(f"{first_failure}; reconnecting and retrying once")
    if isinstance(first_failure, _Unreachable) and health_url:
        await _wait_for_backend(client, health_url, RECONNECT_TIMEOUT_S)

    if (
        method != "initialize"
        and session.initialize is None
        and isinstance(first_failure, _SessionLost)
    ):
        fail("session expired before initialize was seen")
        return
    await _reconnect_and_send(client, url, raw, headers, session, method, fail)


async def _reconnect_and_send(
    client: httpx.AsyncClient,
    url: str,
    raw: str,
    headers: dict[str, str],
    session: _Session,
    method: str | None,
    fail: Callable[[str], None],
) -> None:
    """Replay the handshake when one is known, then send ``raw`` once."""
    try:
        if method != "initialize" and session.initialize is not None:
            await _reinitialize(client, url, headers, session)
            if method == "notifications/initialized":
                return  # already replayed by _reinitialize
        await _post(client, url, raw, headers, session, emit=True)
    except _HttpError as exc:
        fail(f"got HTTP {exc.status} after reconnecting")
    except (_SessionLost, _Unreachable, httpx.HTTPError) as exc:
        _err(f"retry failed: {exc!r}")
        fail("Voicebox server unavailable; retry after reconnecting failed")


async def _run() -> int:
    url, health_url = _base_url()
    forward_headers: dict[str, str] = {}
    client_id = os.environ.get("VOICEBOX_CLIENT_ID")
    if client_id:
        forward_headers[CLIENT_ID_HEADER] = client_id

    session = _Session()

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        if not await _wait_for_backend(client, health_url):
            _err(
                f"timed out waiting for Voicebox at {health_url} — is the app open?"
            )
            return 2

        try:
            while True:
                line = await _read_stdin_line()
                if line is None:
                    return 0
                line = line.strip()
                if not line:
                    continue
                await _handle_request(
                    client, url, line, forward_headers, session, health_url
                )
        except (KeyboardInterrupt, SystemExit):
            return 0
        except Exception as exc:
            _err(f"proxy failed: {exc!r}")
            return 1


def main() -> int:
    # MCP stdio frames are UTF-8 regardless of the Windows ANSI code page.
    for stream in (sys.stdin, sys.stdout):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    try:
        return asyncio.run(_run())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
