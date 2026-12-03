"""In-process pub/sub for dub job progress, streamed to the UI at GET /dub/events."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()


def subscribe() -> asyncio.Queue[dict[str, Any]]:
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
    _subscribers.add(queue)
    return queue


def unsubscribe(queue: asyncio.Queue[dict[str, Any]]) -> None:
    _subscribers.discard(queue)


def publish(kind: str, payload: dict[str, Any]) -> None:
    """Fan out to every subscriber without blocking; a lagging client misses events
    and catches up from GET /dub/jobs/{id}."""
    for queue in list(_subscribers):
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait({"kind": kind, **payload})
