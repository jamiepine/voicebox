"""In-process pub/sub for dub job progress, streamed to the UI at GET /dub/events."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

_subscribers: dict[asyncio.Queue[dict[str, Any]], asyncio.AbstractEventLoop] = {}


def subscribe() -> asyncio.Queue[dict[str, Any]]:
    """A queue of ``{"event": name, "data": payload}`` items; call from the subscriber's loop."""
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
    _subscribers[queue] = asyncio.get_running_loop()
    return queue


def unsubscribe(queue: asyncio.Queue[dict[str, Any]]) -> None:
    _subscribers.pop(queue, None)


def _offer(queue: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(item)


def publish(event: str, payload: dict[str, Any]) -> None:
    """Fan out to every subscriber without blocking, from any thread. A lagging
    client misses events and catches up from GET /dub/jobs/{id}."""
    item = {"event": event, "data": payload}
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        current = None
    for queue, loop in list(_subscribers.items()):
        if loop is current:
            _offer(queue, item)
        elif not loop.is_closed():
            loop.call_soon_threadsafe(_offer, queue, item)
