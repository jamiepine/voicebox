"""Idle model unloading — free VRAM when no generation has run for a while.

Models load on demand at generate time but are only ever unloaded explicitly
(POST /models/unload) or at shutdown, so an idle instance pins its weights
indefinitely — ~5.6GB for qwen-tts-1.7B, which is most of an 8GB card.

This reaper unloads after a period of inactivity. It is OFF by default; set
VOICEBOX_IDLE_UNLOAD_SECONDS to a positive number of seconds to enable it.

Safety: idleness is read from the serial generation queue and from the
backends' own count of in-flight model calls, and the unload itself goes
through the backends' sweep, which waits for running calls. So a model is never
pulled out from under work. The next request simply reloads the model (the same
cold-start cost already paid on first use).

Every engine is covered (Qwen, Kokoro, Chatterbox, LuxTTS, TADA, OmniVoice,
Whisper, the LLM), not only the default Qwen backend.
"""

import asyncio
import logging
import os
import time

logger = logging.getLogger(__name__)

# Seconds of inactivity before unloading. <= 0 disables the reaper entirely.
IDLE_UNLOAD_SECONDS = int(os.environ.get("VOICEBOX_IDLE_UNLOAD_SECONDS", "0") or 0)

# How often to check. Kept well under the timeout so the granularity is decent.
_POLL_SECONDS = 15

_last_activity: float = time.monotonic()


def mark_activity() -> None:
    """Record generation activity, resetting the idle countdown."""
    global _last_activity
    _last_activity = time.monotonic()


def _is_busy() -> bool:
    """True if a generation is queued or running, or any model call is in flight.

    Model calls are counted by the backends themselves, so this also covers
    work that bypasses the generation queue (/speak, the OpenAI-compatible
    endpoint, MCP, dictation).
    """
    from . import task_queue
    from ..backends import model_activity

    if task_queue._queued_generation_ids or task_queue._running_generation_tasks:
        return True
    active, _ = model_activity()
    return active > 0


def _idle_seconds() -> float:
    """Seconds since the last queue job or model call, whichever is later."""
    from ..backends import model_activity

    _, since_model = model_activity()
    return min(time.monotonic() - _last_activity, since_model)


def _unload_all() -> list[str]:
    """Unload every resident model, of every engine.

    Delegates to the backends' own sweep, which only touches backends that
    already exist, waits for in-flight model calls to finish and holds new ones
    back while it runs, so it cannot pull a model out from under work.
    """
    from ..backends import unload_all_loaded_models

    return unload_all_loaded_models()


async def _tick() -> list[str]:
    """One reaper pass. Returns the names of the backends it unloaded."""
    # Busy work keeps the model alive and re-arms the countdown, so a long
    # generation can never be interrupted by the reaper.
    if _is_busy():
        mark_activity()
        return []

    idle_for = _idle_seconds()
    if idle_for < IDLE_UNLOAD_SECONDS:
        return []

    try:
        unloaded = await asyncio.to_thread(_unload_all)
    except Exception:
        logger.exception("Idle unload failed")
        unloaded = []
    if unloaded:
        logger.info(
            "Idle for %ds — unloaded %s to free memory",
            int(idle_for),
            ", ".join(unloaded),
        )
    mark_activity()  # don't re-run every poll while still idle
    return unloaded


async def _reaper() -> None:
    while True:
        await asyncio.sleep(_POLL_SECONDS)
        await _tick()


def start() -> None:
    """Start the idle reaper if enabled. Call once at startup."""
    if IDLE_UNLOAD_SECONDS <= 0:
        return

    from .task_queue import create_background_task

    mark_activity()
    create_background_task(_reaper())
    logger.info("Idle model unloading enabled (%ds)", IDLE_UNLOAD_SECONDS)
