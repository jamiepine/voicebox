"""One STT backend for every model id: Whisper sizes and Parakeet.

Callers (routes, captures, dubbing, MCP, the OpenAI-compatible API) pass a
model id such as ``turbo`` or ``parakeet-v3`` and never need to know which
engine runs it. The router holds the platform's Whisper backend and builds the
Parakeet backend on first use.

``model_size`` stays the Whisper size: it is the default for callers that
name no model, so Parakeet only runs when someone asks for it.

Only one engine keeps its weights in memory. Before a call runs on one engine,
the other is unloaded if nothing is using it; a call already running on it
keeps its model until it finishes, and the model is unloaded when that call
ends. A named unload refuses an engine that is in use.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager

from ..utils.transcript import TimedTranscript
from . import PARAKEET_MODEL_SIZE, UnsupportedSTTLanguageError, stt_language_error

logger = logging.getLogger(__name__)


class STTModelBusyError(RuntimeError):
    """The STT model is loading or transcribing and can't be unloaded now."""

WHISPER = "whisper"
PARAKEET = "parakeet"


def stt_engine(model_size: str | None) -> str:
    return PARAKEET if model_size == PARAKEET_MODEL_SIZE else WHISPER


class STTRouter:
    def __init__(self, whisper, parakeet_factory: Callable[[], object]):
        self.whisper = whisper
        self._parakeet_factory = parakeet_factory
        self._parakeet = None
        self._lock = threading.Lock()
        self._busy = {WHISPER: 0, PARAKEET: 0}
        self._latest = WHISPER

    @property
    def model_size(self) -> str:
        return self.whisper.model_size

    @property
    def parakeet(self):
        with self._lock:
            if self._parakeet is None:
                self._parakeet = self._parakeet_factory()
            return self._parakeet

    def _backend(self, engine: str):
        return self.parakeet if engine == PARAKEET else self.whisper

    def _existing(self, engine: str):
        return self._parakeet if engine == PARAKEET else self.whisper

    def _is_model_cached(self, model_size: str) -> bool:
        return self._backend(stt_engine(model_size))._is_model_cached(model_size)

    def is_loaded(self) -> bool:
        """Whether any STT model is resident (device sweeps unload it)."""
        return any(b is not None and b.is_loaded() for b in (self.whisper, self._parakeet))

    def is_model_loaded(self, model_size: str) -> bool:
        backend = self._existing(stt_engine(model_size))
        if backend is None or not backend.is_loaded():
            return False
        return stt_engine(model_size) == PARAKEET or backend.model_size == model_size

    def unload_model(self) -> None:
        for backend in (self.whisper, self._parakeet):
            if backend is not None and backend.is_loaded():
                backend.unload_model()

    def unload_model_size(self, model_size: str) -> bool:
        """Unload *model_size* if it is the resident model of its engine.

        Raises STTModelBusyError while a call is loading or running on that
        engine, so its model (or its files) can't go away underneath it.
        """
        engine = stt_engine(model_size)
        with self._lock:
            if self._busy[engine] and (engine == PARAKEET or self.is_model_loaded(model_size)):
                raise STTModelBusyError(f"The {model_size} model is in use; try again when it finishes.")
            if not self.is_model_loaded(model_size):
                return False
            self._existing(engine).unload_model()
            return True

    def _unload_idle(self, engine: str) -> None:
        backend = self._existing(engine)
        if backend is None or self._busy[engine] or not backend.is_loaded():
            return
        logger.info("Unloading the idle %s model", engine)
        try:
            backend.unload_model()
        except Exception as exc:
            logger.warning("Could not unload the %s model: %s", engine, exc)

    @asynccontextmanager
    async def _use(self, model_size: str):
        engine = stt_engine(model_size)
        other = WHISPER if engine == PARAKEET else PARAKEET
        backend = self._backend(engine)
        with self._lock:
            self._busy[engine] += 1
            self._latest = engine
            self._unload_idle(other)
        try:
            yield backend
        finally:
            with self._lock:
                self._busy[engine] -= 1
                if self._latest != engine:
                    self._unload_idle(engine)

    def _resolve(self, model_size: str | None, language: str | None) -> str:
        size = model_size or self.model_size
        problem = stt_language_error(size, language)
        if problem:
            raise UnsupportedSTTLanguageError(problem)
        return size

    async def load_model(self, model_size: str | None = None) -> None:
        size = model_size or self.model_size
        async with self._use(size) as backend:
            await backend.load_model(size)

    load_model_async = load_model

    async def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        model_size: str | None = None,
    ) -> str:
        size = self._resolve(model_size, language)
        async with self._use(size) as backend:
            return await backend.transcribe(audio_path, language, size)

    async def transcribe_timed(
        self,
        audio_path: str,
        language: str | None = None,
        model_size: str | None = None,
        word_timestamps: bool = False,
    ) -> TimedTranscript:
        size = self._resolve(model_size, language)
        async with self._use(size) as backend:
            return await backend.transcribe_timed(audio_path, language, size, word_timestamps=word_timestamps)
