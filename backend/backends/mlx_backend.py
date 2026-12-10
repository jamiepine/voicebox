"""
MLX backend implementation for TTS and STT using mlx-audio.
"""

from typing import Optional, List, Tuple
import asyncio
import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

# All MLX calls run on one worker thread; see mlx_thread.py.
from .mlx_thread import _mlx_executor, _run_on_mlx_thread  # noqa: E402,F401

# PATCH: Import and apply offline patch BEFORE any huggingface_hub usage
# This prevents mlx_audio from making network requests when models are cached
from ..utils.hf_offline_patch import patch_huggingface_hub_offline, ensure_original_qwen_config_cached  # noqa: E402

patch_huggingface_hub_offline()
ensure_original_qwen_config_cached()

from . import TTSBackend, STTBackend, LANGUAGE_CODE_TO_NAME, WHISPER_HF_REPOS  # noqa: E402
from .base import (  # noqa: E402
    is_model_cached,
    combine_voice_prompts as _combine_voice_prompts,
    model_load_progress,
    empty_mlx_cache,
    estimate_max_new_tokens,
)
from ..utils.cache import get_cache_key, get_cached_voice_prompt, cache_voice_prompt  # noqa: E402
from ..utils.transcript import TimedTranscript, normalize_segments, whisper_language  # noqa: E402


def _decode_budget(text: str, params) -> int | None:
    """Per-call ``max_tokens`` for mlx-audio's Qwen3-TTS ``generate()``.

    Without it a missed codec EOS decodes until mlx-audio's own limit:
    4096 tokens per segment (~5.5 min of audio) on the pinned 0.4.1, or the
    checkpoint's 8192 (~11 min) on newer releases. Uses the same
    length-scaled budget as the PyTorch path (``estimate_max_new_tokens``),
    but never raises a smaller default the installed mlx-audio already has.
    Returns None when ``generate()`` takes no ``max_tokens``.
    """
    param = params.get("max_tokens")
    if param is None:
        return None
    budget = estimate_max_new_tokens(text)
    if isinstance(param.default, int) and param.default > 0:
        budget = min(budget, param.default)
    return budget


class MLXTTSBackend:
    """MLX-based TTS backend using mlx-audio."""

    def __init__(self, model_size: str = "1.7B"):
        self.model = None
        self.model_size = model_size
        self._current_model_size = None
        # Guards the whole load-then-use sequence in generate()/create_voice_prompt()
        # so a concurrent request for a different model_size can't swap self.model
        # out from under an in-flight request between its load and its inference.
        self._op_lock = asyncio.Lock()

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    def _get_model_path(self, model_size: str) -> str:
        """
        Get the MLX model path.

        Args:
            model_size: Model size (1.7B or 0.6B)

        Returns:
            HuggingFace Hub model ID for MLX
        """
        mlx_model_map = {
            "1.7B": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
            "0.6B": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16",
        }

        if model_size not in mlx_model_map:
            raise ValueError(f"Unknown model size: {model_size}")

        hf_model_id = mlx_model_map[model_size]
        logger.info("Will download MLX model from HuggingFace Hub: %s", hf_model_id)

        return hf_model_id

    def _is_model_cached(self, model_size: str) -> bool:
        return is_model_cached(
            self._get_model_path(model_size),
            weight_extensions=(".safetensors", ".bin", ".npz"),
        )

    async def load_model_async(self, model_size: Optional[str] = None):
        """
        Lazy load the MLX TTS model.

        Args:
            model_size: Model size to load (1.7B or 0.6B)
        """
        if model_size is None:
            model_size = self.model_size

        # If already loaded with correct size, return
        if self.model is not None and self._current_model_size == model_size:
            return

        # Unload (if needed) and load as ONE callable on the MLX worker thread.
        # Doing this as two separate _run_on_mlx_thread calls would run the
        # unload on whichever thread issues the second call — usually still
        # correct, but a caller-side await gap between them would let another
        # coroutine slip a conflicting load in between. One callable removes
        # the gap.
        await _run_on_mlx_thread(self._reload_sync, model_size)

    # Alias for compatibility
    load_model = load_model_async

    def _reload_sync(self, model_size: str):
        """Unload a mismatched model and load the requested one, in one MLX-thread op."""
        if self.model is not None and self._current_model_size != model_size:
            self._unload_model_sync()
        self._load_model_sync(model_size)

    def _load_model_sync(self, model_size: str):
        """Synchronous model loading."""
        from ..services.accelerator import apply_mlx_device

        apply_mlx_device()
        model_path = self._get_model_path(model_size)
        model_name = f"qwen-tts-{model_size}"
        is_cached = self._is_model_cached(model_size)

        with model_load_progress(model_name, is_cached):
            from mlx_audio.tts import load

            logger.info("Loading MLX TTS model %s...", model_size)

            self.model = load(model_path)

        self._current_model_size = model_size
        self.model_size = model_size
        logger.info("MLX TTS model %s loaded successfully", model_size)

    def unload_model(self):
        """Unload the model to free memory.

        Runs inline on the calling thread rather than on the MLX worker:
        dropping the Python reference is thread-safe (MLX frees buffers
        through its global allocator, no stream needed), and routing it
        through the single worker would block the caller — usually the
        FastAPI event loop, via /models/unload — until any in-flight
        generation on that worker finishes. A generation still running bound
        the model to a local before it started, so it completes normally and
        the next generate() reloads via _reload_and_generate_sync.
        """
        self._unload_model_sync()

    def _unload_model_sync(self):
        if self.model is not None:
            del self.model
            self.model = None
            self._current_model_size = None
            empty_mlx_cache()
            logger.info("MLX TTS model unloaded")

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> Tuple[dict, bool]:
        """
        Create voice prompt from reference audio.

        MLX backend stores voice prompt as a dict with audio path and text.
        The actual voice prompt processing happens during generation.

        Args:
            audio_path: Path to reference audio file
            reference_text: Transcript of reference audio
            use_cache: Whether to use cached prompt if available

        Returns:
            Tuple of (voice_prompt_dict, was_cached)
        """
        async with self._op_lock:
            await self.load_model_async(None)

        # Check cache if enabled
        if use_cache:
            cache_key = get_cache_key(audio_path, reference_text)
            cached_prompt = get_cached_voice_prompt(cache_key)
            if cached_prompt is not None:
                # Return cached prompt (should be dict format)
                if isinstance(cached_prompt, dict):
                    # Validate that the cached audio file still exists
                    cached_audio_path = cached_prompt.get("ref_audio") or cached_prompt.get("ref_audio_path")
                    if cached_audio_path and Path(cached_audio_path).exists():
                        return cached_prompt, True
                    else:
                        # Cached file no longer exists, invalidate cache
                        logger.warning("Cached audio file not found: %s, regenerating prompt", cached_audio_path)

        # MLX voice prompt format - store audio path and text
        # The model will process this during generation
        voice_prompt_items = {
            "ref_audio": str(audio_path),
            "ref_text": reference_text,
        }

        # Cache if enabled
        if use_cache:
            cache_key = get_cache_key(audio_path, reference_text)
            cache_voice_prompt(cache_key, voice_prompt_items)

        return voice_prompt_items, False

    async def combine_voice_prompts(self, audio_paths, reference_texts):
        return await _combine_voice_prompts(audio_paths, reference_texts)

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: Optional[int] = None,
        instruct: Optional[str] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Generate audio from text using voice prompt.

        Args:
            text: Text to synthesize
            voice_prompt: Voice prompt dictionary with ref_audio and ref_text
            language: Language code (en or zh) - may not be fully supported by MLX
            seed: Random seed for reproducibility
            instruct: Natural language instruction (may not be supported by MLX)

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        logger.info("Generating audio for text: %s", text)

        def _generate_sync():
            """Run synchronous generation in thread pool."""
            # Bind the model once so an inline unload_model() from another
            # thread mid-generation cannot turn a later self.model read into
            # None (the fallback path below runs seconds into a request).
            model = self.model
            try:
                # MLX generate() returns a generator yielding GenerationResult objects
                audio_chunks = []
                sample_rate = 24000
                lang = LANGUAGE_CODE_TO_NAME.get(language, "auto")

                # Set seed if provided (MLX uses numpy random)
                if seed is not None:
                    import mlx.core as mx

                    np.random.seed(seed)
                    mx.random.seed(seed)

                # Extract voice prompt info
                ref_audio = voice_prompt.get("ref_audio") or voice_prompt.get("ref_audio_path")
                ref_text = voice_prompt.get("ref_text", "")

                # Validate that the audio file exists
                if ref_audio and not Path(ref_audio).exists():
                    logger.warning("Audio file not found: %s", ref_audio)
                    logger.warning("This may be due to a cached voice prompt referencing a deleted temp file.")
                    logger.warning("Regenerating without voice prompt.")
                    ref_audio = None

                # Inference runs with the process's default HF_HUB_OFFLINE
                # state. Forcing offline here (previously used to avoid lazy
                # mlx_audio lookups hanging when the network drops mid-inference,
                # issue #462) regressed online users because libraries make
                # legitimate metadata calls during generation.
                import inspect

                params = inspect.signature(model.generate).parameters
                gen_kwargs = {"lang_code": lang}
                max_tokens = _decode_budget(text, params)
                if max_tokens is not None:
                    gen_kwargs["max_tokens"] = max_tokens

                def _collect(results):
                    nonlocal sample_rate
                    for result in results:
                        audio_chunks.append(np.array(result.audio))
                        sample_rate = result.sample_rate
                        token_count = getattr(result, "token_count", None)
                        if max_tokens is not None and token_count is not None and token_count >= max_tokens:
                            logger.warning(
                                "Qwen decode hit its %d-token budget for %d chars; the model likely missed EOS",
                                max_tokens,
                                len(text),
                            )

                try:
                    if ref_audio:
                        if "ref_audio" in params:
                            # Generate with voice cloning
                            _collect(model.generate(text, ref_audio=ref_audio, ref_text=ref_text, **gen_kwargs))
                        else:
                            # Fallback: generate without voice cloning
                            _collect(model.generate(text, **gen_kwargs))
                    else:
                        # No voice prompt, generate normally
                        _collect(model.generate(text, **gen_kwargs))
                except Exception as e:
                    # If voice cloning fails, try without it
                    logger.warning("Voice cloning failed, generating without voice prompt: %s", e)
                    _collect(model.generate(text, **gen_kwargs))

                # Concatenate all chunks
                if audio_chunks:
                    audio = np.concatenate([np.asarray(chunk, dtype=np.float32) for chunk in audio_chunks])
                else:
                    # Fallback: empty audio
                    audio = np.array([], dtype=np.float32)

                return audio, sample_rate
            finally:
                # Drop the local binding here, inside the frame a propagating
                # traceback would keep alive, so the caller's drain can
                # actually return the model's buffers to MLX.
                del model

        def _reload_and_generate_sync():
            """Ensure the configured model is loaded, then generate — as ONE
            MLX-worker submission. Two separate submissions (load, then
            generate) leave a gap after the load future resolves and before
            the generate future is submitted; an unload_model() call from
            another thread could land in that gap and tear down the model
            this call is about to use. Folding both into one callable closes
            the gap: the executor's own FIFO ordering is the only guarantee
            this needs, and the reload check here is self-healing even if an
            unload happened to run just before this callable started.
            """
            if self.model is None or self._current_model_size != self.model_size:
                self._reload_sync(self.model_size)
            try:
                return _generate_sync()
            finally:
                # An unload_model() that landed while we were generating only
                # dropped the backend's reference; the model's buffers were
                # kept alive by _generate_sync's local, which that function
                # drops in its own finally (so a propagating traceback cannot
                # pin it), and have just been returned to MLX's pool. Drain it
                # now, or they stay resident until the next load/unload cycle.
                if self.model is None:
                    empty_mlx_cache()

        async with self._op_lock:
            audio, sample_rate = await _run_on_mlx_thread(_reload_and_generate_sync)

        return audio, sample_rate


class MLXSTTBackend:
    """MLX-based STT backend using mlx-audio Whisper."""

    def __init__(self, model_size: str = "base"):
        self.model = None
        self.model_size = model_size
        # See MLXTTSBackend._op_lock — same reason.
        self._op_lock = asyncio.Lock()

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    def _is_model_cached(self, model_size: str) -> bool:
        hf_repo = WHISPER_HF_REPOS.get(model_size, f"openai/whisper-{model_size}")
        return is_model_cached(hf_repo, weight_extensions=(".safetensors", ".bin", ".npz"))

    async def load_model_async(self, model_size: Optional[str] = None):
        """
        Lazy load the MLX Whisper model.

        Args:
            model_size: Model size (tiny, base, small, medium, large)
        """
        if model_size is None:
            model_size = self.model_size

        if self.model is not None and self.model_size == model_size:
            return

        # Run blocking load in thread pool
        await _run_on_mlx_thread(self._load_model_sync, model_size)

    # Alias for compatibility
    load_model = load_model_async

    def _load_model_sync(self, model_size: str):
        """Synchronous model loading."""
        from ..services.accelerator import apply_mlx_device

        apply_mlx_device()
        progress_model_name = f"whisper-{model_size}"
        is_cached = self._is_model_cached(model_size)

        with model_load_progress(progress_model_name, is_cached):
            from mlx_audio.stt import load

            model_name = WHISPER_HF_REPOS.get(model_size, f"openai/whisper-{model_size}")
            logger.info("Loading MLX Whisper model %s...", model_size)

            self.model = load(model_name)

        self.model_size = model_size
        logger.info("MLX Whisper model %s loaded successfully", model_size)

    def unload_model(self):
        """Unload the model to free memory (inline; see MLXTTSBackend.unload_model)."""
        self._unload_model_sync()

    def _unload_model_sync(self):
        if self.model is not None:
            del self.model
            self.model = None
            empty_mlx_cache()
            logger.info("MLX Whisper model unloaded")

    async def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        model_size: Optional[str] = None,
    ) -> str:
        """
        Transcribe audio to text.

        Args:
            audio_path: Path to audio file
            language: Optional language hint
            model_size: Optional model size override

        Returns:
            Transcribed text
        """
        resolved_size = model_size if model_size is not None else self.model_size

        def _transcribe_sync():
            """Run synchronous transcription in thread pool."""
            # MLX Whisper transcription using generate method
            # The generate method accepts audio path directly
            model = self.model
            try:
                # Feeding the previous window's text back in makes Whisper loop on the
                # short, silence-padded final window of long audio.
                decode_options = {"condition_on_previous_text": False}
                if language:
                    decode_options["language"] = whisper_language(language)

                # Inference runs with the process's default HF_HUB_OFFLINE
                # state — see the comment in MLXTTSBackend.generate for the
                # regression this revert fixes (issue #462).
                result = model.generate(str(audio_path), **decode_options)

                # Extract text from result
                if isinstance(result, str):
                    return result.strip()
                elif isinstance(result, dict):
                    return result.get("text", "").strip()
                elif hasattr(result, "text"):
                    return result.text.strip()
                else:
                    return str(result).strip()
            finally:
                # Drop the local binding here, inside the frame a propagating
                # traceback would keep alive, so the caller's drain can
                # actually return the model's buffers to MLX.
                del model

        def _reload_and_transcribe_sync():
            """Ensure the requested model is loaded, then transcribe — as ONE
            MLX-worker submission. See MLXTTSBackend._reload_and_generate_sync
            for why this needs to be a single callable rather than a separate
            load-then-transcribe pair.
            """
            if self.model is None or self.model_size != resolved_size:
                self._load_model_sync(resolved_size)
            try:
                return _transcribe_sync()
            finally:
                # See MLXTTSBackend._reload_and_generate_sync: drain the pool
                # if an unload landed mid-transcription.
                if self.model is None:
                    empty_mlx_cache()

        async with self._op_lock:
            return await _run_on_mlx_thread(_reload_and_transcribe_sync)

    async def transcribe_timed(
        self,
        audio_path: str,
        language: Optional[str] = None,
        model_size: Optional[str] = None,
        word_timestamps: bool = False,
    ) -> TimedTranscript:
        """Transcribe with segment times, and word times when ``word_timestamps`` is set.

        mlx_audio's Whisper always returns timed segments. Its word timing reads
        ``model.alignment_heads``, but 0.4.1 only stores ``_alignment_heads``, so
        word timestamps raise AttributeError on every checkpoint (turbo included).
        We alias the attribute before asking for words, and fall back to segment
        times if word alignment still fails.
        """
        resolved_size = model_size if model_size is not None else self.model_size

        def _generate(model, words: bool):
            # Feeding the previous window's text back in makes Whisper loop on the
            # short, silence-padded final window of long audio.
            decode_options = {"condition_on_previous_text": False}
            if language:
                decode_options["language"] = whisper_language(language)
            if words:
                decode_options["word_timestamps"] = True
            return model.generate(str(audio_path), **decode_options)

        def _transcribe_sync() -> TimedTranscript:
            model = self.model
            try:
                want_words = word_timestamps and _ensure_alignment_heads(model)
                try:
                    result = _generate(model, want_words)
                except AttributeError as exc:
                    if not want_words:
                        raise
                    logger.warning("MLX Whisper word alignment failed (%s); returning segment times only", exc)
                    result = _generate(model, False)
                return _timed_from_mlx_result(result, language, _audio_duration(audio_path))
            finally:
                del model

        def _reload_and_transcribe_sync():
            if self.model is None or self.model_size != resolved_size:
                self._load_model_sync(resolved_size)
            try:
                return _transcribe_sync()
            finally:
                if self.model is None:
                    empty_mlx_cache()

        async with self._op_lock:
            return await _run_on_mlx_thread(_reload_and_transcribe_sync)


def _ensure_alignment_heads(model) -> bool:
    """Make ``model.alignment_heads`` readable for mlx_audio's word timing."""
    if getattr(model, "alignment_heads", None) is not None:
        return True
    heads = getattr(model, "_alignment_heads", None)
    if heads is None:
        return False
    try:
        model.alignment_heads = heads
    except AttributeError:
        return False
    return True


def _audio_duration(audio_path: str) -> Optional[float]:
    try:
        import soundfile as sf

        return float(sf.info(str(audio_path)).duration)
    except Exception:
        return None


def _timed_from_mlx_result(result, language: Optional[str], duration: Optional[float]) -> TimedTranscript:
    if isinstance(result, str):
        text, segments, detected = result, [], None
    elif isinstance(result, dict):
        text, segments, detected = result.get("text", ""), result.get("segments") or [], result.get("language")
    else:
        text = getattr(result, "text", "") or ""
        segments = getattr(result, "segments", None) or []
        detected = getattr(result, "language", None)
    text = str(text).strip()
    raw_segments = [dict(seg) for seg in segments if isinstance(seg, dict)]
    if not raw_segments and text:
        raw_segments = [{"start": 0.0, "end": duration or 0.0, "text": text}]
    return TimedTranscript(
        text=text,
        segments=normalize_segments(raw_segments, duration),
        language=language or detected,
        duration=round(duration, 3) if duration is not None else None,
    )
