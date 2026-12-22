"""
PyTorch backend implementation for TTS and STT.
"""

from typing import Optional, List, Tuple
import asyncio
import logging
import torch
import numpy as np

logger = logging.getLogger(__name__)

WHISPER_SAMPLE_RATE = 16000
# Whisper encodes one 30s window per pass; longer audio needs sequential long-form decoding.
WHISPER_WINDOW_SAMPLES = 30 * WHISPER_SAMPLE_RATE

from . import TTSBackend, STTBackend, LANGUAGE_CODE_TO_NAME, WHISPER_HF_REPOS
from .base import (
    is_model_cached,
    get_torch_device,
    empty_device_cache,
    manual_seed,
    combine_voice_prompts as _combine_voice_prompts,
    model_load_progress,
)
from ..utils.cache import get_cache_key, get_cached_voice_prompt, cache_voice_prompt
from ..utils.audio import load_audio
from ..utils.transcript import TimedTranscript, normalize_segments, whisper_language


class PyTorchTTSBackend:
    """PyTorch-based TTS backend using Qwen3-TTS."""

    def __init__(self, model_size: str = "1.7B"):
        self.model = None
        self.model_size = model_size
        self.device = self._get_device()
        self._current_model_size = None

    def _get_device(self) -> str:
        """Get the best available device."""
        return get_torch_device(allow_xpu=True, allow_directml=True)

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    def _get_model_path(self, model_size: str) -> str:
        """
        Get the HuggingFace Hub model ID.

        Args:
            model_size: Model size (1.7B or 0.6B)

        Returns:
            HuggingFace Hub model ID
        """
        hf_model_map = {
            "1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "0.6B": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        }

        if model_size not in hf_model_map:
            raise ValueError(f"Unknown model size: {model_size}")

        return hf_model_map[model_size]

    def _is_model_cached(self, model_size: str) -> bool:
        return is_model_cached(self._get_model_path(model_size))

    async def load_model_async(self, model_size: Optional[str] = None):
        """
        Lazy load the TTS model with automatic downloading from HuggingFace Hub.

        Args:
            model_size: Model size to load (1.7B or 0.6B)
        """
        if model_size is None:
            model_size = self.model_size

        # If already loaded with correct size, return
        if self.model is not None and self._current_model_size == model_size:
            return

        # Unload existing model if different size requested
        if self.model is not None and self._current_model_size != model_size:
            self.unload_model()

        # Run blocking load in thread pool
        await asyncio.to_thread(self._load_model_sync, model_size)

    # Alias for compatibility
    load_model = load_model_async

    def _load_model_sync(self, model_size: str):
        """Synchronous model loading."""
        model_name = f"qwen-tts-{model_size}"
        is_cached = self._is_model_cached(model_size)
        # Re-resolve per load: the GPU self-test or device preference may have changed.
        self.device = self._get_device()

        with model_load_progress(model_name, is_cached):
            from qwen_tts import Qwen3TTSModel

            model_path = self._get_model_path(model_size)
            logger.info("Loading TTS model %s on %s...", model_size, self.device)

            # Route both HF Hub and Transformers through a single cache root.
            # On Windows local setups, model assets can otherwise split between
            # .hf-cache/hub and .hf-cache/transformers, causing speech_tokenizer
            # and preprocessor_config.json to fail to resolve during load.
            from huggingface_hub import constants as hf_constants
            tts_cache_dir = hf_constants.HF_HUB_CACHE

            if self.device == "cpu":
                self.model = Qwen3TTSModel.from_pretrained(
                    model_path,
                    cache_dir=tts_cache_dir,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=False,
                )
            else:
                self.model = Qwen3TTSModel.from_pretrained(
                    model_path,
                    cache_dir=tts_cache_dir,
                    device_map=self.device,
                    torch_dtype=torch.bfloat16,
                )

        self._current_model_size = model_size
        self.model_size = model_size
        logger.info("TTS model %s loaded successfully", model_size)

    def unload_model(self):
        """Unload the model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
            self._current_model_size = None

            empty_device_cache(self.device)

            logger.info("TTS model unloaded")

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> Tuple[dict, bool]:
        """
        Create voice prompt from reference audio.

        Args:
            audio_path: Path to reference audio file
            reference_text: Transcript of reference audio
            use_cache: Whether to use cached prompt if available

        Returns:
            Tuple of (voice_prompt_dict, was_cached)
        """
        await self.load_model_async(None)

        # Check cache if enabled
        if use_cache:
            cache_key = get_cache_key(audio_path, reference_text)
            cached_prompt = get_cached_voice_prompt(cache_key)
            if cached_prompt is not None:
                # Cache stores as torch.Tensor but actual prompt is dict
                # Convert if needed
                if isinstance(cached_prompt, dict):
                    # For PyTorch backend, the dict should contain tensors, not file paths
                    # So we can safely return it
                    return cached_prompt, True
                elif isinstance(cached_prompt, torch.Tensor):
                    # Legacy cache format - convert to dict
                    # This shouldn't happen in practice, but handle it
                    return {"prompt": cached_prompt}, True

        def _create_prompt_sync():
            """Run synchronous voice prompt creation in thread pool."""
            # Inference runs with the process's default HF_HUB_OFFLINE
            # state. Forcing offline here (issue #462) regressed online
            # users whose libraries issue legitimate metadata lookups
            # during voice-prompt creation.
            return self.model.create_voice_clone_prompt(
                ref_audio=str(audio_path),
                ref_text=reference_text,
                x_vector_only_mode=False,
            )

        # Run blocking operation in thread pool
        voice_prompt_items = await asyncio.to_thread(_create_prompt_sync)

        # Cache if enabled
        if use_cache:
            cache_key = get_cache_key(audio_path, reference_text)
            cache_voice_prompt(cache_key, voice_prompt_items)

        return voice_prompt_items, False

    async def combine_voice_prompts(
        self,
        audio_paths: List[str],
        reference_texts: List[str],
    ) -> Tuple[np.ndarray, str]:
        return await _combine_voice_prompts(audio_paths, reference_texts)

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: Optional[int] = None,
        instruct: Optional[str] = None,
        on_token_progress=None,
    ) -> Tuple[np.ndarray, int]:
        """
        Generate audio from text using voice prompt.

        Args:
            text: Text to synthesize
            voice_prompt: Voice prompt dictionary from create_voice_prompt
            language: Language code (en or zh)
            seed: Random seed for reproducibility
            instruct: Natural language instruction for speech delivery control
            on_token_progress: Optional callback invoked with live generated codec token count

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        # Load model
        await self.load_model_async(None)

        def _generate_sync():
            """Run synchronous generation in thread pool."""
            import time as _time

            # Set seed if provided
            if seed is not None:
                manual_seed(seed, self.device)

            hook_handle = None
            if on_token_progress is not None:
                talker = getattr(getattr(self.model, "model", None), "talker", None)
                if talker is not None and hasattr(talker, "register_forward_hook"):
                    state = {"tokens": 0, "last_ts": 0.0}

                    def _talker_hook(_module, _args, kwargs_or_out):
                        # Count each autoregressive decode step (skip initial prefill batch if needed).
                        state["tokens"] += 1
                        now = _time.monotonic()
                        if now - state["last_ts"] >= 0.25 or state["tokens"] == 1:
                            state["last_ts"] = now
                            try:
                                on_token_progress(state["tokens"])
                            except Exception:
                                pass

                    try:
                        hook_handle = talker.register_forward_hook(_talker_hook)
                    except Exception:
                        hook_handle = None

            try:
                # See _create_prompt_sync comment — inference runs with the
                # process's default HF_HUB_OFFLINE state (issue #462).
                with torch.inference_mode():
                    wavs, sample_rate = self.model.generate_voice_clone(
                        text=text,
                        voice_clone_prompt=voice_prompt,
                        language=LANGUAGE_CODE_TO_NAME.get(language, "auto"),
                        instruct=instruct,
                    )
                return wavs[0], sample_rate
            finally:
                if hook_handle is not None:
                    hook_handle.remove()

        # Run blocking inference in thread pool to avoid blocking event loop
        audio, sample_rate = await asyncio.to_thread(_generate_sync)

        return audio, sample_rate


class PyTorchSTTBackend:
    """PyTorch-based STT backend using Whisper."""

    def __init__(self, model_size: str = "base"):
        self.model = None
        self.processor = None
        self.model_size = model_size
        self.device = self._get_device()

    def _get_device(self) -> str:
        """Get the best available device."""
        return get_torch_device(allow_xpu=True, allow_directml=True)

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    def _is_model_cached(self, model_size: str) -> bool:
        hf_repo = WHISPER_HF_REPOS.get(model_size, f"openai/whisper-{model_size}")
        return is_model_cached(hf_repo)

    async def load_model_async(self, model_size: Optional[str] = None):
        """
        Lazy load the Whisper model.

        Args:
            model_size: Model size (tiny, base, small, medium, large)
        """
        if model_size is None:
            model_size = self.model_size

        if self.model is not None and self.model_size == model_size:
            return

        await asyncio.to_thread(self._load_model_sync, model_size)

    # Alias for compatibility
    load_model = load_model_async

    def _load_model_sync(self, model_size: str):
        """Synchronous model loading."""
        progress_model_name = f"whisper-{model_size}"
        is_cached = self._is_model_cached(model_size)
        # Re-resolve per load: the GPU self-test or device preference may have changed.
        self.device = self._get_device()

        with model_load_progress(progress_model_name, is_cached):
            from transformers import WhisperProcessor, WhisperForConditionalGeneration

            model_name = WHISPER_HF_REPOS.get(model_size, f"openai/whisper-{model_size}")
            logger.info("Loading Whisper model %s on %s...", model_size, self.device)

            self.processor = WhisperProcessor.from_pretrained(model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(model_name)

        self.model.to(self.device)
        self.model_size = model_size
        logger.info("Whisper model %s loaded successfully", model_size)

    def unload_model(self):
        """Unload the model to free memory."""
        if self.model is not None:
            del self.model
            del self.processor
            self.model = None
            self.processor = None

            empty_device_cache(self.device)

            logger.info("Whisper model unloaded")

    def _prepare_inputs(self, audio_path: str, language: Optional[str]):
        """Load audio and build Whisper's features and generate() kwargs.

        Returns ``(input_features, generate_kwargs, duration_seconds, is_long_form)``.
        """
        audio, _sr = load_audio(audio_path, sample_rate=WHISPER_SAMPLE_RATE)

        # Inference runs with the process's default HF_HUB_OFFLINE
        # state — forcing offline here (issue #462) broke online users
        # whose `get_decoder_prompt_ids` / tokenizer calls issue
        # legitimate metadata lookups.
        # Process audio.
        # truncation=False + padding="longest" + return_attention_mask=True
        # are required for long-form transcription. Without them the
        # feature extractor silently truncates to 30s (Whisper's native
        # window) and audio past that point is dropped.
        #
        # Only use them for audio longer than one 30s window. For shorter
        # clips the default pad-to-30s path is needed: with
        # padding="longest" the encoder rejects the shorter mel input
        # ("expects the mel input features to be of length 3000") when
        # generate() runs language detection, i.e. whenever no language
        # is forced.
        is_long_form = len(audio) > WHISPER_WINDOW_SAMPLES
        processor_kwargs = (
            {"truncation": False, "padding": "longest", "return_attention_mask": True}
            if is_long_form
            else {}
        )
        inputs = self.processor(
            audio,
            sampling_rate=WHISPER_SAMPLE_RATE,
            return_tensors="pt",
            **processor_kwargs,
        )
        inputs = inputs.to(self.device)

        # Generate transcription.
        # If language is provided, force it; otherwise let Whisper
        # auto-detect. Pass language/task directly to generate() instead
        # of building forced_decoder_ids — get_decoder_prompt_ids defaults
        # to no_timestamps=True, which injects <|notimestamps|> and
        # disables the timestamp tokens that return_timestamps=True (and
        # therefore long-form decoding) depend on.
        generate_kwargs = {}
        language = whisper_language(language)
        if language:
            generate_kwargs["language"] = language
            generate_kwargs["task"] = "transcribe"
        if is_long_form:
            generate_kwargs["attention_mask"] = inputs["attention_mask"]
            generate_kwargs["return_timestamps"] = True
            # Feeding the previous window's text back in makes Whisper loop on the
            # short, silence-padded final window of long audio. Only long-form
            # generation reads it; short-form warns that it is ignored.
            generate_kwargs["condition_on_prev_tokens"] = False

        return inputs["input_features"], generate_kwargs, len(audio) / WHISPER_SAMPLE_RATE, is_long_form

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
        await self.load_model_async(model_size)

        def _transcribe_sync():
            """Run synchronous transcription in thread pool."""
            input_features, generate_kwargs, _duration, _long = self._prepare_inputs(audio_path, language)

            with torch.no_grad():
                predicted_ids = self.model.generate(input_features, **generate_kwargs)

            # Decode
            transcription = self.processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True,
            )[0]

            return transcription.strip()

        # Run blocking transcription in thread pool
        return await asyncio.to_thread(_transcribe_sync)

    async def transcribe_timed(
        self,
        audio_path: str,
        language: Optional[str] = None,
        model_size: Optional[str] = None,
        word_timestamps: bool = False,
    ) -> TimedTranscript:
        """Transcribe with segment times, and word times when ``word_timestamps`` is set.

        Segment times come from Whisper's timestamp tokens. Word times come from
        cross-attention alignment (``return_token_timestamps``), which needs the
        checkpoint's ``alignment_heads``; every OpenAI Whisper repo ships them.
        """
        await self.load_model_async(model_size)

        def _transcribe_sync() -> TimedTranscript:
            input_features, generate_kwargs, duration, _is_long_form = self._prepare_inputs(audio_path, language)
            generate_kwargs["return_timestamps"] = True
            generate_kwargs["return_segments"] = True
            want_words = word_timestamps and getattr(self.model.generation_config, "alignment_heads", None) is not None
            if word_timestamps and not want_words:
                logger.warning("Whisper %s has no alignment heads; returning segment times only", self.model_size)
            if want_words:
                generate_kwargs["return_token_timestamps"] = True

            with torch.no_grad():
                output = self.model.generate(input_features, **generate_kwargs)

            tokenizer = self.processor.tokenizer
            sequences = output["sequences"]
            text = self.processor.batch_decode(sequences, skip_special_tokens=True)[0].strip()
            segments = output["segments"][0]
            detected = language
            if not detected:
                # Each segment keeps the window's full decode, prompt included, so the
                # <|xx|> token Whisper picked during language detection is in there.
                prompts = [seg.get("result") for seg in segments[:1]] + [sequences[0]]
                for prompt in prompts:
                    if isinstance(prompt, torch.Tensor):
                        detected = _language_from_tokens(tokenizer, prompt.tolist())
                        if detected:
                            break
            if not detected:
                # Long-form segments drop the prompt, so ask the model directly
                # (one encoder pass over the first window).
                try:
                    with torch.no_grad():
                        lang_ids = self.model.detect_language(input_features[:, :, :3000])
                    detected = _language_from_tokens(tokenizer, [int(lang_ids.flatten()[0])])
                except Exception as exc:
                    logger.debug("Whisper language detection failed: %s", exc)
            language_name = _whisper_language_name(whisper_language(detected)) if detected else None

            raw_segments = []
            for segment in segments:
                tokens = [int(t) for t in segment["tokens"].tolist()]
                text_tokens = [t for t in tokens if t < tokenizer.eos_token_id]
                raw = {
                    "start": float(segment["start"]),
                    "end": float(segment["end"]),
                    "text": tokenizer.decode(text_tokens, skip_special_tokens=True),
                }
                if want_words and segment.get("token_timestamps") is not None:
                    raw["words"] = _words_from_tokens(
                        tokenizer,
                        tokens,
                        [float(t) for t in segment["token_timestamps"].tolist()],
                        float(segment["start"]),
                        float(segment["end"]),
                        language_name,
                    )
                raw_segments.append(raw)

            if not raw_segments and text:
                raw_segments = [{"start": 0.0, "end": duration, "text": text}]

            return TimedTranscript(
                text=text,
                segments=normalize_segments(raw_segments, duration),
                language=detected,
                duration=round(duration, 3),
            )

        return await asyncio.to_thread(_transcribe_sync)


def _whisper_language_name(code: str) -> Optional[str]:
    try:
        from transformers.models.whisper.tokenization_whisper import LANGUAGES
    except ImportError:
        return None
    return LANGUAGES.get(code)


def _language_from_tokens(tokenizer, token_ids: List[int]) -> Optional[str]:
    """The ``<|xx|>`` language token Whisper wrote in its prompt, as an ISO code."""
    for token in tokenizer.convert_ids_to_tokens(token_ids[:4]):
        if token and token.startswith("<|") and token.endswith("|>"):
            code = token[2:-2]
            if _whisper_language_name(code):
                return code
    return None


def _words_from_tokens(
    tokenizer,
    tokens: List[int],
    token_times: List[float],
    segment_start: float,
    segment_end: float,
    language_name: Optional[str],
) -> List[dict]:
    """Group a segment's tokens into words and time each word.

    ``token_times[i]`` is when token ``i`` ends (transformers' cross-attention
    alignment puts each token at the frame where the next one begins), so a
    word starts where the token before its first one ends (the segment start
    for the segment's first token) and ends with its last token. Grouping
    uses transformers' own word splitter, which splits CJK and Thai on unicode
    boundaries and everything else on spaces, and attaches punctuation.
    """
    from transformers.models.whisper.tokenization_whisper import _combine_tokens_into_words

    text_positions = [i for i, t in enumerate(tokens) if t < tokenizer.eos_token_id]
    if not text_positions:
        return []
    text_tokens = [tokens[i] for i in text_positions]
    words, _word_tokens, token_indices = _combine_tokens_into_words(tokenizer, text_tokens, language_name)

    timed = []
    for word, indices in zip(words, token_indices, strict=False):
        if not word.strip() or not indices:
            continue
        first = text_positions[indices[0]]
        last = text_positions[indices[-1]]
        start = token_times[first - 1] if 0 < first <= len(token_times) else segment_start
        end = token_times[last] if last < len(token_times) else segment_end
        timed.append({"word": word, "start": start, "end": max(end, start)})
    return timed
