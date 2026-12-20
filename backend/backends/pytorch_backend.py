"""
PyTorch backend implementation for TTS and STT.
"""

from typing import Any, Optional, List, Tuple
import asyncio
import logging
import math
import os
import re
import threading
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

# Sampling kwargs forwarded to ``Qwen3TTSModel.generate_voice_clone``. Upstream
# (qwen_tts/inference/qwen3_tts_model.py, ``_merge_generate_kwargs``) takes each of
# these by name and lets a non-None value override the model's generation_config
# (defaults: do_sample/subtalker_dosample True, top_k 50, top_p 1.0, temperature 0.9,
# repetition_penalty 1.05, max_new_tokens 8192 in the 12Hz Base config). Each value
# is coerced to the type upstream expects.
QWEN_GEN_KWARG_TYPES: dict[str, type] = {
    "max_new_tokens": int,
    "temperature": float,
    "top_p": float,
    "top_k": int,
    "repetition_penalty": float,
    "subtalker_temperature": float,
    "subtalker_top_p": float,
    "subtalker_top_k": int,
    "subtalker_dosample": bool,
    "do_sample": bool,
}

# Disk layout of a cached Qwen voice-clone prompt. Plain dicts/lists/tensors/primitives
# only, so it reads back with ``torch.load(weights_only=True)``. Bump the version if
# the layout changes; stale entries are then treated as a cache miss.
_VOICE_PROMPT_FORMAT_VERSION = 1
_VOICE_PROMPT_ITEM_FIELDS = ("ref_code", "ref_spk_embedding", "x_vector_only_mode", "icl_mode", "ref_text")

# Set to "1" to turn cudnn.benchmark on. Off by default: TTS decodes a different length
# for every clip, so autotuning re-runs on each new shape (measured on an RTX 5060:
# ~7 s of extra wall time per long-form chunk, halving throughput).
CUDNN_BENCHMARK_ENV_VAR = "VOICEBOX_CUDNN_BENCHMARK"

# CUDA-graph accelerated Qwen3-TTS (faster-qwen3-tts). On by default when the package
# is importable and the device is CUDA; set to "0" to force the stock qwen_tts path.
# Measured on an RTX 5060 (1.7B, bf16, ICL prompt): stock 0.6x realtime, fast 2.25x.
FAST_QWEN_ENV_VAR = "VOICEBOX_FAST_QWEN"
# Static KV-cache length for the CUDA graphs: reference codes + prompt text + new
# tokens must fit. Requests that would not fit fall back to the stock path.
FAST_QWEN_MAX_SEQ_ENV_VAR = "VOICEBOX_FAST_QWEN_MAX_SEQ"
_FAST_QWEN_DEFAULT_MAX_SEQ = 2048
# Default new-token cap on the fast path when the caller passes none (stock uses the
# model's generation_config, 8192, which can never fit the static cache).
_FAST_QWEN_DEFAULT_MAX_NEW_TOKENS = 1024
# Sampling keys the fast path understands (subtalker_* are fixed inside its graphs).
_FAST_QWEN_KWARGS = ("max_new_tokens", "temperature", "top_k", "top_p", "do_sample", "repetition_penalty")
# Trailing silence appended to the reference before encoding it on the fast path, so the
# ICL prompt ends on silence instead of the reference's last phoneme (no bleed into chunk starts).
_FAST_QWEN_REF_SILENCE_SECS = 0.5


def _fast_qwen_enabled() -> bool:
    return os.environ.get(FAST_QWEN_ENV_VAR, "1").strip() != "0"


def _fast_qwen_max_seq() -> int:
    raw = os.environ.get(FAST_QWEN_MAX_SEQ_ENV_VAR, "").strip()
    try:
        return max(512, int(raw)) if raw else _FAST_QWEN_DEFAULT_MAX_SEQ
    except ValueError:
        return _FAST_QWEN_DEFAULT_MAX_SEQ


def estimate_fast_qwen_prefill(ref_code_len: int, ref_text: str, text: str) -> int:
    """Conservative upper bound on the prefill length of a fast-path ICL request.

    English BPE averages ~4 chars/token; dividing by 2.5 over-estimates on purpose,
    plus a fixed allowance for the chat-template / role / codec control tokens.
    """
    return ref_code_len + (len(ref_text or "") + len(text or "")) * 2 // 5 + 48


def filter_qwen_gen_kwargs(gen_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only the sampling kwargs Qwen3-TTS understands.

    Args:
        gen_kwargs: Caller-supplied generation settings, or None.

    Returns:
        A new dict holding the whitelisted keys with non-None values, each
        coerced to the type upstream expects. Unknown keys are dropped.
    """
    if not gen_kwargs:
        return {}

    filtered: dict[str, Any] = {}
    for key, value in gen_kwargs.items():
        if value is None:
            continue
        cast = QWEN_GEN_KWARG_TYPES.get(key)
        if cast is None:
            logger.debug("Ignoring unsupported Qwen generation kwarg %r", key)
            continue
        filtered[key] = cast(value)
    return filtered


def merge_batch_gen_kwargs(
    gen_kwargs: dict[str, Any] | list[dict[str, Any] | None] | tuple | None,
) -> dict[str, Any]:
    """Resolve the generation kwargs for one batched call.

    A batch runs as one ``generate`` call, so it can only carry one set of
    sampling settings. A single dict applies to every item. A per-item list
    takes its sampling settings from the first item and uses the largest
    ``max_new_tokens`` of all items (no cap if any item has none).

    Args:
        gen_kwargs: None, one dict for the whole batch, or one dict per item.

    Returns:
        The filtered kwargs to pass to ``generate_voice_clone``.
    """
    if gen_kwargs is None:
        return {}
    if isinstance(gen_kwargs, dict):
        return filter_qwen_gen_kwargs(gen_kwargs)

    per_item = [filter_qwen_gen_kwargs(item) for item in gen_kwargs]
    if not per_item:
        return {}

    merged = {key: value for key, value in per_item[0].items() if key != "max_new_tokens"}
    caps = [item.get("max_new_tokens") for item in per_item]
    if all(cap is not None for cap in caps):
        merged["max_new_tokens"] = max(caps)
    return merged


def _voice_clone_prompt_item_cls() -> type:
    """Return qwen_tts' ``VoiceClonePromptItem`` dataclass (lazy: heavy import)."""
    try:
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
    except ImportError:
        from qwen_tts import VoiceClonePromptItem
    return VoiceClonePromptItem


def _is_voice_clone_prompt_items(value: Any) -> bool:
    """True if ``value`` is the non-empty item list ``create_voice_clone_prompt`` returns."""
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(hasattr(item, "ref_spk_embedding") and hasattr(item, "icl_mode") for item in value)
    )


def serialize_voice_clone_prompt(items: list[Any]) -> dict[str, Any] | None:
    """Convert ``VoiceClonePromptItem``s into a ``weights_only``-safe dict.

    Tensors are detached and copied to CPU; everything else must be a
    primitive or None.

    Args:
        items: The list returned by ``Qwen3TTSModel.create_voice_clone_prompt``.

    Returns:
        ``{"format_version": int, "items": [dict, ...]}``, or None when an item
        does not have the expected fields (the prompt is then kept in memory only).
    """
    serialized = []
    for item in items:
        entry: dict[str, Any] = {}
        for name in _VOICE_PROMPT_ITEM_FIELDS:
            if not hasattr(item, name):
                return None
            value = getattr(item, name)
            if isinstance(value, torch.Tensor):
                # clone() so a view never drags its whole parent storage to disk.
                value = value.detach().cpu().clone()
            elif value is not None and not isinstance(value, (bool, int, float, str)):
                return None
            entry[name] = value
        serialized.append(entry)
    return {"format_version": _VOICE_PROMPT_FORMAT_VERSION, "items": serialized}


def deserialize_voice_clone_prompt(
    payload: Any,
    item_cls: type,
    device: Any = None,
) -> list[Any] | None:
    """Rebuild ``VoiceClonePromptItem``s from :func:`serialize_voice_clone_prompt` output.

    Args:
        payload: The object read back from the disk cache.
        item_cls: The ``VoiceClonePromptItem`` class to instantiate.
        device: Device to move the tensors to, or None to leave them where they are.

    Returns:
        The rebuilt item list, or None if the payload is not a current-format prompt.
    """
    if not isinstance(payload, dict) or payload.get("format_version") != _VOICE_PROMPT_FORMAT_VERSION:
        return None
    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        return None

    items = []
    for entry in raw_items:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("ref_spk_embedding"), torch.Tensor)
            or not isinstance(entry.get("icl_mode"), bool)
            or not isinstance(entry.get("x_vector_only_mode"), bool)
        ):
            return None
        fields = {}
        for name in _VOICE_PROMPT_ITEM_FIELDS:
            value = entry.get(name)
            if isinstance(value, torch.Tensor) and device is not None:
                value = value.to(device)
            fields[name] = value
        items.append(item_cls(**fields))
    return items


def _enable_cuda_perf_flags() -> None:
    """Turn on TF32 matmul/conv and cuDNN autotuning for CUDA inference."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # On ROCm builds cudnn.benchmark drives MIOpen's exhaustive find mode, which
    # can stall each new input shape for a long time, so leave it alone there.
    if getattr(torch.version, "hip", None):
        return
    if os.environ.get(CUDNN_BENCHMARK_ENV_VAR, "0").strip() == "1":
        torch.backends.cudnn.benchmark = True


class PyTorchTTSBackend:
    """PyTorch-based TTS backend using Qwen3-TTS."""

    # generate() takes gen_kwargs (sampling settings, max_new_tokens).
    supports_gen_kwargs = True
    # generate_batch() runs several texts through one generate_voice_clone call
    # (upstream accepts list inputs and left-pads the batch).
    supports_batch = True

    def __init__(self, model_size: str = "1.7B"):
        self.model = None
        self.model_size = model_size
        self.device = self._get_device()
        self._current_model_size = None
        # FasterQwen3TTS wrapper when the CUDA-graph path is active (self.model is then
        # its inner Qwen3TTSModel, so prompt creation and the stock path keep working).
        self._fast = None
        # CUDA graphs share static buffers: never run two fast generations at once
        # (/generate/stream bypasses the serial queue).
        self._fast_lock = threading.Lock()

    @property
    def fast_path_active(self) -> bool:
        """True when generation runs through the CUDA-graph (faster-qwen3-tts) engine."""
        return self._fast is not None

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
                load_kwargs = {
                    "cache_dir": tts_cache_dir,
                    "device_map": self.device,
                    "torch_dtype": torch.bfloat16,
                }
                if self.device == "cuda":
                    _enable_cuda_perf_flags()
                    self._fast = self._try_load_fast_qwen(model_path, tts_cache_dir)
                    if self._fast is not None:
                        self.model = self._fast.model
                    else:
                        self.model = self._from_pretrained_sdpa(Qwen3TTSModel, model_path, load_kwargs)
                else:
                    self.model = Qwen3TTSModel.from_pretrained(model_path, **load_kwargs)

        self._current_model_size = model_size
        self.model_size = model_size
        logger.info("TTS model %s loaded successfully", model_size)

    def _try_load_fast_qwen(self, model_path: str, cache_dir: str) -> Any:
        """Load the CUDA-graph engine, or return None to use the stock path.

        Any failure (package missing, incompatible transformers, capture error) is
        logged and swallowed: the stock Qwen3TTSModel is always a valid fallback.
        """
        if not _fast_qwen_enabled():
            logger.info("Fast Qwen path disabled via %s=0", FAST_QWEN_ENV_VAR)
            return None
        try:
            from faster_qwen3_tts import FasterQwen3TTS
        except Exception as e:  # ImportError, or a transitive import failure
            logger.info("faster-qwen3-tts not available (%s); using stock Qwen3-TTS", e)
            return None
        fast = None
        try:
            fast = FasterQwen3TTS.from_pretrained(
                model_path,
                device="cuda",
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                max_seq_len=_fast_qwen_max_seq(),
                cache_dir=cache_dir,
            )
            # Capture the graphs now (a few seconds) rather than inside the first request.
            fast.warmup(prefill_len=100)
        except Exception as e:
            logger.warning("Fast Qwen path failed to initialise (%s); falling back to stock Qwen3-TTS", e)
            fast = None
            empty_device_cache(self.device)
            return None
        logger.info("Fast Qwen path active (CUDA graphs, max_seq_len=%d)", fast.max_seq_len)
        return fast

    def _from_pretrained_sdpa(self, model_cls: Any, model_path: str, load_kwargs: dict[str, Any]) -> Any:
        """Load with ``attn_implementation="sdpa"``, falling back to the loader default.

        Qwen3-TTS declares SDPA support and transformers already defaults to it,
        so this mostly pins the choice; a loader that rejects the kwarg gets the
        previous call unchanged. Only attention-related errors fall back; anything
        else is re-raised rather than repeated after a second full load.
        """
        try:
            return model_cls.from_pretrained(model_path, attn_implementation="sdpa", **load_kwargs)
        except (TypeError, ValueError) as e:
            error = str(e)
            if not any(marker in error.lower() for marker in ("attn", "sdpa", "scaled_dot_product")):
                raise
        # Retry outside the except block: the live exception's traceback would
        # otherwise pin the failed attempt's frames (and any weights they already
        # loaded onto the device), defeating the cache flush below.
        logger.warning("Loading TTS model with attn_implementation='sdpa' failed (%s); retrying with default", error)
        empty_device_cache(self.device)
        return model_cls.from_pretrained(model_path, **load_kwargs)

    def unload_model(self):
        """Unload the model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
            self._fast = None
            self._current_model_size = None

            empty_device_cache(self.device)

            logger.info("TTS model unloaded")

    def _voice_prompt_cache_key(self, audio_path: str, reference_text: str) -> str:
        """Cache key for a voice prompt, scoped to the loaded model size and device.

        Prompts hold device tensors whose shapes depend on the model, so a 0.6B
        prompt must never be served to 1.7B, nor a CPU prompt to CUDA.
        """
        model_size = self._current_model_size or self.model_size
        # Filename-safe: a DirectML device prints as "privateuseone:0".
        device = re.sub(r"[^A-Za-z0-9]+", "-", str(self.device)).strip("-") or "unknown"
        # Fast-path prompts are encoded from the reference plus trailing silence.
        variant = "_sil05" if self._fast is not None else ""
        return f"qwen_{model_size}_{device}{variant}_" + get_cache_key(audio_path, reference_text)

    def _voice_prompt_from_cache(self, cache_key: str) -> Optional[list]:
        """Return cached ``VoiceClonePromptItem``s for ``cache_key``, or None on a miss."""
        cached = get_cached_voice_prompt(cache_key)
        if cached is None:
            return None

        # Memory hit: the live item list create_voice_clone_prompt returned.
        if _is_voice_clone_prompt_items(cached):
            return list(cached)

        # Disk hit: the weights_only-safe dict; rebuild the dataclasses on the model device.
        try:
            items = deserialize_voice_clone_prompt(cached, _voice_clone_prompt_item_cls(), self.device)
        except Exception as e:
            logger.warning("Could not rebuild cached voice prompt %s: %s", cache_key, e)
            return None
        if items is None:
            logger.debug("Ignoring stale voice prompt cache entry %s", cache_key)
            return None

        # Keep the rebuilt, device-resident items in memory so later hits skip the rebuild.
        cache_voice_prompt(cache_key, items, write_disk=False)
        return items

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
            Tuple of (voice_prompt, was_cached). The prompt is the
            ``list[VoiceClonePromptItem]`` that ``create_voice_clone_prompt``
            returns (typed ``dict`` to match the TTSBackend protocol).
        """
        await self.load_model_async(None)

        cache_key = self._voice_prompt_cache_key(audio_path, reference_text) if use_cache else None

        if cache_key:
            cached_items = self._voice_prompt_from_cache(cache_key)
            if cached_items is not None:
                return cached_items, True

        def _create_prompt_sync():
            """Run synchronous voice prompt creation in thread pool."""
            # Inference runs with the process's default HF_HUB_OFFLINE
            # state. Forcing offline here (issue #462) regressed online
            # users whose libraries issue legitimate metadata lookups
            # during voice-prompt creation.
            ref_audio: Any = str(audio_path)
            if self._fast is not None:
                # (waveform, sr) with 0.5 s of trailing silence, as faster-qwen3-tts does
                # for its own reference handling.
                ref_audio = self._fast._load_ref_audio_with_silence(
                    str(audio_path), silence_secs=_FAST_QWEN_REF_SILENCE_SECS
                )
            return self.model.create_voice_clone_prompt(
                ref_audio=ref_audio,
                ref_text=reference_text,
                x_vector_only_mode=False,
            )

        # Run blocking operation in thread pool
        voice_prompt_items = await asyncio.to_thread(_create_prompt_sync)

        # Cache if enabled: live items in memory, a plain dict of tensors on disk.
        if cache_key:
            disk_payload = serialize_voice_clone_prompt(voice_prompt_items)
            if disk_payload is None:
                logger.debug("Voice prompt items have an unexpected layout; caching in memory only")
            cache_voice_prompt(
                cache_key,
                voice_prompt_items,
                disk_payload=disk_payload,
                write_disk=disk_payload is not None,
            )

        return voice_prompt_items, False

    async def combine_voice_prompts(
        self,
        audio_paths: List[str],
        reference_texts: List[str],
    ) -> Tuple[np.ndarray, str]:
        return await _combine_voice_prompts(audio_paths, reference_texts)

    def _fast_generate_sync(
        self,
        text: str,
        voice_prompt: Any,
        language: str,
        seed: Optional[int],
        instruct: Optional[str],
        extra_kwargs: dict[str, Any],
    ) -> Optional[Tuple[np.ndarray, int]]:
        """Generate one clip on the CUDA-graph engine, or return None to use the stock path.

        Returns None (never raises) when the fast engine is inactive, the prompt is not a
        single ``VoiceClonePromptItem`` list, the request would overflow the static cache,
        or the fast engine errors.
        """
        fast = self._fast
        if fast is None or not _is_voice_clone_prompt_items(voice_prompt) or len(voice_prompt) != 1:
            return None

        item = voice_prompt[0]
        ref_text = getattr(item, "ref_text", None) or ""
        if bool(getattr(item, "icl_mode", False)) and not ref_text:
            return None
        ref_code = getattr(item, "ref_code", None)
        ref_len = int(ref_code.shape[0]) if ref_code is not None else 0

        kwargs = {key: extra_kwargs[key] for key in _FAST_QWEN_KWARGS if key in extra_kwargs}
        prefill = estimate_fast_qwen_prefill(ref_len, ref_text, (instruct or "") + text)
        budget = fast.max_seq_len - prefill - 8
        requested = kwargs.get("max_new_tokens")
        if requested is None:
            # No caller cap: use what fits, but only if that is a sensible amount.
            requested = min(_FAST_QWEN_DEFAULT_MAX_NEW_TOKENS, budget)
            if requested < max(64, math.ceil(len(text) / 4)):
                logger.info("Fast Qwen: request does not fit the static cache (budget %d); using stock path", budget)
                return None
        elif requested > budget:
            logger.info(
                "Fast Qwen: max_new_tokens %d exceeds static-cache budget %d; using stock path", requested, budget
            )
            return None
        kwargs["max_new_tokens"] = int(requested)

        with self._fast_lock:
            if seed is not None:
                manual_seed(seed, self.device)
            try:
                wavs, sample_rate = fast.generate_voice_clone(
                    text=text,
                    language=LANGUAGE_CODE_TO_NAME.get(language, "auto"),
                    ref_text=ref_text,
                    voice_clone_prompt=list(voice_prompt),
                    instruct=instruct,
                    **kwargs,
                )
            except Exception as e:
                logger.warning("Fast Qwen generation failed (%s); retrying on the stock path", e)
                return None
        return wavs[0], sample_rate

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: Optional[int] = None,
        instruct: Optional[str] = None,
        gen_kwargs: dict | None = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Generate audio from text using voice prompt.

        Args:
            text: Text to synthesize
            voice_prompt: Voice prompt from create_voice_prompt
            language: Language code (en or zh)
            seed: Random seed for reproducibility
            instruct: Natural language instruction for speech delivery control
            gen_kwargs: Optional sampling settings (see QWEN_GEN_KWARG_TYPES);
                None values and unknown keys are dropped

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        # Load model
        await self.load_model_async(None)

        # Filter up front so a bad value fails before touching the model.
        extra_kwargs = filter_qwen_gen_kwargs(gen_kwargs)

        def _generate_sync():
            """Run synchronous generation in thread pool."""
            fast_result = self._fast_generate_sync(text, voice_prompt, language, seed, instruct, extra_kwargs)
            if fast_result is not None:
                return fast_result

            # Set seed if provided
            if seed is not None:
                manual_seed(seed, self.device)

            # See _create_prompt_sync comment — inference runs with the
            # process's default HF_HUB_OFFLINE state (issue #462).
            with torch.inference_mode():
                wavs, sample_rate = self.model.generate_voice_clone(
                    text=text,
                    voice_clone_prompt=voice_prompt,
                    language=LANGUAGE_CODE_TO_NAME.get(language, "auto"),
                    instruct=instruct,
                    **extra_kwargs,
                )
            return wavs[0], sample_rate

        # Run blocking inference in thread pool to avoid blocking event loop
        audio, sample_rate = await asyncio.to_thread(_generate_sync)

        return audio, sample_rate

    async def generate_batch(
        self,
        texts: list[str],
        voice_prompt: Any,
        language: str = "en",
        seed: int | None = None,
        gen_kwargs: dict | list[dict | None] | None = None,
    ) -> list[tuple[np.ndarray, int]]:
        """
        Generate several texts with one batched ``generate_voice_clone`` call.

        The batch is left-padded and decoded together upstream, so it runs
        until its longest item finishes; group texts of similar length. The
        seed is set once before the call, so items share one RNG stream and
        an item's audio depends on its batch mates. Re-generating an item on
        its own with ``generate`` will not reproduce it exactly.

        Args:
            texts: Texts to synthesize, in order.
            voice_prompt: Voice prompt from create_voice_prompt; a one-item list
                is repeated for every text.
            language: Language code applied to every text.
            seed: Random seed set once before the batched call.
            gen_kwargs: One dict for the whole batch, or one dict per text (sampling
                settings from the first, ``max_new_tokens`` = the largest).

        Returns:
            One (audio_array, sample_rate) tuple per text, in input order.
        """
        texts = list(texts)
        if not texts:
            return []

        await self.load_model_async(None)

        extra_kwargs = merge_batch_gen_kwargs(gen_kwargs)

        prompt = voice_prompt
        if isinstance(voice_prompt, (list, tuple)):
            if len(voice_prompt) == 1:
                prompt = list(voice_prompt) * len(texts)
            elif len(voice_prompt) == len(texts):
                prompt = list(voice_prompt)
            else:
                raise ValueError(
                    f"Voice prompt has {len(voice_prompt)} items; expected 1 or {len(texts)} for this batch"
                )

        languages = [LANGUAGE_CODE_TO_NAME.get(language, "auto")] * len(texts)

        if self._fast is not None:
            # The CUDA-graph engine is single-sequence, and one item at a time through it
            # is ~2x faster than a stock batch of 2 (RTX 5060: 2.25x vs 1.14x realtime).
            # Items get seed, seed+1, ... so each is reproducible on its own.
            per_item = list(gen_kwargs) if isinstance(gen_kwargs, (list, tuple)) else [gen_kwargs] * len(texts)
            single_prompt = [prompt[0]] if isinstance(prompt, list) else prompt

            def _fast_batch_sync():
                results = []
                for i, item_text in enumerate(texts):
                    item_seed = None if seed is None else seed + i
                    item_kwargs = filter_qwen_gen_kwargs(per_item[i] if i < len(per_item) else None)
                    res = self._fast_generate_sync(item_text, single_prompt, language, item_seed, None, item_kwargs)
                    if res is None:
                        if item_seed is not None:
                            manual_seed(item_seed, self.device)
                        with torch.inference_mode():
                            wavs, sr = self.model.generate_voice_clone(
                                text=item_text,
                                voice_clone_prompt=single_prompt,
                                language=languages[i],
                                **item_kwargs,
                            )
                        res = (wavs[0], sr)
                    results.append(res)
                return results

            return await asyncio.to_thread(_fast_batch_sync)

        def _generate_batch_sync():
            """Run synchronous batched generation in thread pool."""
            if seed is not None:
                manual_seed(seed, self.device)

            with torch.inference_mode():
                wavs, sample_rate = self.model.generate_voice_clone(
                    text=texts,
                    voice_clone_prompt=prompt,
                    language=languages,
                    **extra_kwargs,
                )
            if len(wavs) != len(texts):
                raise RuntimeError(f"Batched generation returned {len(wavs)} waveforms for {len(texts)} texts")
            return [(wav, sample_rate) for wav in wavs]

        return await asyncio.to_thread(_generate_batch_sync)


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
