"""
ZONOS3-Mini backend (experimental).

Wraps Zyphra's ZONOS3-Mini through its transformers port (Zyphra/ZONOS3-Mini-hf):
an 11-layer hybrid Gated-DeltaNet/attention MoE (~100M active of ~886M
parameters) with a 15 Hz codec, 44.1 kHz mono output and 43 languages. It reads
SuperBPE text directly, so there is no phonemizer and no espeak.

The engine is hidden unless ``VOICEBOX_EXPERIMENTAL_ENGINES`` names it (see
``config.experimental_engines``). It is a candidate successor to Chatterbox
Multilingual, which Resemble retired in August 2026.

Licensing: the weights are Apache-2.0 (model card and NOTICE of the -hf repo).
The modelling code is MIT with Apache-2.0 and BSD-2-Clause parts; it is vendored
under ``backend/vendor/zonos3_mini`` at the revision below instead of being run
as ``trust_remote_code``, so nothing fetched at load time is executed and the
frozen build imports a module it bundles. Text normalization (numbers, dates,
currencies read aloud) uses zyphra-textnorm (MIT AND Apache-2.0 AND
Unicode-3.0) when it is installed.

What the transformers port lacks, compared with Zyphra's native runtimes:
streaming, activation steering (emotion, style, accents), speech editing and
the codec encoder. Cloning therefore goes through the 192-d speaker embedding
of the reference clip, not reference codec codes.

Device: CUDA (or ROCm, which torch reports as CUDA) when available, otherwise
CPU. MPS, XPU and DirectML are not used: the port has not been verified there,
and the MLX route (mlx-audio >= 0.6.6) needs a newer mlx-audio than Voicebox
pins. The language model runs in bfloat16, the release dtype, on CPU (faster
and half the memory of float32 there) and on GPUs that support it; older GPUs
without bfloat16 fall back to float32 rather than float16, which the release
was never run in. The port keeps its codec decoder and speaker encoder in
float32 by itself.
"""

import asyncio
import gc
import logging

import numpy as np

from ..utils.cache import (
    cache_voice_prompt,
    clear_voice_prompt_memory_cache,
    get_cache_key,
    get_cached_voice_prompt,
)
from .base import (
    combine_voice_prompts as _combine_voice_prompts,
    empty_device_cache,
    get_torch_device,
    is_model_cached,
    model_load_progress,
)

logger = logging.getLogger(__name__)

ZONOS3_MODEL_NAME = "zonos3-mini"
ZONOS3_HF_REPO = "Zyphra/ZONOS3-Mini-hf"
# Must match the revision backend/vendor/zonos3_mini was synced from
# (scripts/sync-zonos3-mini.py): the weights and the vendored code are one unit.
ZONOS3_HF_REVISION = "e39d30df560125d9c434acd5cb0e83e4c2d64e0d"

ZONOS3_WEIGHT_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "voices.json",
    "voices.safetensors",
]


# Voicebox language codes whose ZONOS3 request code differs. The registry
# (backends/__init__.py) lists the languages the engine accepts.
LANGUAGE_CODE_OVERRIDES = {
    "en": "en_us",
    "zh": "cmn",
    "fr": "fr_fr",
    "pt": "pt_br",
}

# Seconds of reference audio fed to the speaker encoder. Profile samples are
# short already; this bounds the cost of a long upload.
MAX_REFERENCE_SECONDS = 30

_VOICE_PROMPT_FORMAT_VERSION = 1


def model_dtype(device: str):
    """The language model's dtype on *device*: bfloat16 where it is supported, else float32."""
    import torch

    if device == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float32
    return torch.bfloat16


def zonos3_language(language: str) -> str:
    """The model's request code for a Voicebox language code."""
    return LANGUAGE_CODE_OVERRIDES.get(language, language)


class Zonos3Backend:
    """ZONOS3-Mini backend for zero-shot multilingual voice cloning."""

    def __init__(self):
        self.model = None
        self.model_size = "default"
        self._device: str | None = None
        self._model_load_lock = asyncio.Lock()

    def _get_device(self) -> str:
        # Every accelerator flag stays off: only CUDA/ROCm or CPU.
        return get_torch_device()

    def is_loaded(self) -> bool:
        return self.model is not None

    def _get_model_path(self, model_size: str = "default") -> str:
        return ZONOS3_HF_REPO

    def _is_model_cached(self, model_size: str = "default") -> bool:
        return is_model_cached(ZONOS3_HF_REPO, required_files=ZONOS3_WEIGHT_FILES)

    async def load_model(self, model_size: str = "default") -> None:
        if self.model is not None:
            return
        async with self._model_load_lock:
            if self.model is not None:
                return
            await asyncio.to_thread(self._load_model_sync)

    def _load_model_sync(self) -> None:
        is_cached = self._is_model_cached()

        with model_load_progress(ZONOS3_MODEL_NAME, is_cached):
            from huggingface_hub import snapshot_download

            from ..vendor.zonos3_mini import Zonos3MiniForTextToSpeech

            device = self._get_device()
            dtype = model_dtype(device)
            logger.info("Loading ZONOS3-Mini on %s (%s)...", device, dtype)

            local_path = snapshot_download(
                repo_id=ZONOS3_HF_REPO,
                revision=ZONOS3_HF_REVISION,
                token=None,
                allow_patterns=ZONOS3_WEIGHT_FILES,
            )
            model = Zonos3MiniForTextToSpeech.from_pretrained(local_path, dtype=dtype)
            model = model.to(device).eval()

            self._device = device
            self.model = model

        logger.info("ZONOS3-Mini loaded successfully")

    def unload_model(self) -> None:
        if self.model is not None:
            device = self._device
            del self.model
            self.model = None
            self._device = None
            clear_voice_prompt_memory_cache()
            gc.collect()
            empty_device_cache(device)
            logger.info("ZONOS3-Mini unloaded")

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> tuple[dict, bool]:
        """Embed the reference clip with the model's speaker encoder.

        The transcript is not needed: the port clones from the 192-d speaker
        embedding alone. The embedding is cached on CPU, keyed by the audio.
        """
        cache_key = ("zonos3_" + get_cache_key(audio_path, reference_text)) if use_cache else None
        if cache_key:
            cached = get_cached_voice_prompt(cache_key)
            if (
                isinstance(cached, dict)
                and cached.get("format_version") == _VOICE_PROMPT_FORMAT_VERSION
                and "speaker_embedding" in cached
            ):
                return cached, True

        await self.load_model()

        def _embed_sync() -> dict:
            import soundfile as sf
            import torch

            audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            audio = audio[: int(sr * MAX_REFERENCE_SECONDS)]
            with torch.inference_mode():
                embedding = self.model.embed_speaker(audio.T.copy(), sr)
            return {
                "format_version": _VOICE_PROMPT_FORMAT_VERSION,
                "speaker_embedding": embedding.detach().float().cpu(),
            }

        voice_prompt = await asyncio.to_thread(_embed_sync)
        if cache_key:
            cache_voice_prompt(cache_key, voice_prompt)
        return voice_prompt, False

    async def combine_voice_prompts(
        self,
        audio_paths: list[str],
        reference_texts: list[str],
    ) -> tuple[np.ndarray, str]:
        return await _combine_voice_prompts(audio_paths, reference_texts)

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: int | None = None,
        instruct: str | None = None,
    ) -> tuple[np.ndarray, int]:
        """Generate 44.1 kHz audio. ``instruct`` is unused: the port has no steering."""
        await self.load_model()

        embedding = voice_prompt.get("speaker_embedding")
        if embedding is None:
            raise ValueError("ZONOS3-Mini needs a cloned voice: the voice prompt has no speaker embedding.")

        def _generate_sync() -> tuple[np.ndarray, int]:
            import torch

            with torch.inference_mode():
                out = self.model.generate(
                    text,
                    language=zonos3_language(language),
                    speaker_embedding=torch.as_tensor(embedding, dtype=torch.float32),
                    seed=seed,
                )
            audio = out.waveform.detach().cpu().numpy().astype(np.float32)
            return audio, int(out.sampling_rate)

        return await asyncio.to_thread(_generate_sync)
