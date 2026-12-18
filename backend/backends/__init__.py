"""
Backend abstraction layer for TTS and STT.

Provides a unified interface for MLX and PyTorch backends,
and a model config registry that eliminates per-engine dispatch maps.
"""

# Install HF compatibility patches before any backend imports transformers /
# huggingface_hub. The module runs ``patch_transformers_mistral_regex`` at
# import time, which wraps transformers' tokenizer load against the
# unconditional HuggingFace metadata call that otherwise raises on
# HF_HUB_OFFLINE=1 and on network failures.
from ..utils import hf_offline_patch  # noqa: F401

import asyncio
import functools
import inspect
import logging
import time
import threading
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol, Optional, Tuple, List
from typing_extensions import runtime_checkable
import numpy as np

DEFAULT_LLM_MAX_TOKENS = 512
DEFAULT_LLM_TEMPERATURE = 0.7

from ..utils.platform_detect import get_backend_type, is_intel_mac
from ..utils.transcript import TimedTranscript

logger = logging.getLogger(__name__)

LANGUAGE_CODE_TO_NAME = {
    "zh": "chinese",
    "en": "english",
    "ja": "japanese",
    "ko": "korean",
    "de": "german",
    "fr": "french",
    "ru": "russian",
    "pt": "portuguese",
    "es": "spanish",
    "it": "italian",
}

WHISPER_HF_REPOS = {
    "base": "openai/whisper-base",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
    "large": "openai/whisper-large-v3",
    "turbo": "openai/whisper-large-v3-turbo",
}

# NVIDIA Parakeet TDT 0.6B v3 (CC-BY-4.0): 25 European languages, word and
# segment times. Apple Silicon runs the MLX conversion through parakeet-mlx;
# every other platform runs the int8 ONNX export through onnx-asr on ONNX
# Runtime. Both repos are re-packagings of nvidia/parakeet-tdt-0.6b-v3.
PARAKEET_MODEL_SIZE = "parakeet-v3"
PARAKEET_MODEL_NAME = "parakeet-tdt-0.6b-v3"
PARAKEET_DISPLAY_NAME = "Parakeet TDT 0.6B v3"
PARAKEET_MLX_REPO = "mlx-community/parakeet-tdt-0.6b-v3"
PARAKEET_MLX_REVISION = "ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15"
PARAKEET_ONNX_REPO = "istupakov/parakeet-tdt-0.6b-v3-onnx"
PARAKEET_ONNX_REVISION = "8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce"
PARAKEET_LANGUAGES = (
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it",
    "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
)

# Every model id the STT entry points accept: Whisper sizes, then Parakeet.
STT_MODEL_SIZES = (*WHISPER_HF_REPOS, PARAKEET_MODEL_SIZE)



class UnsupportedSTTLanguageError(ValueError):
    """The chosen STT model can't transcribe the requested language."""


def stt_language_error(model_size: Optional[str], language: Optional[str]) -> Optional[str]:
    """Why *model_size* can't transcribe *language*, or None when it can.

    Whisper takes any language it knows. Parakeet covers 25 European
    languages; asking it for another would return confident nonsense, so the
    request is refused with a pointer to Whisper instead of being run.
    Auto-detect (no language) is always allowed.
    """
    if model_size != PARAKEET_MODEL_SIZE or not language or language == "auto":
        return None
    code = language.strip().replace("_", "-").split("-")[0].lower()
    if code in PARAKEET_LANGUAGES:
        return None
    try:
        from transformers.models.whisper.tokenization_whisper import LANGUAGES
    except ImportError:
        LANGUAGES = {}
    name = LANGUAGES[code].title() if code in LANGUAGES else f"'{language}'"
    return (
        f"{PARAKEET_DISPLAY_NAME} transcribes 25 European languages, and {name} isn't one of them. "
        f"Pick a Whisper model to transcribe {name}."
    )


def stt_model_name(model_size: str) -> str:
    """The model_name (Models page, download progress key) of an STT model id."""
    if model_size == PARAKEET_MODEL_SIZE:
        return PARAKEET_MODEL_NAME
    return f"whisper-{model_size}"


# Needs the names above, so it is imported once they exist.
from .stt_router import STTRouter  # noqa: E402


# mlx-audio's Chatterbox loader fetches the S3 speech tokenizer from this
# second repo; see chatterbox_mlx_backend.
CHATTERBOX_MLX_S3_TOKENIZER_REPO = "mlx-community/S3TokenizerV2"


# Weight licence of each model (where code and weights differ, the weights
# licence), mapped to whether it permits commercial use. Llama 3.2 allows
# commercial use under the conditions of the Llama 3.2 Community License.
MODEL_LICENCES: dict[str, bool] = {
    "Apache-2.0": True,
    "MIT": True,
    "Llama-3.2": True,
    "CC-BY-NC": False,
    "CC-BY-4.0": True,
}


def licence_allows_commercial_use(licence: str) -> Optional[bool]:
    """Return whether a model licence permits commercial use, or None if unknown."""
    return MODEL_LICENCES.get(licence)


@dataclass
class ModelConfig:
    """Declarative config for a downloadable model variant."""

    model_name: str  # e.g. "luxtts", "chatterbox-tts"
    display_name: str  # e.g. "LuxTTS (Fast, CPU-friendly)"
    engine: str  # e.g. "luxtts", "chatterbox"
    hf_repo_id: str  # e.g. "YatharthS/LuxTTS"
    licence: str = ""  # weights licence, a key of MODEL_LICENCES
    # Extra HF repos the backend fetches at load time (e.g. a shared
    # tokenizer); download status and delete must account for them too.
    aux_hf_repo_ids: tuple[str, ...] = ()
    model_size: str = "default"
    size_mb: int = 0
    needs_trim: bool = False
    retries_runaway: bool = False
    supports_instruct: bool = False
    languages: list[str] = field(default_factory=lambda: ["en"])


@runtime_checkable
class TTSBackend(Protocol):
    """Protocol for TTS backend implementations."""

    # Each backend class should define MODEL_CONFIGS as a class variable:
    # MODEL_CONFIGS: list[ModelConfig]

    async def load_model(self, model_size: str) -> None:
        """Load TTS model."""
        ...

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> Tuple[dict, bool]:
        """
        Create voice prompt from reference audio.

        Returns:
            Tuple of (voice_prompt_dict, was_cached)
        """
        ...

    async def combine_voice_prompts(
        self,
        audio_paths: List[str],
        reference_texts: List[str],
    ) -> Tuple[np.ndarray, str]:
        """
        Combine multiple voice prompts.

        Returns:
            Tuple of (combined_audio_array, combined_text)
        """
        ...

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: Optional[int] = None,
        instruct: Optional[str] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Generate audio from text.

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        ...

    def unload_model(self) -> None:
        """Unload model to free memory."""
        ...

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        ...

    def _get_model_path(self, model_size: str) -> str:
        """
        Get model path for a given size.

        Returns:
            Model path or HuggingFace Hub ID
        """
        ...


@runtime_checkable
class STTBackend(Protocol):
    """Protocol for STT (Speech-to-Text) backend implementations."""

    async def load_model(self, model_size: str) -> None:
        """Load STT model."""
        ...

    async def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        model_size: Optional[str] = None,
    ) -> str:
        """
        Transcribe audio to text.

        Returns:
            Transcribed text
        """
        ...

    async def transcribe_timed(
        self,
        audio_path: str,
        language: Optional[str] = None,
        model_size: Optional[str] = None,
        word_timestamps: bool = False,
    ) -> TimedTranscript:
        """
        Transcribe audio with segment start/end times.

        With ``word_timestamps`` each segment also carries per-word times when
        the engine can align them; otherwise ``words`` stays ``None``.
        """
        ...

    def unload_model(self) -> None:
        """Unload model to free memory."""
        ...

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        ...


@runtime_checkable
class LLMBackend(Protocol):
    """Protocol for local LLM (chat/completion) backend implementations."""

    async def load_model(self, model_size: str) -> None:
        """Load LLM weights and tokenizer."""
        ...

    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        model_size: Optional[str] = None,
        examples: Optional[list[tuple[str, str]]] = None,
    ) -> str:
        """Run a single-turn chat completion and return the assistant reply.

        ``examples`` is an optional list of ``(user, assistant)`` pairs
        prepended to the conversation as proper chat turns — small models
        pattern-match on inline system-prompt examples (echoing them
        verbatim for unrelated inputs), but treat structured turns as
        data and generalize instead. Used by the refinement service.
        """
        ...

    def unload_model(self) -> None:
        ...

    def is_loaded(self) -> bool:
        ...


# Global backend instances
_tts_backend: Optional[TTSBackend] = None
_tts_backends: dict[str, TTSBackend] = {}
_tts_backends_lock = threading.Lock()
_stt_backend: Optional[STTBackend] = None
# Building a backend can wait on device resolution; two threads must not both build one.
_stt_backend_lock = threading.Lock()
_llm_backends: dict[str, LLMBackend] = {}
_llm_backends_lock = threading.Lock()

# Custom OpenAI-compatible LLM endpoint config, seeded from persisted
# capture settings on startup and refreshed whenever the settings service
# writes an update. Empty strings and None both mean "unset" and fall back
# to the built-in Qwen3 backend.
_custom_llm_endpoint: Optional[str] = None
_custom_llm_model: Optional[str] = None
_custom_llm_api_key: Optional[str] = None

# ``_llm_backends`` key for the singleton OpenAI-compat backend. Extracted
# so ``set_llm_config`` (cache invalidation) and ``get_llm_backend`` (cache
# lookup + on-miss install) can't drift on the string literal.
_OPENAI_COMPAT_CACHE_KEY = "openai_compat"

# Supported TTS engines — keyed by engine name, value is the backend class import path.
# The factory function uses this for the if/elif chain; the model configs live on the backend classes.
TTS_ENGINES = {
    "qwen": "Qwen TTS",
    "qwen_custom_voice": "Qwen CustomVoice",
    "qwen_voice_design": "Qwen VoiceDesign",
    "luxtts": "LuxTTS",
    "chatterbox": "Chatterbox TTS",
    "chatterbox_turbo": "Chatterbox Turbo",
    "tada": "TADA",
    "kokoro": "Kokoro",
    "omnivoice": "OmniVoice",
}

# Repos a backend downloads at a fixed commit instead of main. Download
# tracking (utils/download_state) verifies that commit's snapshot.
# ZONOS3-Mini's weights must match the code vendored under
# backend/vendor/zonos3_mini (scripts/sync-zonos3-mini.py).
ZONOS3_HF_REVISION = "e39d30df560125d9c434acd5cb0e83e4c2d64e0d"
PINNED_HF_REVISIONS: dict[str, str] = {
    "Zyphra/ZONOS3-Mini-hf": ZONOS3_HF_REVISION,
    PARAKEET_MLX_REPO: PARAKEET_MLX_REVISION,
    PARAKEET_ONNX_REPO: PARAKEET_ONNX_REVISION,
}

# Engines under evaluation: listed, configured and buildable only while
# VOICEBOX_EXPERIMENTAL_ENGINES names them (config.experimental_engines).
EXPERIMENTAL_TTS_ENGINES = {
    "zonos3": "ZONOS3-Mini (experimental)",
}


def is_tts_engine_enabled(engine: str) -> bool:
    """Whether *engine* is a stable engine or an experimental one switched on."""
    if engine in TTS_ENGINES:
        return True
    from ..config import experimental_engines

    return engine in EXPERIMENTAL_TTS_ENGINES and engine in experimental_engines()


def enabled_tts_engines() -> dict[str, str]:
    """The TTS engines this backend offers, in display order: stable, then enabled experimental ones."""
    from ..config import experimental_engines

    enabled = experimental_engines()
    return {
        **TTS_ENGINES,
        **{engine: name for engine, name in EXPERIMENTAL_TTS_ENGINES.items() if engine in enabled},
    }

LLM_ENGINES = {
    "qwen_llm": "Qwen3 LLM",
}

STT_ENGINES = {
    "whisper": "Whisper",
    "parakeet": "Parakeet",
}

# The vendored Higgs Audio V2 codec uses torch.nn.Buffer (added in torch 2.5),
# and PyTorch's last x86_64 macOS wheel is 2.2.2.
OMNIVOICE_INTEL_MAC_REASON = "OmniVoice needs PyTorch 2.5 or newer, which isn't available for Intel Macs."
# The vendored ZONOS3-Mini code calls torch.nn.functional.rms_norm (torch 2.4).
ZONOS3_INTEL_MAC_REASON = "ZONOS3-Mini needs PyTorch 2.4 or newer, which isn't available for Intel Macs."


def engine_unavailable_reason(engine: str) -> Optional[str]:
    """Why *engine* can't run on this machine, or None when it can."""
    if engine == "omnivoice" and is_intel_mac():
        return OMNIVOICE_INTEL_MAC_REASON
    if engine == "zonos3" and is_intel_mac():
        return ZONOS3_INTEL_MAC_REASON
    return None


def _get_qwen_model_configs() -> list[ModelConfig]:
    """Return Qwen model configs with backend-aware HF repo IDs."""
    backend_type = get_backend_type()
    if backend_type == "mlx":
        repo_1_7b = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
        repo_0_6b = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"
    else:
        repo_1_7b = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        repo_0_6b = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

    # mlx-audio can continue after an EOS miss with silence followed by
    # codec noise. Retry only the affected text as smaller chunks.
    retries_runaway = backend_type == "mlx"

    return [
        ModelConfig(
            model_name="qwen-tts-1.7B",
            display_name="Qwen TTS 1.7B",
            engine="qwen",
            hf_repo_id=repo_1_7b,
            licence="Apache-2.0",
            model_size="1.7B",
            size_mb=3500,
            retries_runaway=retries_runaway,
            supports_instruct=False,  # Base model drops instruct silently
            languages=["zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"],
        ),
        ModelConfig(
            model_name="qwen-tts-0.6B",
            display_name="Qwen TTS 0.6B",
            engine="qwen",
            hf_repo_id=repo_0_6b,
            licence="Apache-2.0",
            model_size="0.6B",
            size_mb=1200,
            retries_runaway=retries_runaway,
            supports_instruct=False,
            languages=["zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"],
        ),
    ]


def _get_qwen_custom_voice_configs() -> list[ModelConfig]:
    """Return Qwen CustomVoice model configs."""
    return [
        ModelConfig(
            model_name="qwen-custom-voice-1.7B",
            display_name="Qwen CustomVoice 1.7B",
            engine="qwen_custom_voice",
            hf_repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            licence="Apache-2.0",
            model_size="1.7B",
            size_mb=3500,
            supports_instruct=True,
            languages=["zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"],
        ),
        ModelConfig(
            model_name="qwen-custom-voice-0.6B",
            display_name="Qwen CustomVoice 0.6B",
            engine="qwen_custom_voice",
            hf_repo_id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            licence="Apache-2.0",
            model_size="0.6B",
            size_mb=1200,
            supports_instruct=True,
            languages=["zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"],
        ),
    ]


def _get_qwen_voice_design_configs() -> list[ModelConfig]:
    """Return Qwen VoiceDesign model configs.

    Upstream ships a single 1.7B checkpoint — there is no 0.6B VoiceDesign.
    """
    return [
        ModelConfig(
            model_name="qwen-voice-design-1.7B",
            display_name="Qwen VoiceDesign 1.7B",
            engine="qwen_voice_design",
            hf_repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            licence="Apache-2.0",
            model_size="1.7B",
            size_mb=3500,
            supports_instruct=True,
            languages=["zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"],
        ),
    ]


def _get_non_qwen_tts_configs() -> list[ModelConfig]:
    """Return model configs for non-Qwen TTS engines."""
    # Chatterbox multilingual follows the same backend-aware split as Qwen: the MLX
    # backend loads pre-converted weights, so the download must match the backend that
    # will consume it.
    on_mlx = get_backend_type() == "mlx"
    if on_mlx:
        chatterbox_repo = "mlx-community/chatterbox-multilingual-v3"
        # 2.5 GB of weights plus the separately fetched S3TokenizerV2 (~470 MB)
        chatterbox_size_mb = 3000
        chatterbox_aux_repos = (CHATTERBOX_MLX_S3_TOKENIZER_REPO,)
    else:
        chatterbox_repo = "ResembleAI/chatterbox"
        chatterbox_size_mb = 3200
        chatterbox_aux_repos = ()

    return [
        ModelConfig(
            model_name="luxtts",
            display_name="LuxTTS (Fast, CPU-friendly)",
            engine="luxtts",
            hf_repo_id="YatharthS/LuxTTS",
            licence="Apache-2.0",
            size_mb=300,
            languages=["en"],
        ),
        ModelConfig(
            model_name="chatterbox-tts",
            display_name="Chatterbox TTS (Multilingual)",
            engine="chatterbox",
            hf_repo_id=chatterbox_repo,
            licence="MIT",
            aux_hf_repo_ids=chatterbox_aux_repos,
            size_mb=chatterbox_size_mb,
            needs_trim=True,
            # Same EOS miss the qwen configs guard against: on mlx-audio the decoder can run past
            # the end of the sentence and emit silence followed by codec noise, which reaches the
            # listener as an endless hiss. Retrying the affected text as smaller chunks is the
            # existing remedy; it just was not wired for this engine.
            retries_runaway=on_mlx,
            languages=[
                "zh",
                "en",
                "ja",
                "ko",
                "de",
                "fr",
                "ru",
                "pt",
                "es",
                "it",
                "he",
                "ar",
                "da",
                "el",
                "fi",
                "hi",
                "ms",
                "nl",
                "no",
                "pl",
                "sv",
                "sw",
                "tr",
            ],
        ),
        ModelConfig(
            model_name="chatterbox-turbo",
            display_name="Chatterbox Turbo (English, Tags)",
            engine="chatterbox_turbo",
            hf_repo_id="ResembleAI/chatterbox-turbo",
            licence="MIT",
            size_mb=1500,
            needs_trim=True,
            languages=["en"],
        ),
        ModelConfig(
            model_name="tada-1b",
            display_name="TADA 1B (English)",
            engine="tada",
            hf_repo_id="HumeAI/tada-1b",
            licence="Llama-3.2",
            model_size="1B",
            size_mb=4000,
            languages=["en"],
        ),
        ModelConfig(
            model_name="tada-3b-ml",
            display_name="TADA 3B Multilingual",
            engine="tada",
            hf_repo_id="HumeAI/tada-3b-ml",
            licence="Llama-3.2",
            model_size="3B",
            size_mb=8000,
            languages=["en", "ar", "zh", "de", "es", "fr", "it", "ja", "pl", "pt"],
        ),
        ModelConfig(
            model_name="kokoro",
            display_name="Kokoro 82M",
            engine="kokoro",
            hf_repo_id="hexgrad/Kokoro-82M",
            licence="Apache-2.0",
            size_mb=350,
            languages=["en", "es", "fr", "hi", "it", "pt", "ja", "zh"],
        ),
        ModelConfig(
            model_name="omnivoice",
            # Non-commercial: the OmniVoice weights are CC-BY-NC (the code is
            # Apache-2.0 and the bundled Higgs Audio V2 codec is under the Boson
            # community licence). Keep the label visible and never make this
            # engine a default.
            display_name="OmniVoice (Multilingual, non-commercial)",
            engine="omnivoice",
            hf_repo_id="k2-fsa/OmniVoice",
            licence="CC-BY-NC",
            size_mb=3300,
            supports_instruct=True,
            # Advertise only languages supported by the generation schema and picker.
            languages=[
                "zh",
                "en",
                "ja",
                "ko",
                "de",
                "fr",
                "ru",
                "pt",
                "es",
                "it",
                "he",
                "ar",
                "da",
                "el",
                "fi",
                "hi",
                "ms",
                "nl",
                "no",
                "pl",
                "sl",
                "sv",
                "sw",
                "tr",
            ],
        ),
    ]


def _get_experimental_tts_configs() -> list[ModelConfig]:
    """Configs of the experimental engines switched on for this backend."""
    configs = []
    if is_tts_engine_enabled("zonos3"):
        configs.append(
            ModelConfig(
                model_name="zonos3-mini",
                display_name="ZONOS3-Mini (experimental)",
                engine="zonos3",
                hf_repo_id="Zyphra/ZONOS3-Mini-hf",
                licence="Apache-2.0",
                # model.safetensors (2.08 GB) plus tokenizer and release voices
                size_mb=2250,
                # Takes open with 0.4-0.8 s of silence; trimming it left the
                # Whisper CER of every A/B render unchanged (VOIC-68).
                needs_trim=True,
                # ZONOS3 speaks 43 languages; these are the ones already in
                # Voicebox's language enum (all but Swahili).
                languages=[
                    "zh",
                    "en",
                    "ja",
                    "ko",
                    "de",
                    "fr",
                    "ru",
                    "pt",
                    "es",
                    "it",
                    "he",
                    "ar",
                    "da",
                    "el",
                    "fi",
                    "hi",
                    "ms",
                    "nl",
                    "no",
                    "pl",
                    "sv",
                    "tr",
                ],
            )
        )
    return configs


def _get_whisper_configs() -> list[ModelConfig]:
    """Return Whisper STT model configs."""
    return [
        ModelConfig(
            model_name="whisper-base",
            display_name="Whisper Base",
            engine="whisper",
            hf_repo_id="openai/whisper-base",
            licence="Apache-2.0",
            model_size="base",
        ),
        ModelConfig(
            model_name="whisper-small",
            display_name="Whisper Small",
            engine="whisper",
            hf_repo_id="openai/whisper-small",
            licence="Apache-2.0",
            model_size="small",
        ),
        ModelConfig(
            model_name="whisper-medium",
            display_name="Whisper Medium",
            engine="whisper",
            hf_repo_id="openai/whisper-medium",
            licence="Apache-2.0",
            model_size="medium",
        ),
        ModelConfig(
            model_name="whisper-large",
            display_name="Whisper Large",
            engine="whisper",
            hf_repo_id="openai/whisper-large-v3",
            licence="Apache-2.0",
            model_size="large",
        ),
        ModelConfig(
            model_name="whisper-turbo",
            display_name="Whisper Turbo",
            engine="whisper",
            hf_repo_id="openai/whisper-large-v3-turbo",
            licence="MIT",
            model_size="turbo",
        ),
    ]


def _get_parakeet_configs() -> list[ModelConfig]:
    """Return the Parakeet STT config for this platform's runtime."""
    mlx = get_backend_type() == "mlx"
    return [
        ModelConfig(
            model_name=PARAKEET_MODEL_NAME,
            display_name=PARAKEET_DISPLAY_NAME,
            engine="parakeet",
            hf_repo_id=PARAKEET_MLX_REPO if mlx else PARAKEET_ONNX_REPO,
            licence="CC-BY-4.0",
            model_size=PARAKEET_MODEL_SIZE,
            size_mb=2400 if mlx else 670,
            languages=list(PARAKEET_LANGUAGES),
        )
    ]


def _get_qwen_llm_configs() -> list[ModelConfig]:
    """Return Qwen3 LLM configs with backend-aware HF repo IDs.

    MLX path uses 4-bit community quantizations for Apple Silicon; PyTorch path
    uses the upstream instruct weights.
    """
    backend_type = get_backend_type()
    if backend_type == "mlx":
        repo_0_6 = "mlx-community/Qwen3-0.6B-4bit"
        repo_1_7 = "mlx-community/Qwen3-1.7B-4bit"
        repo_4 = "mlx-community/Qwen3-4B-4bit"
    else:
        repo_0_6 = "Qwen/Qwen3-0.6B"
        repo_1_7 = "Qwen/Qwen3-1.7B"
        repo_4 = "Qwen/Qwen3-4B"

    common_languages = [
        "en", "zh", "ja", "ko", "de", "fr", "ru", "pt", "es", "it",
    ]

    return [
        ModelConfig(
            model_name="qwen3-0.6b",
            display_name="Qwen3 0.6B",
            engine="qwen_llm",
            hf_repo_id=repo_0_6,
            licence="Apache-2.0",
            model_size="0.6B",
            size_mb=400 if backend_type == "mlx" else 1400,
            languages=common_languages,
        ),
        ModelConfig(
            model_name="qwen3-1.7b",
            display_name="Qwen3 1.7B",
            engine="qwen_llm",
            hf_repo_id=repo_1_7,
            licence="Apache-2.0",
            model_size="1.7B",
            size_mb=1100 if backend_type == "mlx" else 3500,
            languages=common_languages,
        ),
        ModelConfig(
            model_name="qwen3-4b",
            display_name="Qwen3 4B",
            engine="qwen_llm",
            hf_repo_id=repo_4,
            licence="Apache-2.0",
            model_size="4B",
            size_mb=2500 if backend_type == "mlx" else 8000,
            languages=common_languages,
        ),
    ]


def get_all_model_configs() -> list[ModelConfig]:
    """Return the full list of model configs (TTS + STT + LLM)."""
    return (
        _get_qwen_model_configs()
        + _get_qwen_custom_voice_configs()
        + _get_qwen_voice_design_configs()
        + _get_non_qwen_tts_configs()
        + _get_experimental_tts_configs()
        + _get_whisper_configs()
        + _get_parakeet_configs()
        + _get_qwen_llm_configs()
    )


def get_tts_model_configs() -> list[ModelConfig]:
    """Return only TTS model configs."""
    return (
        _get_qwen_model_configs()
        + _get_qwen_custom_voice_configs()
        + _get_qwen_voice_design_configs()
        + _get_non_qwen_tts_configs()
        + _get_experimental_tts_configs()
    )


def get_llm_model_configs() -> list[ModelConfig]:
    """Return only LLM model configs."""
    return _get_qwen_llm_configs()


def get_stt_model_configs() -> list[ModelConfig]:
    """Return only STT model configs (Whisper sizes, then Parakeet)."""
    return _get_whisper_configs() + _get_parakeet_configs()


# Lookup helpers — these replace the if/elif chains in main.py


def get_model_config(model_name: str) -> Optional[ModelConfig]:
    """Look up a model config by model_name."""
    for cfg in get_all_model_configs():
        if cfg.model_name == model_name:
            return cfg
    return None


def engine_needs_trim(engine: str) -> bool:
    """Whether this engine's output should be run through trim_tts_output."""
    for cfg in get_tts_model_configs():
        if cfg.engine == engine:
            return cfg.needs_trim
    return False


def engine_retries_runaway(engine: str) -> bool:
    """Whether unstable output should be retried in smaller chunks."""
    for cfg in get_tts_model_configs():
        if cfg.engine == engine:
            return cfg.retries_runaway
    return False


def engine_has_model_sizes(engine: str) -> bool:
    """Whether this engine supports multiple model sizes (only Qwen currently)."""
    configs = [c for c in get_tts_model_configs() if c.engine == engine]
    return len(configs) > 1


async def track_model_download(config: ModelConfig, load, *, force: bool = False) -> None:
    """Run *load* so that a partial download never counts as installed.

    Before loading, every repo of the model gets an in-progress marker when
    a download may happen (always when *force*, which also makes the backend
    skip its forced-offline mode and fetch whatever is missing). Only a
    successful load records the snapshot as verified and clears the marker.
    A model that is already resident is left alone: its loader returns
    without touching the disk, so it can't verify the snapshot. The
    exception is a forced download of a resident model that is still marked
    in progress, which is unloaded first so the snapshot is reloaded from
    disk and verified.

    A model that looked cached but has no verified record (downloaded by an
    older Voicebox, possibly partially) gets one online retry if the load
    fails with a file or network error (OSError) and left nothing resident,
    so missing files are fetched instead of failing offline forever. When
    the retry fails too, its error is raised: it is the attempt that went
    online, so it names the real problem rather than the offline miss.
    """
    from .base import ANY_WEIGHT_EXTENSIONS, is_model_cached
    from ..utils.download_state import (
        is_download_in_progress,
        mark_download_started,
        mark_download_verified,
        verified_snapshot_complete,
    )

    async def run_load():
        result = load()
        if asyncio.iscoroutine(result):
            await result

    repos = (config.hf_repo_id, *config.aux_hf_repo_ids)
    if check_model_loaded(config):
        if not (force and any(is_download_in_progress(repo) for repo in repos)):
            await run_load()
            return
        unload_model_by_config(config)

    marked = force or not all(is_model_cached(repo, weight_extensions=ANY_WEIGHT_EXTENSIONS) for repo in repos)
    if marked:
        for repo in repos:
            mark_download_started(repo)

    try:
        await run_load()
    except OSError as exc:
        unverified = [] if marked else [repo for repo in repos if verified_snapshot_complete(repo) is None]
        if not unverified or check_model_loaded(config):
            raise
        logger.warning("Loading %s failed with an unverified snapshot, retrying online: %s", config.model_name, exc)
        for repo in unverified:
            mark_download_started(repo)
        await run_load()

    for repo in repos:
        mark_download_verified(repo)


async def load_engine_model(engine: str, model_size: str = "default") -> None:
    """Load a model for the given engine, handling engines with multiple model sizes."""
    backend = get_tts_backend_for_engine(engine)
    if engine in ("qwen", "qwen_custom_voice"):
        load = partial(backend.load_model_async, model_size)
    elif engine == "tada":
        load = partial(backend.load_model, model_size)
    else:
        load = backend.load_model

    config = find_model_config(get_tts_model_configs(), engine, model_size)
    if config is None:
        await load()
        return
    await track_model_download(config, load)


async def load_stt_model(backend: STTBackend, model_size: str) -> None:
    """Load an STT model (a Whisper size or Parakeet) through download tracking."""
    config = next((c for c in get_stt_model_configs() if c.model_size == model_size), None)
    if config is None:
        await backend.load_model(model_size)
        return
    await track_model_download(config, partial(backend.load_model, model_size))


async def load_llm_model(backend: LLMBackend, model_size: str) -> None:
    """Load a local Qwen LLM size through download tracking; remote endpoints need no load."""
    from .openai_compat_backend import OpenAICompatLLMBackend

    if isinstance(backend, OpenAICompatLLMBackend):
        return
    config = find_model_config(get_llm_model_configs(), "qwen_llm", model_size)
    if config is None:
        await backend.load_model(model_size)
        return
    await track_model_download(config, partial(backend.load_model, model_size))


def find_model_config(configs: list[ModelConfig], engine: str, model_size: str) -> ModelConfig | None:
    """The config for *engine* at *model_size*, or the engine's only config."""
    matches = [c for c in configs if c.engine == engine]
    return next((c for c in matches if c.model_size == model_size), matches[0] if len(matches) == 1 else None)


async def ensure_model_cached_or_raise(engine: str, model_size: str = "default") -> None:
    """Check if a model is cached, raise HTTPException if not. Used by streaming endpoint."""
    from fastapi import HTTPException

    backend = get_tts_backend_for_engine(engine)
    cfg = None
    for c in get_tts_model_configs():
        if c.engine == engine and c.model_size == model_size:
            cfg = c
            break

    if engine in ("qwen", "qwen_custom_voice", "tada"):
        if not backend._is_model_cached(model_size):
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_size} is not downloaded yet. Use /generate to trigger a download.",
            )
    else:
        if not backend._is_model_cached():
            display = cfg.display_name if cfg else engine
            raise HTTPException(
                status_code=400,
                detail=f"{display} model is not downloaded yet. Use /generate to trigger a download.",
            )


def unload_model_by_config(config: ModelConfig) -> bool:
    """Unload a model given its config. Returns True if it was loaded, False otherwise."""
    from . import get_tts_backend_for_engine
    from ..services import tts, transcribe
    from ..utils.cache import clear_voice_prompt_memory_cache

    if config.engine in STT_ENGINES:
        stt = transcribe.get_whisper_model()
        if isinstance(stt, STTRouter):
            return stt.unload_model_size(config.model_size)
        if stt.is_loaded() and stt.model_size == config.model_size:
            transcribe.unload_whisper_model()
            return True
        return False

    if config.engine == "qwen_llm":
        # Always address the local Qwen backend here: when a custom
        # OpenAI-compatible endpoint is active, ``get_llm_model()`` returns
        # the remote backend, and the Models page must still manage the
        # on-device model.
        backend = get_llm_backend_for_engine("qwen_llm")
        loaded_size = getattr(backend, "_current_model_size", None) or getattr(backend, "model_size", None)
        if backend.is_loaded() and loaded_size == config.model_size:
            backend.unload_model()
            return True
        return False

    if config.engine == "qwen":
        tts_model = tts.get_tts_model()
        loaded_size = getattr(tts_model, "_current_model_size", None) or getattr(tts_model, "model_size", None)
        if tts_model.is_loaded() and loaded_size == config.model_size:
            tts.unload_tts_model()
            return True
        return False

    if config.engine == "qwen_custom_voice":
        backend = get_tts_backend_for_engine(config.engine)
        loaded_size = getattr(backend, "_current_model_size", None) or getattr(backend, "model_size", None)
        if backend.is_loaded() and loaded_size == config.model_size:
            clear_voice_prompt_memory_cache()
            backend.unload_model()
            return True
        return False

    # All other TTS engines
    backend = get_tts_backend_for_engine(config.engine)
    if backend.is_loaded():
        clear_voice_prompt_memory_cache()
        backend.unload_model()
        return True
    return False


# Backend calls that use (or load) a model. A device-change sweep must not
# unload a model while any of these is running.
_ACTIVITY_METHODS = (
    "load_model",
    "load_model_async",
    "generate",
    "create_voice_prompt",
    "combine_voice_prompts",
    "transcribe",
    "transcribe_timed",
)
_activity_lock = threading.Lock()
_sweep_lock = threading.Lock()
_active_calls = 0
_sweeping = False
# Per-backend in-flight calls and the backends being unloaded on their own.
_active_by_backend: dict[int, int] = {}
_unloading: set[int] = set()
# When a model call last started or finished (monotonic), for idle unloading.
_last_model_activity = time.monotonic()
# Calls whose caller was cancelled but whose work is still running.
_detached_calls: set = set()


def _track_activity(backend):
    """Count in-flight model calls on ``backend`` so a sweep can wait for idle."""
    for name in _ACTIVITY_METHODS:
        method = getattr(backend, name, None)
        if method is None or not inspect.iscoroutinefunction(method):
            continue
        setattr(backend, name, _counted(method))
    return backend


def _release_call(task: "asyncio.Future", key: int) -> None:
    global _active_calls, _last_model_activity
    with _activity_lock:
        _active_calls -= 1
        _active_by_backend[key] -= 1
        _last_model_activity = time.monotonic()
    if not task.cancelled():
        task.exception()  # retrieved, so a detached failure isn't logged as unhandled


def _counted(method):
    @functools.wraps(method)
    async def wrapper(*args, **kwargs):
        global _active_calls, _last_model_activity
        key = id(getattr(method, "__self__", method))
        while True:
            with _activity_lock:
                if not _sweeping and key not in _unloading:
                    _active_calls += 1
                    _active_by_backend[key] = _active_by_backend.get(key, 0) + 1
                    _last_model_activity = time.monotonic()
                    break
            await asyncio.sleep(0.05)
        # The work runs as its own task and holds the reservation until it
        # finishes. Cancelling the caller can't stop a worker thread the
        # call is waiting on, so the model must stay loaded until it returns.
        task = asyncio.ensure_future(method(*args, **kwargs))
        task.add_done_callback(functools.partial(_release_call, key=key))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                _detached_calls.add(task)
                task.add_done_callback(_detached_calls.discard)
            raise

    return wrapper


def model_activity() -> tuple[int, float]:
    """Return (model calls in flight, seconds since one last started or finished)."""
    with _activity_lock:
        return _active_calls, time.monotonic() - _last_model_activity


def unload_all_loaded_models(poll_seconds: float = 0.2) -> list[str]:
    """Unload every model held by a backend that already exists, once no model call is running.

    Blocks until idle, so call it off the event loop. Only inspects existing
    instances: constructing a backend resolves its device, which can wait on
    a running accelerator self-test. New model calls wait while it unloads.
    """
    # One sweep at a time: a second one would reopen the gate when it finished.
    with _sweep_lock:
        return _sweep_when_idle(poll_seconds)


def unload_when_idle(backend, poll_seconds: float = 0.2, timeout: float = 10.0) -> bool:
    """Unload one backend once its own calls finish; new calls to it wait meanwhile.

    Other backends keep running and stay loaded. Blocks, so call it off the
    event loop. A backend still busy after ``timeout`` seconds is in use by
    someone else and stays loaded. Returns whether it unloaded anything.
    """
    key = id(backend)
    deadline = time.monotonic() + timeout
    # Close the gate only once the backend is idle: an admitted call may still
    # make nested model calls (transcribe -> load_model_async) and must finish.
    while True:
        with _activity_lock:
            if key not in _unloading and not _active_by_backend.get(key):
                _unloading.add(key)
                break
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_seconds)
    try:
        if not backend.is_loaded():
            return False
        backend.unload_model()
        return True
    finally:
        with _activity_lock:
            _unloading.discard(key)


def _sweep_when_idle(poll_seconds: float) -> list[str]:
    global _sweeping
    from ..utils.cache import clear_voice_prompt_memory_cache

    while True:
        with _activity_lock:
            if _active_calls == 0:
                _sweeping = True
                break
        time.sleep(poll_seconds)

    try:
        with _tts_backends_lock:
            tts_backends = list(_tts_backends.values())
        with _llm_backends_lock:
            llm_backends = list(_llm_backends.values())
        candidates = [*tts_backends, _tts_backend, _stt_backend, *llm_backends]

        unloaded: list[str] = []
        seen: set[int] = set()
        for backend in candidates:
            if backend is None or id(backend) in seen:
                continue
            seen.add(id(backend))
            try:
                if not backend.is_loaded():
                    continue
                if backend in tts_backends or backend is _tts_backend:
                    clear_voice_prompt_memory_cache()
                backend.unload_model()
                unloaded.append(type(backend).__name__)
            except Exception as exc:
                logger.warning("Could not unload %s: %s", type(backend).__name__, exc)
        return unloaded
    finally:
        with _activity_lock:
            _sweeping = False


def check_model_loaded(config: ModelConfig) -> bool:
    """Check if a model is currently loaded."""
    from . import get_tts_backend_for_engine
    from ..services import tts, transcribe

    try:
        if config.engine in STT_ENGINES:
            return stt_model_loaded(transcribe.get_whisper_model(), config.model_size)

        if config.engine == "qwen_llm":
            backend = get_llm_backend_for_engine("qwen_llm")
            loaded_size = getattr(backend, "_current_model_size", None) or getattr(backend, "model_size", None)
            return backend.is_loaded() and loaded_size == config.model_size

        if config.engine == "qwen":
            tts_model = tts.get_tts_model()
            loaded_size = getattr(tts_model, "_current_model_size", None) or getattr(tts_model, "model_size", None)
            return tts_model.is_loaded() and loaded_size == config.model_size

        if config.engine in ("qwen_custom_voice", "tada"):
            backend = get_tts_backend_for_engine(config.engine)
            loaded_size = getattr(backend, "_current_model_size", None) or getattr(backend, "model_size", None)
            return backend.is_loaded() and loaded_size == config.model_size

        backend = get_tts_backend_for_engine(config.engine)
        return backend.is_loaded()
    except Exception:
        return False


def get_model_load_func(config: ModelConfig):
    """Return a callable that loads/downloads the model."""
    from . import get_tts_backend_for_engine
    from ..services import tts, transcribe

    if config.engine in STT_ENGINES:
        return lambda: transcribe.get_whisper_model().load_model(config.model_size)

    if config.engine == "qwen":
        return lambda: tts.get_tts_model().load_model(config.model_size)

    if config.engine == "qwen_custom_voice":
        return lambda: get_tts_backend_for_engine(config.engine).load_model(config.model_size)

    if config.engine == "qwen_llm":
        return lambda: get_llm_backend_for_engine("qwen_llm").load_model(config.model_size)

    return lambda: get_tts_backend_for_engine(config.engine).load_model()


def get_existing_tts_backend(engine: str = "qwen") -> Optional[TTSBackend]:
    """The TTS backend for ``engine`` if one was already created, without creating it.

    Creating a backend resolves its device, which can wait on a running
    accelerator self-test; status endpoints must not do that.
    """
    return _tts_backends.get(engine)


def get_tts_backend() -> TTSBackend:
    """
    Get or create the default (Qwen) TTS backend instance based on platform.

    Returns:
        TTS backend instance (MLX or PyTorch)
    """
    return get_tts_backend_for_engine("qwen")


def get_tts_backend_for_engine(engine: str) -> TTSBackend:
    """
    Get or create a TTS backend for the given engine.

    Args:
        engine: Engine name (e.g. "qwen", "luxtts", "chatterbox", "chatterbox_turbo")

    Returns:
        TTS backend instance
    """
    global _tts_backends

    # Fast path: check without lock
    if engine in _tts_backends:
        return _tts_backends[engine]

    # Slow path: create with lock to avoid duplicate instantiation
    with _tts_backends_lock:
        # Double-check after acquiring lock
        if engine in _tts_backends:
            return _tts_backends[engine]

        if engine == "qwen":
            backend_type = get_backend_type()
            if backend_type == "mlx":
                from .mlx_backend import MLXTTSBackend

                backend = MLXTTSBackend()
            else:
                from .pytorch_backend import PyTorchTTSBackend

                backend = PyTorchTTSBackend()
        elif engine == "luxtts":
            from .luxtts_backend import LuxTTSBackend

            backend = LuxTTSBackend()
        elif engine == "chatterbox":
            # Same split the qwen engine already makes: on Apple Silicon the MLX/Metal
            # port renders 7-9x faster than the CPU-pinned PyTorch path.
            if get_backend_type() == "mlx":
                from .chatterbox_mlx_backend import ChatterboxMLXTTSBackend

                backend = ChatterboxMLXTTSBackend()
            else:
                from .chatterbox_backend import ChatterboxTTSBackend

                backend = ChatterboxTTSBackend()
        elif engine == "chatterbox_turbo":
            from .chatterbox_turbo_backend import ChatterboxTurboTTSBackend

            backend = ChatterboxTurboTTSBackend()
        elif engine == "tada":
            from .hume_backend import HumeTadaBackend

            backend = HumeTadaBackend()
        elif engine == "kokoro":
            from .kokoro_backend import KokoroTTSBackend

            backend = KokoroTTSBackend()
        elif engine == "omnivoice":
            from .omnivoice_backend import OmniVoiceBackend

            backend = OmniVoiceBackend()
        elif engine == "qwen_custom_voice":
            from .qwen_custom_voice_backend import QwenCustomVoiceBackend

            backend = QwenCustomVoiceBackend()
        elif engine == "qwen_voice_design":
            from .qwen_voice_design_backend import QwenVoiceDesignBackend

            backend = QwenVoiceDesignBackend()
        elif engine == "zonos3" and is_tts_engine_enabled(engine):
            from .zonos3_backend import Zonos3Backend

            backend = Zonos3Backend()
        else:
            raise ValueError(f"Unknown TTS engine: {engine}. Supported: {list(enabled_tts_engines())}")

        _tts_backends[engine] = _track_activity(backend)
        return backend


def get_stt_backend() -> STTBackend:
    """
    Get or create STT backend instance based on platform.

    Returns:
        STT backend instance (MLX or PyTorch)
    """
    global _stt_backend

    with _stt_backend_lock:
        if _stt_backend is None:
            _stt_backend = _make_stt_backend()
    return _stt_backend


def _make_stt_backend() -> STTBackend:
    """Whisper and Parakeet behind one router that dispatches on the model id."""
    if get_backend_type() == "mlx":
        from .mlx_backend import MLXSTTBackend
        from .parakeet_backend import ParakeetMLXBackend

        return _track_activity(STTRouter(MLXSTTBackend(), ParakeetMLXBackend))
    from .parakeet_backend import ParakeetONNXBackend
    from .pytorch_backend import PyTorchSTTBackend

    return _track_activity(STTRouter(PyTorchSTTBackend(), ParakeetONNXBackend))


def stt_model_loaded(stt, model_size: str) -> bool:
    """Whether *model_size* is the model resident in *stt* right now."""
    if isinstance(stt, STTRouter):
        return stt.is_model_loaded(model_size)
    return stt.is_loaded() and getattr(stt, "model_size", None) == model_size


def set_llm_config(
    endpoint: Optional[str],
    model: Optional[str],
    api_key: Optional[str],
) -> None:
    """Update the runtime custom-LLM endpoint config atomically.

    Called from the settings service whenever the user writes to the
    ``custom_llm_endpoint`` / ``custom_llm_model`` / ``custom_llm_api_key``
    fields, and once on startup with the persisted row. Passing empty
    strings or ``None`` clears the config and reverts subsequent
    ``get_llm_backend()`` calls to the built-in Qwen3 path.

    The write, the change detection, and the cache invalidation all run
    under ``_llm_backends_lock`` so a concurrent ``get_llm_backend()``
    can't sample the endpoint/model/key mid-update and end up talking
    to a stale URL with fresh credentials (or vice versa).
    """
    global _custom_llm_endpoint, _custom_llm_model, _custom_llm_api_key
    endpoint = endpoint or None
    model = model or None
    api_key = api_key or None
    with _llm_backends_lock:
        changed = (
            endpoint != _custom_llm_endpoint
            or model != _custom_llm_model
            or api_key != _custom_llm_api_key
        )
        _custom_llm_endpoint = endpoint
        _custom_llm_model = model
        _custom_llm_api_key = api_key
        if changed:
            _llm_backends.pop(_OPENAI_COMPAT_CACHE_KEY, None)


def get_llm_backend() -> LLMBackend:
    """Get or create the active LLM backend.

    When a custom OpenAI-compatible endpoint has been configured via
    ``set_llm_config()``, returns an ``OpenAICompatLLMBackend`` targeting
    that endpoint; otherwise falls back to the platform-specific Qwen3
    backend (MLX on Apple Silicon, PyTorch elsewhere).

    The config snapshot, cache lookup, and (if needed) backend
    construction all happen inside ``_llm_backends_lock`` so a request
    can't race a ``set_llm_config()`` write and end up talking to a
    prior endpoint using fresh credentials, or the reverse.
    """
    from .openai_compat_backend import OpenAICompatLLMBackend

    with _llm_backends_lock:
        endpoint = _custom_llm_endpoint
        model = _custom_llm_model
        api_key = _custom_llm_api_key
        if endpoint and model:
            cached = _llm_backends.get(_OPENAI_COMPAT_CACHE_KEY)
            if cached is not None:
                return cached
            backend = OpenAICompatLLMBackend(
                endpoint=endpoint,
                model=model,
                api_key=api_key,
            )
            _llm_backends[_OPENAI_COMPAT_CACHE_KEY] = backend
            return backend

    # No custom config — hand off to the Qwen dispatch. ``get_llm_backend_for_engine``
    # reuses this exact ``_llm_backends_lock`` (see its body below), and
    # ``threading.Lock`` is non-reentrant, so this call MUST run after the
    # ``with`` block above has released the lock — nesting it inside would
    # self-deadlock the calling thread. Doing it here also means a slow
    # model load doesn't block concurrent ``set_llm_config()`` writes.
    return get_llm_backend_for_engine("qwen_llm")


def get_llm_backend_for_engine(engine: str) -> LLMBackend:
    """Get or create an LLM backend for the given engine."""
    global _llm_backends

    if engine in _llm_backends:
        return _llm_backends[engine]

    with _llm_backends_lock:
        if engine in _llm_backends:
            return _llm_backends[engine]

        if engine == "qwen_llm":
            backend_type = get_backend_type()
            if backend_type == "mlx":
                from .qwen_llm_backend import MLXQwenLLMBackend

                backend = MLXQwenLLMBackend()
            else:
                from .qwen_llm_backend import PyTorchQwenLLMBackend

                backend = PyTorchQwenLLMBackend()
        else:
            raise ValueError(f"Unknown LLM engine: {engine}. Supported: {list(LLM_ENGINES.keys())}")

        _llm_backends[engine] = _track_activity(backend)
        return backend


def reset_backends():
    """Reset backend instances (useful for testing)."""
    global _tts_backend, _tts_backends, _stt_backend, _llm_backends
    global _custom_llm_endpoint, _custom_llm_model, _custom_llm_api_key
    _tts_backend = None
    _tts_backends.clear()
    _stt_backend = None
    _llm_backends.clear()
    _custom_llm_endpoint = None
    _custom_llm_model = None
    _custom_llm_api_key = None
