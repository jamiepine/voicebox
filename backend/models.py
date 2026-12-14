"""
Pydantic models for request/response validation.
"""

from pydantic import BaseModel, Field, model_validator
from typing import Any, Literal, Optional, List
from datetime import datetime

from .utils.transcript import TranscriptSegment
from .utils.capture_chords import (
    default_push_to_talk_chord,
    default_toggle_to_talk_chord,
)

GenerationSource = Literal["mcp", "rest", "manual", "import", "personality_speak", "dub"]


# Languages a capture retranscription may name: the voice-profile languages plus
# the rest of Parakeet's 25 (Whisper transcribes all of them).
STT_LANGUAGE_PATTERN = (
    "^(zh|en|ja|ko|de|fr|ru|pt|es|it|he|ar|da|el|fi|hi|ms|nl|no|pl|sv|sw|tr"
    "|bg|cs|et|hr|hu|lt|lv|mt|ro|sk|sl|uk)$"
)


class VoiceProfileCreate(BaseModel):
    """Request model for creating a voice profile."""

    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=500)
    language: str = Field(
        default="en", pattern="^(zh|en|ja|ko|de|fr|ru|pt|es|it|he|ar|da|el|fi|hi|ms|nl|no|pl|sv|sw|tr)$"
    )
    voice_type: Optional[str] = Field(default="cloned", pattern="^(cloned|preset|designed)$")
    preset_engine: Optional[str] = Field(None, max_length=50)
    preset_voice_id: Optional[str] = Field(None, max_length=100)
    design_prompt: Optional[str] = Field(None, max_length=2000)
    default_engine: Optional[str] = Field(None, max_length=50)
    default_model_size: Optional[str] = Field(None, max_length=20)
    personality: Optional[str] = Field(None, max_length=2000)


class VoiceProfileResponse(BaseModel):
    """Response model for voice profile."""

    id: str
    name: str
    description: Optional[str]
    language: str
    avatar_path: Optional[str] = None
    effects_chain: Optional[List["EffectConfig"]] = None
    voice_type: str = "cloned"
    preset_engine: Optional[str] = None
    preset_voice_id: Optional[str] = None
    design_prompt: Optional[str] = None
    default_engine: Optional[str] = None
    default_model_size: Optional[str] = None
    personality: Optional[str] = None
    generation_count: int = 0
    sample_count: int = 0
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class ProfileSampleCreate(BaseModel):
    """Request model for adding a sample to a profile."""

    reference_text: str = Field(..., min_length=1, max_length=1000)


class DescribeVoiceRequest(BaseModel):
    """A voice description to read into attributes without saving anything."""

    description: str = Field(..., max_length=2000)


class ProfileSampleUpdate(BaseModel):
    """Request model for updating a profile sample."""

    reference_text: str = Field(..., min_length=1, max_length=1000)


class ProfileSampleResponse(BaseModel):
    """Response model for profile sample."""

    id: str
    profile_id: str
    audio_path: str
    reference_text: str

    class Config:
        from_attributes = True


TTS_LANGUAGE_PATTERN = "^(zh|en|ja|ko|de|fr|ru|pt|es|it|he|ar|da|el|fi|hi|ms|nl|no|pl|sl|sv|sw|tr)$"
TTS_ENGINE_PATTERN = (
    "^(qwen|qwen_custom_voice|qwen_voice_design|luxtts|chatterbox|chatterbox_turbo|tada|kokoro|omnivoice|zonos3)$"
)


class GenerationRequest(BaseModel):
    """Request model for voice generation."""

    profile_id: str
    text: str = Field(..., min_length=1, max_length=50000)
    language: str = Field(default="en", pattern=TTS_LANGUAGE_PATTERN)
    seed: Optional[int] = Field(None, ge=0)
    model_size: Optional[str] = Field(default="1.7B", pattern="^(1\\.7B|0\\.6B|1B|3B)$")
    instruct: Optional[str] = Field(None, max_length=500)
    engine: Optional[str] = Field(default=None, pattern=TTS_ENGINE_PATTERN)
    personality: bool = Field(
        default=False,
        description="When true and the profile has a personality prompt, the input text is rewritten in-character before TTS.",
    )
    max_chunk_chars: int = Field(
        default=800, ge=100, le=5000, description="Max characters per chunk for long text splitting"
    )
    crossfade_ms: int = Field(
        default=50, ge=0, le=500, description="Crossfade duration in ms between chunks (0 for hard cut)"
    )
    normalize: bool = Field(default=True, description="Normalize output audio volume")
    require_downloaded: bool = Field(
        default=False,
        description=(
            "Return 409 instead of downloading when the model isn't on disk. "
            "The app sets this so a missing model is shown, never fetched silently."
        ),
    )
    effects_chain: Optional[List["EffectConfig"]] = Field(
        None, description="Effects chain to apply after generation (overrides profile default)"
    )
    loudness_lufs: Optional[float] = Field(
        None,
        ge=-40.0,
        le=-5.0,
        description=(
            "Integrated loudness target in LUFS (e.g. -14 for short-form video, -16 for podcasts), "
            "with true peaks limited to -1 dBTP. Replaces the default volume normalization when set."
        ),
    )


AlignmentMode = Literal["auto", "recognized", "estimated"]
MAX_DIALOGUE_CHARS = 20000
STT_MODEL_PATTERN = "^(base|small|medium|large|turbo|parakeet-v3)$"


class TimedGenerationRequest(GenerationRequest):
    """Request model for speech with word timestamps."""

    alignment: AlignmentMode = Field(
        default="auto",
        description=(
            "How words are timed: 'recognized' runs local speech recognition on the take, 'estimated' "
            "spreads the words over the speech by length, 'auto' recognizes when the model is "
            "downloaded and estimates otherwise. Never downloads a model."
        ),
    )
    stt_model: str | None = Field(
        None, pattern=STT_MODEL_PATTERN, description="Speech recognition model for alignment (default: Whisper default)"
    )


class TimedWordResponse(BaseModel):
    """One spoken word with its start and end time in seconds."""

    word: str
    start: float
    end: float


class TimedSpeechResponse(BaseModel):
    """Generated audio (base64) with the time of every word."""

    audio_base64: str
    media_type: str = "audio/wav"
    sample_rate: int
    duration: float
    text: str
    words: list[TimedWordResponse]
    alignment: Literal["recognized", "estimated"]
    stt_model: str | None = None
    loudness_lufs: float | None = None


class DialogueLine(BaseModel):
    """One line of a dialogue, spoken by one voice profile."""

    profile_id: str
    text: str = Field(..., min_length=1, max_length=5000)
    language: str | None = Field(
        default=None, pattern=TTS_LANGUAGE_PATTERN, description="Overrides the dialogue's language for this line"
    )
    engine: str | None = Field(default=None, pattern=TTS_ENGINE_PATTERN)
    instruct: str | None = Field(None, max_length=500)


class DialogueRequest(BaseModel):
    """Request model for several voices taking turns in one recording."""

    lines: list[DialogueLine] = Field(..., min_length=1, max_length=100)
    language: str = Field(default="en", pattern=TTS_LANGUAGE_PATTERN)
    gap_ms: int = Field(default=300, ge=0, le=5000, description="Silence between lines in milliseconds")
    seed: int | None = Field(None, ge=0)
    normalize: bool = Field(default=True, description="Normalize each line's volume so the voices match")
    loudness_lufs: float | None = Field(
        None, ge=-40.0, le=-5.0, description="Integrated loudness target in LUFS for the whole recording"
    )
    timestamps: bool = Field(default=False, description="Also return the time of every word")
    alignment: AlignmentMode = "auto"
    stt_model: str | None = Field(None, pattern=STT_MODEL_PATTERN)

    @model_validator(mode="after")
    def _limit_total_text(self):
        total = sum(len(line.text) for line in self.lines)
        if total > MAX_DIALOGUE_CHARS:
            raise ValueError(f"Dialogue text is {total} characters; the limit is {MAX_DIALOGUE_CHARS}")
        return self


class DialogueLineTiming(BaseModel):
    """Where a dialogue line sits in the recording."""

    index: int
    profile_id: str
    text: str
    start: float
    end: float
    words: list[TimedWordResponse] | None = None


class DialogueResponse(BaseModel):
    """The dialogue recording (base64) with the span of every line."""

    audio_base64: str
    media_type: str = "audio/wav"
    sample_rate: int
    duration: float
    lines: list[DialogueLineTiming]
    alignment: Literal["recognized", "estimated"] | None = None
    stt_model: str | None = None
    loudness_lufs: float | None = None


class GenerationResponse(BaseModel):
    """Response model for voice generation."""

    id: str
    profile_id: str
    text: str
    language: str
    audio_path: Optional[str] = None
    duration: Optional[float] = None
    seed: Optional[int] = None
    instruct: Optional[str] = None
    engine: Optional[str] = "qwen"
    model_size: Optional[str] = None
    status: str = "completed"
    error: Optional[str] = None
    is_favorited: bool = False
    source: GenerationSource = "manual"
    created_at: datetime
    versions: Optional[List["GenerationVersionResponse"]] = None
    active_version_id: Optional[str] = None

    class Config:
        from_attributes = True


class HistoryQuery(BaseModel):
    """Query model for generation history."""

    profile_id: Optional[str] = None
    search: Optional[str] = None
    limit: int = Field(default=50, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class HistoryResponse(BaseModel):
    """Response model for history entry (includes profile name)."""

    id: str
    profile_id: str
    profile_name: str
    text: str
    language: str
    audio_path: Optional[str] = None
    duration: Optional[float] = None
    seed: Optional[int] = None
    instruct: Optional[str] = None
    engine: Optional[str] = "qwen"
    model_size: Optional[str] = None
    status: str = "completed"
    error: Optional[str] = None
    is_favorited: bool = False
    created_at: datetime
    versions: Optional[List["GenerationVersionResponse"]] = None
    active_version_id: Optional[str] = None
    # How long the last successful run took, in seconds.
    generation_seconds: Optional[float] = None
    # Sample rate of the rendered audio in Hz.
    sample_rate: Optional[int] = None
    # Jobs ahead of this one in the generation queue; 0 while running.
    queue_position: Optional[int] = None

    class Config:
        from_attributes = True


class HistoryListResponse(BaseModel):
    """Response model for history list."""

    items: List[HistoryResponse]
    total: int


class TranscriptionRequest(BaseModel):
    """Request model for audio transcription."""

    language: Optional[str] = Field(None, pattern="^(zh|en|ja|ko|de|fr|ru|pt|es|it|he|ar|da|el|fi|hi|ms|nl|no|pl|sv|sw|tr)$")
    model: Optional[str] = Field(None, pattern="^(base|small|medium|large|turbo|parakeet-v3)$")


class TranscriptionResponse(BaseModel):
    """Response model for transcription.

    ``segments`` and ``language`` are filled only when the request asked for
    ``timestamps=segments`` or ``timestamps=words``.
    """

    text: str
    duration: float
    language: Optional[str] = None
    segments: Optional[List[TranscriptSegment]] = None


class RefinementFlagsModel(BaseModel):
    """Boolean toggles that drive the refinement prompt builder."""

    smart_cleanup: bool = True
    self_correction: bool = True
    preserve_technical: bool = True


class CaptureResponse(BaseModel):
    """Response model for a capture."""

    id: str
    audio_path: str
    source: str
    language: Optional[str] = None
    duration_ms: Optional[int] = None
    transcript_raw: str
    transcript_refined: Optional[str] = None
    stt_model: Optional[str] = None
    llm_model: Optional[str] = None
    refinement_flags: Optional[RefinementFlagsModel] = None
    has_timestamps: bool = False
    created_at: datetime

    class Config:
        from_attributes = True


class CaptureListResponse(BaseModel):
    """Response model for paginated capture list."""

    items: List[CaptureResponse]
    total: int


class CaptureCreateResponse(CaptureResponse):
    """
    Response model for ``POST /captures``.

    Adds ``auto_refine`` and ``allow_auto_paste`` — the server-side settings
    captured at the moment the capture was created. The client reads these to
    decide whether to chain a refinement request and whether to fire the
    synthetic-paste pipeline, so it doesn't need a synced local copy of the
    capture_settings table across sibling Tauri webviews.
    """

    auto_refine: bool
    allow_auto_paste: bool


class CaptureRefineRequest(BaseModel):
    """Request to refine a capture's transcript via the LLM."""

    flags: Optional[RefinementFlagsModel] = None
    model_size: Optional[str] = Field(default=None, pattern="^(0\\.6B|1\\.7B|4B)$")


class CaptureRetranscribeRequest(BaseModel):
    """Request to re-run STT on a capture's audio with a different model."""

    model: Optional[str] = Field(None, pattern="^(base|small|medium|large|turbo|parakeet-v3)$")
    language: Optional[str] = Field(None, pattern=STT_LANGUAGE_PATTERN)


class CaptureSettingsResponse(BaseModel):
    """Server-persisted defaults for the capture / refine flow."""

    stt_model: str = Field(default="turbo", pattern="^(base|small|medium|large|turbo|parakeet-v3)$")
    language: str = Field(default="auto")
    auto_refine: bool = True
    llm_model: str = Field(default="0.6B", pattern="^(0\\.6B|1\\.7B|4B)$")
    smart_cleanup: bool = True
    self_correction: bool = True
    preserve_technical: bool = True
    allow_auto_paste: bool = True
    default_playback_voice_id: Optional[str] = None
    hotkey_enabled: bool = False
    chord_push_to_talk_keys: List[str] = Field(
        default_factory=default_push_to_talk_chord
    )
    chord_toggle_to_talk_keys: List[str] = Field(
        default_factory=default_toggle_to_talk_chord
    )
    custom_llm_endpoint: Optional[str] = None
    custom_llm_model: Optional[str] = None
    # Provider credential — write-only. The response reports whether one is
    # configured but never echoes the value, so the settings API can't be
    # used to exfiltrate stored keys and the frontend can't rehydrate them
    # into React state where a browser cache could pick them up.
    custom_llm_api_key_configured: bool = False

    @model_validator(mode="before")
    @classmethod
    def _mask_custom_llm_api_key(cls, data: Any) -> Any:
        """Replace the raw ``custom_llm_api_key`` with a boolean ``_configured`` flag.

        Runs before field validation so the stored credential is never
        materialised on a Response instance, even in memory. Accepts both
        SQLAlchemy ORM rows (``from_attributes=True`` path) and plain dicts
        so tests that construct the model directly get the same treatment.
        """
        if isinstance(data, dict):
            raw_key = data.pop("custom_llm_api_key", None)
            data.setdefault("custom_llm_api_key_configured", bool(raw_key))
            return data
        # ORM row — build a snapshot dict, drop the secret, and hand the
        # rest to Pydantic. ``from_attributes`` won't reach the raw
        # attribute anymore because the returned dict wins.
        columns = getattr(getattr(data, "__table__", None), "columns", None)
        if columns is None:
            return data
        snapshot = {c.name: getattr(data, c.name, None) for c in columns}
        raw_key = snapshot.pop("custom_llm_api_key", None)
        snapshot["custom_llm_api_key_configured"] = bool(raw_key)
        return snapshot

    class Config:
        from_attributes = True


class CaptureSettingsUpdate(BaseModel):
    """Partial update for capture settings — every field is optional."""

    stt_model: Optional[str] = Field(default=None, pattern="^(base|small|medium|large|turbo|parakeet-v3)$")
    language: Optional[str] = None
    auto_refine: Optional[bool] = None
    llm_model: Optional[str] = Field(default=None, pattern="^(0\\.6B|1\\.7B|4B)$")
    smart_cleanup: Optional[bool] = None
    self_correction: Optional[bool] = None
    preserve_technical: Optional[bool] = None
    allow_auto_paste: Optional[bool] = None
    default_playback_voice_id: Optional[str] = None
    hotkey_enabled: Optional[bool] = None
    chord_push_to_talk_keys: Optional[List[str]] = Field(default=None, min_length=1, max_length=6)
    chord_toggle_to_talk_keys: Optional[List[str]] = Field(default=None, min_length=1, max_length=6)
    custom_llm_endpoint: Optional[str] = None
    custom_llm_model: Optional[str] = None
    custom_llm_api_key: Optional[str] = None


class GenerationSettingsResponse(BaseModel):
    """Server-persisted defaults for the generation flow."""

    max_chunk_chars: int = Field(default=800, ge=100, le=5000)
    crossfade_ms: int = Field(default=50, ge=0, le=500)
    normalize_audio: bool = True
    autoplay_on_generate: bool = True
    device_preference: str = "auto"

    class Config:
        from_attributes = True


class GenerationSettingsUpdate(BaseModel):
    """Partial update for generation settings — every field is optional."""

    max_chunk_chars: Optional[int] = Field(default=None, ge=100, le=5000)
    crossfade_ms: Optional[int] = Field(default=None, ge=0, le=500)
    normalize_audio: Optional[bool] = None
    autoplay_on_generate: Optional[bool] = None
    device_preference: Optional[str] = Field(default=None, pattern="^(auto|cpu|cuda|xpu|directml|mps|mlx)$")


class MCPClientBindingResponse(BaseModel):
    """Per-MCP-client voice binding — what voice / engine the server should
    use when a given client_id calls voicebox_speak without args, plus an
    opt-in personality-rewrite default."""

    client_id: str
    label: Optional[str] = None
    profile_id: Optional[str] = None
    default_engine: Optional[str] = Field(
        None,
        pattern="^(qwen|qwen_custom_voice|qwen_voice_design|luxtts|chatterbox|chatterbox_turbo|tada|kokoro|omnivoice|zonos3)$",
    )
    default_personality: bool = False
    last_seen_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class MCPClientBindingUpsert(BaseModel):
    """Create or update a binding. Matched by ``client_id``."""

    client_id: str = Field(..., min_length=1, max_length=64)
    label: Optional[str] = Field(None, max_length=128)
    profile_id: Optional[str] = None
    default_engine: Optional[str] = Field(
        None,
        pattern="^(qwen|qwen_custom_voice|qwen_voice_design|luxtts|chatterbox|chatterbox_turbo|tada|kokoro|omnivoice|zonos3)$",
    )
    default_personality: bool = False


class MCPClientBindingListResponse(BaseModel):
    items: List[MCPClientBindingResponse]


class SpeakRequest(BaseModel):
    """Body for POST /speak — non-MCP REST surface that mirrors voicebox_speak."""

    text: str = Field(..., min_length=1, max_length=10000)
    profile: Optional[str] = Field(
        None,
        description="Voice profile name or id. Falls back to per-client binding, then default.",
    )
    engine: Optional[str] = Field(
        None,
        pattern="^(qwen|qwen_custom_voice|qwen_voice_design|luxtts|chatterbox|chatterbox_turbo|tada|kokoro|omnivoice|zonos3)$",
    )
    personality: Optional[bool] = Field(
        None,
        description="When true and the profile has a personality prompt, the input text is rewritten in-character before TTS. When null, the per-client binding's default_personality flag decides.",
    )
    language: Optional[str] = Field(
        None,
        pattern="^(zh|en|ja|ko|de|fr|ru|pt|es|it|he|ar|da|el|fi|hi|ms|nl|no|pl|sv|sw|tr)$",
    )


class LLMGenerateRequest(BaseModel):
    """Request model for LLM text generation."""

    prompt: str = Field(..., min_length=1, max_length=50000)
    system: Optional[str] = Field(None, max_length=4000)
    model_size: Optional[str] = Field(default="0.6B", pattern="^(0\\.6B|1\\.7B|4B)$")
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # Few-shot (user, assistant) pairs prepended as real chat turns.
    # Used by the refinement service to pin tricky rules (imperatives
    # staying imperatives, technical-term punctuation) that small models
    # lose when the examples live inline in the system prompt.
    examples: Optional[List[List[str]]] = Field(default=None, max_length=8)


class LLMGenerateResponse(BaseModel):
    """Response model for LLM text generation."""

    text: str
    model_size: str


# ── Profile personality endpoint ──────────────────────────────────────
# The sole standalone personality endpoint is ``/profiles/{id}/compose``,
# which produces a fresh in-character utterance the UI drops into the
# generate textarea. Rewrite is now reached via ``/generate`` with
# ``personality=true``.


class PersonalityTextResponse(BaseModel):
    """Response returned by the ``/profiles/{id}/compose`` endpoint."""

    text: str
    model_size: str


class ModelReadiness(BaseModel):
    """Per-model entry in the dictation readiness checklist.

    ``model_name`` is the canonical id used by ``POST /models/download`` so the
    frontend can wire a one-click "Download" button without a second lookup.
    ``size`` is the user's chosen variant (e.g. "turbo", "0.6B"); ``display_name``
    is what the checklist row should show ("Whisper Turbo").
    """

    ready: bool
    model_name: str
    display_name: str
    size: str
    size_mb: Optional[int] = None


class CaptureReadinessResponse(BaseModel):
    """Backend gates that must be green before the global hotkey will fire.

    The frontend combines this with its own TCC permission checks (input
    monitoring, accessibility) into the full dictation readiness checklist.
    Hotkey-enabled is the user's intent toggle and lives outside this struct.
    """

    stt: ModelReadiness
    llm: ModelReadiness


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str
    model_loaded: bool
    model_downloaded: Optional[bool] = None  # Whether model is cached/downloaded
    model_size: Optional[str] = None  # Current model size if loaded
    gpu_available: bool
    gpu_type: Optional[str] = None  # GPU type (CUDA, MPS, or None)
    vram_used_mb: Optional[float] = None
    backend_type: Optional[str] = None  # Backend type (mlx or pytorch)
    backend_variant: Optional[str] = None  # Binary variant (cpu, cuda, or rocm)
    supports_rocm: bool = False  # AMD GPU on Windows or Linux (/dev/kfd) — ROCm backend applicable
    gpu_compatibility_warning: Optional[str] = None  # Warning if GPU arch unsupported
    cloud_enabled: bool = False  # VOICEBOX_CLOUD_ENABLED — the app shows the Cloud section only when true
    accelerator: Optional["AcceleratorReport"] = None  # GPU self-test result, see services/accelerator


class AcceleratorWarning(BaseModel):
    code: str
    message: str


class AcceleratorDevice(BaseModel):
    kind: str  # cuda | rocm | xpu | directml | mps | mlx
    device: str  # the device id the self-test gates
    name: Optional[str] = None


class AcceleratorSelfTest(BaseModel):
    kind: str
    device: str
    name: Optional[str] = None
    status: str  # pending | passed | failed
    reason_code: Optional[str] = None
    reason: Optional[str] = None
    suggested_fix: Optional[str] = None
    duration_ms: Optional[float] = None
    details: dict = Field(default_factory=dict)
    warnings: List[AcceleratorWarning] = Field(default_factory=list)


class AcceleratorReport(BaseModel):
    """GPU self-test outcome: what exists, what was picked, and why."""

    available: List[AcceleratorDevice] = Field(default_factory=list)
    preference: str = "auto"
    preference_source: str = "default"  # default | settings | env | force_cpu_env
    selected: str = "cpu"
    selected_name: Optional[str] = None
    fallback_to_cpu: bool = False
    status: str  # not_run | pending | passed | failed | skipped
    reason_code: Optional[str] = None
    reason: Optional[str] = None
    suggested_fix: Optional[str] = None
    warnings: List[AcceleratorWarning] = Field(default_factory=list)
    self_tests: List[AcceleratorSelfTest] = Field(default_factory=list)
    checked_at: Optional[str] = None


class CapabilityReadiness(BaseModel):
    """One capability's readiness. Stable shape: see services/readiness.py."""

    id: Literal["speech", "dictation", "transcription", "writing_help"]
    label: str
    state: Literal["ready", "not_downloaded", "downloading", "loading", "needs_setup", "error"]
    engine: Optional[str] = None
    model_name: Optional[str] = None  # id for POST /models/download
    display_name: Optional[str] = None
    size_mb: Optional[int] = None  # expected download size
    progress: Optional[float] = None  # 0-100 while downloading, when known
    remote: bool = False  # served by a custom endpoint, nothing to download
    reason: Optional[str] = None  # one sentence for banners and disabled buttons
    fix: Optional[Literal["download", "retry", "choose_another"]] = None


class AcceleratorSummary(BaseModel):
    selected: str
    status: str
    fallback_to_cpu: bool = False
    reason: Optional[str] = None
    suggested_fix: Optional[str] = None


class ReadinessResponse(BaseModel):
    schema_version: int
    capabilities: List[CapabilityReadiness]
    accelerator: AcceleratorSummary


HealthResponse.model_rebuild()


class DirectoryCheck(BaseModel):
    """Health status for a single directory."""

    path: str
    exists: bool
    writable: bool
    error: Optional[str] = None


class FilesystemHealthResponse(BaseModel):
    """Response model for filesystem health check."""

    healthy: bool
    disk_free_mb: Optional[float] = None
    disk_total_mb: Optional[float] = None
    directories: List[DirectoryCheck]


class ModelStatus(BaseModel):
    """Response model for model status."""

    model_name: str
    display_name: str
    hf_repo_id: Optional[str] = None  # HuggingFace repository ID
    licence: Optional[str] = None  # Weights licence, e.g. "Apache-2.0"
    commercial_use: Optional[bool] = None  # Whether the licence permits commercial use
    downloaded: bool
    downloading: bool = False  # True if download is in progress
    size_mb: Optional[float] = None
    loaded: bool = False
    engine: Optional[str] = None
    available: bool = True
    unavailable_reason: Optional[str] = None


class ModelStatusListResponse(BaseModel):
    """Response model for model status list."""

    models: List[ModelStatus]


class ModelDownloadRequest(BaseModel):
    """Request model for triggering model download."""

    model_name: str


class ModelLoadRequest(BaseModel):
    """Request model for loading or unloading a model by name.

    ``model_name`` is one of the ids returned by ``GET /models/status``
    (e.g. ``"kokoro"``, ``"qwen-tts-0.6B"``, ``"whisper-turbo"``).
    ``model_size`` is the legacy Qwen-only selector, kept so existing
    ``POST /models/load?model_size=0.6B`` callers keep working.
    """

    model_name: Optional[str] = None
    model_size: Optional[str] = None


class ModelMigrateRequest(BaseModel):
    """Request model for migrating models to a new directory."""

    destination: str


class ActiveDownloadTask(BaseModel):
    """Response model for active download task."""

    model_name: str
    status: str
    started_at: datetime
    error: Optional[str] = None
    progress: Optional[float] = None  # 0-100 percentage
    current: Optional[int] = None  # bytes downloaded
    total: Optional[int] = None  # total bytes
    filename: Optional[str] = None  # current file being downloaded


class ActiveGenerationTask(BaseModel):
    """Response model for active generation task."""

    task_id: str
    profile_id: str
    text_preview: str
    started_at: datetime


class ActiveTasksResponse(BaseModel):
    """Response model for active tasks."""

    downloads: List[ActiveDownloadTask]
    generations: List[ActiveGenerationTask]


class AudioChannelCreate(BaseModel):
    """Request model for creating an audio channel."""

    name: str = Field(..., min_length=1, max_length=100)
    device_ids: List[str] = Field(default_factory=list)


class AudioChannelUpdate(BaseModel):
    """Request model for updating an audio channel."""

    name: Optional[str] = Field(None, min_length=1, max_length=100)
    device_ids: Optional[List[str]] = None


class AudioChannelResponse(BaseModel):
    """Response model for audio channel."""

    id: str
    name: str
    is_default: bool
    device_ids: List[str]
    created_at: datetime

    class Config:
        from_attributes = True


class ChannelVoiceAssignment(BaseModel):
    """Request model for assigning voices to a channel."""

    profile_ids: List[str]


class ProfileChannelAssignment(BaseModel):
    """Request model for assigning channels to a profile."""

    channel_ids: List[str]


class StoryCreate(BaseModel):
    """Request model for creating a story."""

    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=500)


class StoryResponse(BaseModel):
    """Response model for story (list view)."""

    id: str
    name: str
    description: Optional[str]
    created_at: datetime
    updated_at: datetime
    item_count: int = 0

    class Config:
        from_attributes = True


class StoryItemDetail(BaseModel):
    """Detail model for story item with generation info."""

    id: str
    story_id: str
    generation_id: str
    version_id: Optional[str] = None
    start_time_ms: int
    track: int = 0
    trim_start_ms: int = 0
    trim_end_ms: int = 0
    created_at: datetime
    # Generation details
    profile_id: str
    profile_name: str
    text: str
    language: str
    audio_path: str
    duration: float
    seed: Optional[int]
    instruct: Optional[str]
    engine: Optional[str] = None
    volume: float = 1.0
    generation_created_at: datetime
    # Versions available for this generation
    versions: Optional[List["GenerationVersionResponse"]] = None
    active_version_id: Optional[str] = None

    class Config:
        from_attributes = True


class StoryDetailResponse(BaseModel):
    """Response model for story with items."""

    id: str
    name: str
    description: Optional[str]
    created_at: datetime
    updated_at: datetime
    items: List[StoryItemDetail] = []

    class Config:
        from_attributes = True


class StoryItemCreate(BaseModel):
    """Request model for adding a generation to a story."""

    generation_id: str
    start_time_ms: Optional[int] = None  # If not provided, will be calculated automatically
    track: Optional[int] = 0  # Track number (0 = main track)


class StoryItemUpdateTime(BaseModel):
    """Request model for updating a story item's timecode."""

    generation_id: str
    start_time_ms: int = Field(..., ge=0)


class StoryItemBatchUpdate(BaseModel):
    """Request model for batch updating story item timecodes."""

    updates: List[StoryItemUpdateTime]


class StoryItemReorder(BaseModel):
    """Request model for reordering story items."""

    generation_ids: List[str] = Field(..., min_length=1)


class StoryItemMove(BaseModel):
    """Request model for moving a story item (position and/or track)."""

    start_time_ms: int = Field(..., ge=0)
    track: int = 0


class StoryItemTrim(BaseModel):
    """Request model for trimming a story item."""

    trim_start_ms: int = Field(..., ge=0)
    trim_end_ms: int = Field(..., ge=0)


class StoryItemSplit(BaseModel):
    """Request model for splitting a story item."""

    split_time_ms: int = Field(..., ge=0)  # Time within the clip to split at (relative to clip start)


class StoryItemVersionUpdate(BaseModel):
    """Request model for setting a story item's pinned version."""

    version_id: Optional[str] = None  # null = use generation default


class StoryItemVolumeUpdate(BaseModel):
    """Request model for adjusting a story item's playback volume.

    Linear gain. ``1.0`` is the original level, ``0.0`` is silent. Capped
    above 1.0 so a too-aggressive boost can't blow out the mix or clip
    the export.
    """

    volume: float = Field(..., ge=0.0, le=2.0)


class EffectConfig(BaseModel):
    """A single effect in an effects chain."""

    type: str
    enabled: bool = True
    params: dict = Field(default_factory=dict)


class EffectsChain(BaseModel):
    """An ordered list of effects to apply."""

    effects: List[EffectConfig] = Field(default_factory=list)


class EffectPresetCreate(BaseModel):
    """Request model for creating an effect preset."""

    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=500)
    effects_chain: List[EffectConfig]


class EffectPresetUpdate(BaseModel):
    """Request model for updating an effect preset."""

    name: Optional[str] = Field(None, min_length=1, max_length=100)
    description: Optional[str] = None
    effects_chain: Optional[List[EffectConfig]] = None


class EffectPresetResponse(BaseModel):
    """Response model for effect preset."""

    id: str
    name: str
    description: Optional[str] = None
    effects_chain: List[EffectConfig]
    is_builtin: bool = False
    created_at: datetime

    class Config:
        from_attributes = True


class GenerationVersionResponse(BaseModel):
    """Response model for a generation version."""

    id: str
    generation_id: str
    label: str
    audio_path: str
    effects_chain: Optional[List[EffectConfig]] = None
    source_version_id: Optional[str] = None
    is_default: bool
    created_at: datetime

    class Config:
        from_attributes = True


class ApplyEffectsRequest(BaseModel):
    """Request to apply effects to an existing generation."""

    effects_chain: List[EffectConfig]
    source_version_id: Optional[str] = Field(
        None, description="Version to use as source audio (defaults to clean/original)"
    )
    label: Optional[str] = Field(None, max_length=100, description="Label for this version (auto-generated if omitted)")
    set_as_default: bool = Field(default=True, description="Set this version as the default")


class ProfileEffectsUpdate(BaseModel):
    """Request to update the default effects chain on a profile."""

    effects_chain: Optional[List[EffectConfig]] = Field(None, description="Effects chain (null to remove)")


class AvailableEffectParam(BaseModel):
    """Description of a single effect parameter."""

    default: float
    min: float
    max: float
    step: float
    description: str


class AvailableEffect(BaseModel):
    """Description of an available effect type."""

    type: str
    label: str
    description: str
    params: dict  # param_name -> AvailableEffectParam


class AvailableEffectsResponse(BaseModel):
    """Response listing all available effect types."""

    effects: List[AvailableEffect]


# ─── Cloud (backup & sync) ──────────────────────────────────────────────


class CloudLoginStartResponse(BaseModel):
    """Returned when the desktop kicks off browser login. The backend has
    already opened the browser; the URL is included for fallback/debugging."""

    authorize_url: str


class CloudStatusResponse(BaseModel):
    """Current link between this device and a Voicebox Cloud account."""

    connected: bool
    device_name: Optional[str] = None
    account_user_id: Optional[str] = None
    key_prefix: Optional[str] = None
    connected_at: Optional[datetime] = None
    dashboard_url: str


class SetupStatusResponse(BaseModel):
    """First-run setup state: whether the wizard should open on launch."""

    completed: bool
    outcome: Optional[str] = None  # finished | skipped | existing_install
    completed_at: Optional[datetime] = None
    starter_tier: Optional[str] = None
    starter_profile_id: Optional[str] = None


class SetupCompleteRequest(BaseModel):
    """Mark first-run setup finished or skipped."""

    skipped: bool = False
    starter_tier: Optional[str] = Field(default=None, pattern="^(light|balanced|best)$")
    starter_profile_id: Optional[str] = None


class SetupProbe(BaseModel):
    """One row of the setup system check."""

    id: str  # os | ram | disk | cache | accelerator | network
    status: str  # ok | warn | error
    value: Optional[str] = None  # short machine-readable summary, shown verbatim
    detail: dict = Field(default_factory=dict)


class SetupTierModel(BaseModel):
    model_name: str
    display_name: str
    size_mb: float
    licence: Optional[str] = None
    commercial_use: Optional[bool] = None
    downloaded: bool = False


class SetupTierVoice(BaseModel):
    engine: str
    voice_id: str
    name: str
    language: str
    model_size: Optional[str] = None


class SetupTier(BaseModel):
    """A starter-voice tier offered in the setup wizard."""

    id: str  # light | balanced | best
    models: List[SetupTierModel]
    voice: SetupTierVoice
    total_mb: float
    remaining_mb: float  # what still needs downloading
    ready: bool  # every model is already cached
    disabled_reason: Optional[str] = None  # disk | offline | unavailable
    unavailable_reason: Optional[str] = None


class SetupCheckResponse(BaseModel):
    """System check plus starter tiers sized for this machine."""

    probes: List[SetupProbe]
    accelerator: Optional[str] = None  # cuda | rocm | mps | mlx | xpu | directml | None (CPU)
    accelerator_name: Optional[str] = None
    accelerator_source: str = "health"  # self_test | health
    ram_total_mb: Optional[float] = None
    disk_free_mb: Optional[float] = None
    cache_dir: str
    online: bool
    tiers: List[SetupTier]
    recommended_tier: Optional[str] = None
    checked_at: datetime
