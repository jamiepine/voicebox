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


class GenerationRequest(BaseModel):
    """Request model for voice generation."""

    profile_id: str
    text: str = Field(..., min_length=1, max_length=50000)
    language: str = Field(
        default="en",
        pattern="^(zh|en|ja|ko|de|fr|ru|pt|es|it|he|ar|da|el|fi|hi|ms|nl|no|pl|sl|sv|sw|tr)$",
    )
    seed: Optional[int] = Field(None, ge=0)
    model_size: Optional[str] = Field(default="1.7B", pattern="^(1\\.7B|0\\.6B|1B|3B)$")
    instruct: Optional[str] = Field(None, max_length=500)
    engine: Optional[str] = Field(default=None, pattern="^(qwen|qwen_custom_voice|qwen_voice_design|luxtts|chatterbox|chatterbox_turbo|tada|kokoro|omnivoice|zonos3)$")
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


# ─── Audiobook (long-form chapter generation) ──────────────────────────


AUDIOBOOK_ENGINE_PATTERN = "^(qwen|qwen_custom_voice|qwen_voice_design|luxtts|chatterbox|chatterbox_turbo|tada|kokoro|omnivoice)$"
AUDIOBOOK_LANGUAGE_PATTERN = "^(zh|en|ja|ko|de|fr|ru|pt|es|it|he|ar|da|el|fi|hi|ms|nl|no|pl|sv|sw|tr)$"
AUDIOBOOK_MODEL_SIZE_PATTERN = "^(1\\.7B|0\\.6B|1B|3B|default)$"


class AudiobookSettings(BaseModel):
    """Per-project text, chunking, sampling and mastering settings."""

    target_chars: int = Field(default=400, ge=50, le=2000)
    min_chars: int = Field(default=150, ge=0, le=2000)
    max_chars: int = Field(default=600, ge=100, le=5000)
    # Gaps are applied at stitch time from each chunk's boundary, so changing them only needs a restitch.
    sentence_gap_ms: int = Field(default=550, ge=0, le=5000)
    paragraph_gap_ms: int = Field(default=850, ge=0, le=5000)
    heading_gap_ms: int = Field(default=1300, ge=0, le=10000)
    stutter_pause_ms: int = Field(default=300, ge=0, le=1500)  # silence before a stutter's corrected word
    auto_temperature: bool = True  # preset per-chunk temperatures with the expressiveness pass
    temperature_base: float = Field(default=0.9, ge=0.3, le=1.5)
    expressiveness: float = Field(default=1.0, ge=0.0, le=2.0)
    temperature_min: float = Field(default=0.72, ge=0.3, le=1.5)
    temperature_max: float = Field(default=1.05, ge=0.3, le=1.5)
    verify_with_whisper: bool = True
    max_wer: float = Field(default=0.15, ge=0.0, le=1.0)
    stutter_style: Literal["drop", "comma", "ellipsis", "keep"] = "ellipsis"
    expand_numbers: bool = True
    expand_abbreviations: bool = True
    split_fused_headings: bool = True
    lexicon: dict[str, str] = Field(default_factory=dict)
    temperature: float | None = Field(default=None, ge=0.05, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=1000)
    repetition_penalty: float | None = Field(default=None, ge=1.0, le=2.0)
    batch_size: int = Field(default=1, ge=1, le=4)
    max_retries: int = Field(default=2, ge=0, le=5)
    validate_duration: bool = True
    target_lufs: float = Field(default=-18.0, ge=-40.0, le=-6.0)
    apply_profile_effects: bool = True
    output_format: Literal["wav", "mp3", "both"] = "wav"

    @model_validator(mode="after")
    def _check_ranges(self) -> "AudiobookSettings":
        if not self.min_chars <= self.target_chars <= self.max_chars:
            raise ValueError("Chunk sizes must satisfy min_chars <= target_chars <= max_chars")
        if self.temperature_min > self.temperature_max:
            raise ValueError("temperature_min must not exceed temperature_max")
        if len(self.lexicon) > 1000:
            raise ValueError("Lexicon is limited to 1000 entries")
        for key, value in self.lexicon.items():
            if not key.strip():
                raise ValueError("Lexicon entries need a non-empty word")
            if len(key) > 200 or len(value) > 200:
                raise ValueError("Lexicon entries are limited to 200 characters")
        return self


class AudiobookProjectUpdate(BaseModel):
    """Partial update of an audiobook project. ``ref_sample_id=""`` clears the reference sample."""

    name: str | None = Field(None, min_length=1, max_length=200)
    profile_id: str | None = None
    ref_sample_id: str | None = None
    engine: str | None = Field(None, pattern=AUDIOBOOK_ENGINE_PATTERN)
    model_size: str | None = Field(None, pattern=AUDIOBOOK_MODEL_SIZE_PATTERN)
    language: str | None = Field(None, pattern=AUDIOBOOK_LANGUAGE_PATTERN)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    settings: dict[str, Any] | None = None


class AudiobookReorderRequest(BaseModel):
    """New chapter order: every chapter id of the project, in book order."""

    chapter_ids: list[str]


class AudiobookStartRequest(BaseModel):
    """Chapters to generate; omitted = all included, not completed chapters."""

    chapter_ids: list[str] | None = None


class AudiobookChapterUpdate(BaseModel):
    """Partial update of a chapter's title or inclusion."""

    title: str | None = Field(None, min_length=1, max_length=300)
    include: bool | None = None


class AudiobookChapterTextUpdate(BaseModel):
    """Edited clean script for a chapter (replans its chunks)."""

    clean_text: str = Field(..., min_length=1, max_length=500000)


class AudiobookChunkRegenerateRequest(BaseModel):
    """Regenerate one chunk, optionally with edited text and/or a new seed."""

    text: str | None = Field(None, min_length=1, max_length=5000)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)


class AudiobookTemperatureItem(BaseModel):
    """New temperature for one chunk; ``null`` unlocks it (back to the auto preset)."""

    chunk_id: str
    temperature: float | None = Field(None, ge=0.05, le=2.0)


class AudiobookTemperaturesUpdate(BaseModel):
    """Batch of per-chunk temperature edits from the equalizer."""

    items: list[AudiobookTemperatureItem] = Field(..., max_length=10000)


class AudiobookChange(BaseModel):
    """One sanitizer edit, for the review UI."""

    rule: str
    before: str
    after: str
    paragraph: int


class AudiobookChunk(BaseModel):
    """A chunk of a chapter and its generation state."""

    id: str
    chunk_index: int
    text: str
    kind: str
    pause_after_ms: int
    seed: int
    status: str
    attempts: int
    duration: float | None = None
    error: str | None = None
    has_audio: bool = False
    # What follows the chunk: sentence | paragraph | heading | end.
    boundary: str = "sentence"
    temperature: float | None = None  # null = project temperature / model default
    auto_temperature: float | None = None  # expressiveness-pass preset (null when auto is off)
    temperature_locked: bool = False
    temperature_note: str | None = None
    temperature_used: float | None = None  # temperature of the stored take (null = pre-v2 take, 0.9)
    effective_temperature: float = 0.9  # what the next take would use
    is_dirty: bool = False  # done, but its take used a different temperature
    wer: float | None = None
    transcript: str | None = None
    stutter_count: int = 0  # stutters in the text
    stutter_cuts_count: int | None = None  # pauses found in the take; null = not analysed yet
    offset_seconds: float | None = None  # start in the stitched chapter


class AudiobookChapterSummary(BaseModel):
    """Chapter row as shown in the project's chapter list (no texts)."""

    id: str
    chapter_index: int
    include: bool
    title: str
    words: int
    chunks_total: int
    chunks_done: int
    status: str
    duration: float | None = None
    error: str | None = None
    has_audio: bool = False
    warnings_count: int = 0
    changes_count: int = 0
    est_seconds: float = 0.0
    gen_seconds: float | None = None
    eta_seconds: float | None = None
    dirty_count: int = 0  # done chunks whose take used a different temperature
    avg_wer: float | None = None  # mean Whisper WER over chunks that have one


class AudiobookChapterDetail(AudiobookChapterSummary):
    """Full chapter: source text, sanitized text, change log and chunks."""

    raw_text: str
    clean_text: str
    changes: list[AudiobookChange] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    chunks: list[AudiobookChunk] = Field(default_factory=list)


class AudiobookProjectSummary(BaseModel):
    """Project row for the project list."""

    id: str
    name: str
    profile_id: str | None = None
    profile_name: str | None = None
    status: str
    chapters_total: int
    chapters_done: int
    created_at: datetime
    updated_at: datetime


class AudiobookProjectDetail(AudiobookProjectSummary):
    """Project with settings and per-chapter progress (polled while generating)."""

    ref_sample_id: str | None = None
    engine: str
    model_size: str
    language: str
    seed: int
    settings: AudiobookSettings
    source_filename: str | None = None
    chapters: list[AudiobookChapterSummary] = Field(default_factory=list)
    current_chapter_id: str | None = None
    current_chunk_index: int | None = None
    realtime_factor: float | None = None
    import_warnings: list[str] = Field(default_factory=list)
