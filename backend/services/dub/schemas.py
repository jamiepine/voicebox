"""Request and response shapes for the /dub API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

BackgroundMode = Literal["separate", "voice_only", "voice_over"]
VoiceMode = Literal["clone", "library"]

CONSENT_TEXT = (
    "I have the right to use the voices in this media, and to clone them for this dub."
)


class DubOptions(BaseModel):
    """Per-project options. Every field has a default so PATCH can send a subset."""

    background: BackgroundMode = "separate"
    background_level: float = Field(1.0, ge=0.0, le=2.0)
    duck_background: bool = False
    voice: VoiceMode = "clone"
    voice_profile_id: str | None = None
    engine: str | None = None
    model_size: str | None = None
    whisper_model: str | None = None
    speakers: int | None = Field(None, ge=1, le=8)
    fit_auto: bool = True
    phrase_pace: bool = True
    translation_model: Literal["0.6B", "1.7B", "4B"] = "4B"


# Subtitle files and inline subtitle text share one limit, in UTF-8 bytes.
MAX_SUBTITLE_BYTES = 5 * 1024**2


class SubtitleInput(BaseModel):
    """Subtitles sent with a new project or imported later.

    ``role`` "source" gives the lines' source text and skips transcription;
    "target" gives the translation for ``language`` and skips translation too.
    """

    text: str = Field(..., min_length=1)
    role: Literal["source", "target"] = "source"
    language: str | None = None

    @field_validator("text")
    @classmethod
    def _within_limit(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_SUBTITLE_BYTES:
            raise ValueError(f"Subtitles are limited to {MAX_SUBTITLE_BYTES // 1024**2} MB.")
        return value


class SubtitleImport(SubtitleInput):
    force: bool = False
    preview: bool = False


class DubProjectCreate(BaseModel):
    """JSON body for POST /dub/projects when the source is a local path."""

    path: str | None = None
    name: str | None = Field(None, max_length=200)
    source_language: str | None = None
    target_languages: list[str] = Field(default_factory=list)
    options: DubOptions = Field(default_factory=DubOptions)
    copy_source: bool = False
    subtitles: SubtitleInput | None = None
    # For a subtitles-only source: whether the file is in the source or a target language.
    subtitles_role: Literal["source", "target"] = "source"
    consent: bool = False
    auto_generate: bool = False


class DubProjectPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=200)
    source_language: str | None = None
    target_languages: list[str] | None = None
    options: dict[str, Any] | None = None
    glossary: list[GlossaryEntry] | None = None
    source_path: str | None = None


class GlossaryEntry(BaseModel):
    source: str = Field(..., min_length=1, max_length=200)
    target: str | None = Field(None, max_length=200)
    # A name that must stay as-is in every language.
    keep: bool = False
    language: str | None = None


class DubLineEdit(BaseModel):
    """One row of PATCH /dub/projects/{id}/lines. Omitted fields stay unchanged."""

    id: str
    source_text: str | None = None
    translation: str | None = None
    start: float | None = Field(None, ge=0, allow_inf_nan=False)
    end: float | None = Field(None, ge=0, allow_inf_nan=False)
    locked: bool | None = None
    direction: str | None = None
    allow_overlap: bool | None = None
    accept_suggestion: bool | None = None
    delete: bool = False


class DubLinesPatch(BaseModel):
    language: str | None = None
    edits: list[DubLineEdit] = Field(..., min_length=1, max_length=5000)


class DubJobResponse(BaseModel):
    id: str
    project_id: str
    kind: str
    language: str | None = None
    status: str
    stage: str | None = None
    stage_label: str | None = None
    progress: float
    message: str | None = None
    error: str | None = None
    error_code: str | None = None
    steps: list[str]
    done_steps: list[str]
    params: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


DubProjectPatch.model_rebuild()


class TranslateRequest(BaseModel):
    language: str
    line_ids: list[str] | None = None
    # Translate again even lines that already have a translation (locked lines never).
    overwrite: bool = False
    glossary: list[GlossaryEntry] | None = None


class ShortenRequest(BaseModel):
    language: str
    line_ids: list[str] = Field(..., min_length=1)


class PasteRequest(BaseModel):
    language: str
    text: str = Field(..., min_length=1, max_length=5_000_000)
    preview: bool = True


class GenerateRequest(BaseModel):
    language: str
    # "stale" (default) re-renders only lines whose take is missing or out of date.
    scope: Literal["stale", "all"] = "stale"
    line_ids: list[str] | None = None


class ExportRequest(BaseModel):
    language: str | None = None
    format: Literal["mp4", "wav", "srt", "vtt", "txt"]
    # Absolute path or folder; default is the project's exports folder.
    output_path: str | None = None
    overwrite: bool = False
    include_original: bool = False
    # MP4 with only the original audio, before any dub exists.
    original_only: bool = False
    skip_missing: bool = False
    # Subtitles and TXT: the translation, the source transcript, or both.
    text: Literal["target", "source", "both"] = "target"
    speaker_prefix: bool = False


class SpeakerPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=80)
    voice_mode: VoiceMode | None = None
    profile_id: str | None = None
    gain_db: float | None = Field(None, ge=-24, le=24)


class SaveVoiceRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
