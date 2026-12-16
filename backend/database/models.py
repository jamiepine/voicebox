"""ORM model definitions for the voicebox SQLite database."""

from datetime import UTC, datetime
import uuid

from sqlalchemy import Column, String, Integer, Float, DateTime, Text, ForeignKey, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base

from ..utils.capture_chords import (
    default_push_to_talk_chord,
    default_toggle_to_talk_chord,
)

Base = declarative_base()


class VoiceProfile(Base):
    """Voice profile.

    voice_type discriminates three flavours:
      - "cloned"   — traditional reference-audio profiles (all cloning engines)
      - "preset"   — engine-specific pre-built voice (e.g. Kokoro voices)
      - "designed"  — text-described voice (e.g. Qwen CustomVoice, future)
    """

    __tablename__ = "profiles"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, unique=True, nullable=False)
    description = Column(Text)
    language = Column(String, default="en")
    avatar_path = Column(String, nullable=True)
    effects_chain = Column(Text, nullable=True)

    # Voice type system — added v0.3.x
    voice_type = Column(String, default="cloned")  # "cloned" | "preset" | "designed"
    preset_engine = Column(String, nullable=True)   # e.g. "kokoro" — only for preset
    preset_voice_id = Column(String, nullable=True)  # e.g. "am_adam" — only for preset
    design_prompt = Column(Text, nullable=True)      # text description — only for designed
    default_engine = Column(String, nullable=True)   # auto-selected engine, locked for preset
    default_model_size = Column(String, nullable=True)  # e.g. "0.6B", "1.7B", "1B", "3B"
    # Free-form character prompt used by the compose button and the
    # personality-rewrite path on /generate. Describes *what* this voice
    # says and how, orthogonal to how it sounds (handled by the preset /
    # cloning metadata above).
    personality = Column(Text, nullable=True)
    # Set on a voice cloned by a dub project; such profiles stay out of the
    # Voices list until the user saves them as a voice.
    dub_project_id = Column(String, nullable=True, index=True)

    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class ProfileSample(Base):
    """Audio sample attached to a voice profile."""

    __tablename__ = "profile_samples"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    profile_id = Column(String, ForeignKey("profiles.id"), nullable=False, index=True)
    audio_path = Column(String, nullable=False)
    reference_text = Column(Text, nullable=False)


class Generation(Base):
    """A single TTS generation."""

    __tablename__ = "generations"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    profile_id = Column(String, ForeignKey("profiles.id"), nullable=False, index=True)
    text = Column(Text, nullable=False)
    language = Column(String, default="en")
    audio_path = Column(String, nullable=True)
    duration = Column(Float, nullable=True)
    seed = Column(Integer)
    instruct = Column(Text)
    engine = Column(String, default="qwen")
    model_size = Column(String, nullable=True)
    status = Column(String, default="completed", index=True)
    error = Column(Text, nullable=True)
    is_favorited = Column(Boolean, default=False)
    # Origin of this generation — "manual" for plain /generate calls,
    # "personality_speak" for rows whose text was rewritten through the
    # profile's personality LLM before TTS. Future sources (bulk import,
    # agent replies, etc.) can extend this.
    source = Column(String, nullable=False, default="manual")
    # Seconds the last successful run took, from leaving the queue to saved
    # audio (includes loading the model when it had to be loaded).
    generation_seconds = Column(Float, nullable=True)
    # Sample rate of the engine's output for the last successful run, in Hz.
    sample_rate = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), index=True)


class Story(Base):
    """A story that sequences multiple generations."""

    __tablename__ = "stories"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    description = Column(Text)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class StoryItem(Base):
    """Links a generation to a story at a specific timecode."""

    __tablename__ = "story_items"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    story_id = Column(String, ForeignKey("stories.id"), nullable=False, index=True)
    generation_id = Column(String, ForeignKey("generations.id"), nullable=False, index=True)
    version_id = Column(String, ForeignKey("generation_versions.id"), nullable=True)
    start_time_ms = Column(Integer, nullable=False, default=0)
    track = Column(Integer, nullable=False, default=0)
    trim_start_ms = Column(Integer, nullable=False, default=0)
    trim_end_ms = Column(Integer, nullable=False, default=0)
    volume = Column(Float, nullable=False, default=1.0)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


class Project(Base):
    """Audio studio project (JSON blob)."""

    __tablename__ = "projects"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    data = Column(Text)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class GenerationVersion(Base):
    """A version of a generation's audio (original, processed, alternate takes)."""

    __tablename__ = "generation_versions"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    generation_id = Column(String, ForeignKey("generations.id"), nullable=False, index=True)
    label = Column(String, nullable=False)
    audio_path = Column(String, nullable=False)
    effects_chain = Column(Text, nullable=True)
    source_version_id = Column(String, ForeignKey("generation_versions.id"), nullable=True)
    is_default = Column(Boolean, default=False)

    # What produced this take, when it differs from the generation's own
    # settings. NULL means "same as the generation" -- so every existing row
    # stays correct without a backfill, and only an overridden regenerate
    # writes anything here.
    #
    # Without these a corrected take is unattributable: the generation row
    # would describe the newest text while older takes still point at audio of
    # the old text, and nothing records which was which.
    text = Column(Text, nullable=True)
    language = Column(String, nullable=True)
    instruct = Column(Text, nullable=True)
    seed = Column(Integer, nullable=True)

    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


class EffectPreset(Base):
    """Saved effect chain preset."""

    __tablename__ = "effect_presets"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, unique=True, nullable=False)
    description = Column(Text, nullable=True)
    effects_chain = Column(Text, nullable=False)
    is_builtin = Column(Boolean, default=False)
    sort_order = Column(Integer, default=100)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


class AudioChannel(Base):
    """Audio output channel (bus)."""

    __tablename__ = "audio_channels"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    is_default = Column(Boolean, default=False)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


class ChannelDeviceMapping(Base):
    """Mapping between a channel and an OS audio device."""

    __tablename__ = "channel_device_mappings"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    channel_id = Column(String, ForeignKey("audio_channels.id"), nullable=False, index=True)
    device_id = Column(String, nullable=False)


class ProfileChannelMapping(Base):
    """Many-to-many mapping between voice profiles and audio channels."""

    __tablename__ = "profile_channel_mappings"

    profile_id = Column(String, ForeignKey("profiles.id"), primary_key=True)
    channel_id = Column(String, ForeignKey("audio_channels.id"), primary_key=True)


class CaptureSettings(Base):
    """Singleton row holding user defaults for the capture/refine flow.

    Kept server-side so every window, CLI client, and API consumer reads the
    same preferences. The ``id`` column is always 1.
    """

    __tablename__ = "capture_settings"

    id = Column(Integer, primary_key=True, default=1)
    stt_model = Column(String, nullable=False, default="turbo")
    language = Column(String, nullable=False, default="auto")
    auto_refine = Column(Boolean, nullable=False, default=True)
    llm_model = Column(String, nullable=False, default="0.6B")
    smart_cleanup = Column(Boolean, nullable=False, default=True)
    self_correction = Column(Boolean, nullable=False, default=True)
    preserve_technical = Column(Boolean, nullable=False, default=True)
    allow_auto_paste = Column(Boolean, nullable=False, default=True)
    default_playback_voice_id = Column(String, nullable=True)
    # Default OFF — opting in is what triggers the macOS Input Monitoring TCC
    # prompt. We deliberately don't spawn the global keyboard tap until the
    # user flips this on so a fresh-install user doesn't see a scary
    # "Voicebox would like to receive keystrokes from any application" dialog
    # before they've even opened the Captures tab.
    hotkey_enabled = Column(Boolean, nullable=False, default=False)
    # Lists of keytap key names (e.g. "MetaRight", "ControlRight"). Right-hand
    # modifiers by default so they don't collide with left-hand shortcuts.
    chord_push_to_talk_keys = Column(
        JSON, nullable=False, default=default_push_to_talk_chord
    )
    chord_toggle_to_talk_keys = Column(
        JSON, nullable=False, default=default_toggle_to_talk_chord
    )
    # Optional OpenAI-compatible endpoint that overrides the built-in Qwen3
    # LLM for refinement / personality rewriting. When ``custom_llm_endpoint``
    # is set, the backend layer delegates every LLM call to this URL instead
    # of running Qwen locally; leaving it null keeps the on-device path and
    # the ``llm_model`` size selector above.
    custom_llm_endpoint = Column(String, nullable=True)
    custom_llm_model = Column(String, nullable=True)
    custom_llm_api_key = Column(String, nullable=True)
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class GenerationSettings(Base):
    """Singleton row for long-form TTS generation preferences."""

    __tablename__ = "generation_settings"

    id = Column(Integer, primary_key=True, default=1)
    max_chunk_chars = Column(Integer, nullable=False, default=800)
    crossfade_ms = Column(Integer, nullable=False, default=50)
    normalize_audio = Column(Boolean, nullable=False, default=True)
    autoplay_on_generate = Column(Boolean, nullable=False, default=True)
    # auto | cpu | cuda | xpu | directml | mps | mlx; read by services/accelerator.
    device_preference = Column(String, nullable=False, default="auto")
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class CloudSettings(Base):
    """Singleton row holding the link to a Voicebox Cloud account.

    Populated by the "Log in with browser" pairing flow (see services/cloud.py):
    the browser hands back a one-time code, which the backend exchanges for an
    ``api_key`` it stores here. The key is a bearer credential for
    api.voicebox.sh — auth only, never an encryption key (E2E key material lives
    elsewhere). Stored in the local app database alongside the user's other data;
    moving it to the OS keychain is a future hardening step. The ``id`` is
    always 1; a null ``api_key`` means "not connected".
    """

    __tablename__ = "cloud_settings"

    id = Column(Integer, primary_key=True, default=1)
    api_key = Column(String, nullable=True)
    device_name = Column(String, nullable=True)
    account_user_id = Column(String, nullable=True)
    connected_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class MCPClientBinding(Base):
    """Per-MCP-client settings (voice profile, engine, personality default).

    Lets users bind distinct voices to distinct agents — e.g. Claude Code
    speaks in "Morgan," Cursor in "Scarlett." The MCP client identifies
    itself via the ``X-Voicebox-Client-Id`` HTTP header; direct-HTTP
    clients set it in their MCP config's ``headers`` block, the stdio
    shim forwards it from the ``VOICEBOX_CLIENT_ID`` env var.
    """

    __tablename__ = "mcp_client_bindings"

    client_id = Column(String, primary_key=True)
    label = Column(String, nullable=True)  # display name
    profile_id = Column(String, ForeignKey("profiles.id"), nullable=True)
    default_engine = Column(String, nullable=True)
    # When true, voicebox_speak routes through the profile's personality LLM
    # (rewrite) before TTS by default. Callers can still override per call.
    default_personality = Column(Boolean, nullable=False, default=False)
    last_seen_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class SetupState(Base):
    """Singleton row recording whether first-run setup has been finished or skipped.

    ``completed_at`` stays null until the user finishes or skips the setup
    wizard. Installs that already hold profiles, generations or captures when
    this row is first created are treated as returning users and marked
    ``existing_install`` so they never see the wizard.
    """

    __tablename__ = "setup_state"

    id = Column(Integer, primary_key=True, default=1)
    completed_at = Column(DateTime, nullable=True)
    outcome = Column(String, nullable=True)  # finished | skipped | existing_install
    starter_tier = Column(String, nullable=True)
    starter_profile_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class Capture(Base):
    """A single voice input capture (dictation, recording, or uploaded file).

    Stores the original audio alongside the raw transcript and, optionally, a
    refined version produced by the LLM. Refinement flags are serialized as
    JSON so we can reproduce the prompt that generated the refined text.
    """

    __tablename__ = "captures"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    audio_path = Column(String, nullable=False)
    source = Column(String, nullable=False, default="file")  # dictation | recording | file
    language = Column(String, nullable=True)
    duration_ms = Column(Integer, nullable=True)
    transcript_raw = Column(Text, nullable=False, default="")
    transcript_segments = Column(Text, nullable=True)  # JSON list of timed segments
    transcript_refined = Column(Text, nullable=True)
    stt_model = Column(String, nullable=True)
    llm_model = Column(String, nullable=True)
    refinement_flags = Column(Text, nullable=True)  # JSON blob
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), index=True)


# -- Dubbing -----------------------------------------------------------------
#
# A dub project turns one source (video, audio or subtitles) into dubbed tracks
# in one or more target languages. Source text, speakers and timing live on
# DubLine and are shared across languages; everything per language (the
# translation, its take and its fit) lives on DubLineTranslation. Takes are
# ordinary Generation rows tagged source="dub", so they reuse History versions.


class DubProject(Base):
    """One dubbing project. ``options`` and ``artifacts`` are JSON objects."""

    __tablename__ = "dub_projects"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    # "video" | "audio" | "subtitles"
    source_kind = Column(String, nullable=False, default="video")
    source_path = Column(Text, nullable=True)
    source_fingerprint = Column(String, nullable=True)
    # True when the source was uploaded or copied into the project folder, so
    # deleting the project deletes it too.
    source_copied = Column(Boolean, nullable=False, default=False)
    media_info = Column(JSON, nullable=True)
    source_language = Column(String, nullable=True)  # None means detect
    detected_language = Column(String, nullable=True)
    target_languages = Column(JSON, nullable=False, default=list)
    options = Column(JSON, nullable=False, default=dict)
    # {name: {"path": str, "fingerprint": str}} for every artifact on disk.
    artifacts = Column(JSON, nullable=False, default=dict)
    glossary = Column(JSON, nullable=False, default=list)
    # Banners for the editor: [{"code": str, "message": str}].
    warnings = Column(JSON, nullable=False, default=list)
    consent_at = Column(DateTime, nullable=True)
    consent_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class DubSpeaker(Base):
    """A voice in the source. D1 has one per project; diarization adds more."""

    __tablename__ = "dub_speakers"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    project_id = Column(String, ForeignKey("dub_projects.id"), nullable=False, index=True)
    label = Column(String, nullable=False)  # stable machine label, e.g. "S1"
    name = Column(String, nullable=False)
    color = Column(String, nullable=True)
    # "clone" (from the source) | "library" (profile_id below)
    voice_mode = Column(String, nullable=False, default="clone")
    profile_id = Column(String, ForeignKey("profiles.id"), nullable=True)
    clone_profile_id = Column(String, ForeignKey("profiles.id"), nullable=True)
    engine = Column(String, nullable=True)
    model_size = Column(String, nullable=True)
    gain_db = Column(Float, nullable=False, default=0.0)
    # Reference-clip pick: segments, seconds, quality, and why when it fell back.
    reference = Column(JSON, nullable=True)
    # Loudness of this speaker's source speech in LUFS, measured on the vocals.
    source_lufs = Column(Float, nullable=True)
    # Speaking rate per target language in characters per second, used for
    # translation budgets, and the (chars, seconds) takes it was measured from.
    rates = Column(JSON, nullable=True)
    rate_samples = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


class DubLine(Base):
    """One line of source speech, shared by every target language."""

    __tablename__ = "dub_lines"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    project_id = Column(String, ForeignKey("dub_projects.id"), nullable=False, index=True)
    position = Column(Integer, nullable=False, default=0)
    start = Column(Float, nullable=False)
    end = Column(Float, nullable=False)
    speaker_id = Column(String, ForeignKey("dub_speakers.id"), nullable=True)
    source_text = Column(Text, nullable=False, default="")
    words = Column(JSON, nullable=True)
    locked = Column(Boolean, nullable=False, default=False)
    direction = Column(Text, nullable=True)
    voice_profile_id = Column(String, ForeignKey("profiles.id"), nullable=True)
    # Machine flags such as "low_confidence"; the UI shows them as issues.
    flags = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


class DubLineTranslation(Base):
    """A line in one target language: text, its take and how the take fits."""

    __tablename__ = "dub_line_translations"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    project_id = Column(String, ForeignKey("dub_projects.id"), nullable=False, index=True)
    line_id = Column(String, ForeignKey("dub_lines.id"), nullable=False, index=True)
    language = Column(String, nullable=False)
    text = Column(Text, nullable=False, default="")
    # "llm" | "builtin" | "paste" | "srt" | "manual"
    origin = Column(String, nullable=True)
    budget_chars = Column(Integer, nullable=True)
    # "none" | "ready" | "failed"
    status = Column(String, nullable=False, default="none")
    error = Column(Text, nullable=True)
    flags = Column(JSON, nullable=False, default=list)
    suggestion = Column(Text, nullable=True)
    shorten_attempts = Column(Integer, nullable=False, default=0)
    allow_overlap = Column(Boolean, nullable=False, default=False)
    # The current take. take_fingerprint is the input hash it was made from;
    # when it differs from the line's current hash the take is stale.
    generation_id = Column(String, ForeignKey("generations.id"), nullable=True)
    take_fingerprint = Column(String, nullable=True)
    # "none" | "queued" | "ready" | "failed"
    take_status = Column(String, nullable=False, default="none")
    take_error = Column(Text, nullable=True)
    take_duration = Column(Float, nullable=True)
    # Fit: seconds available, the speech/slot ratio, the factor applied, and
    # "fits" | "tight" | "overflow".
    slot_seconds = Column(Float, nullable=True)
    fit_ratio = Column(Float, nullable=True)
    fit_factor = Column(Float, nullable=True)
    fit_status = Column(String, nullable=True)
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))


class DubJob(Base):
    """One run of a dubbing job. Survives restarts so it can resume."""

    __tablename__ = "dub_jobs"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    project_id = Column(String, ForeignKey("dub_projects.id"), nullable=False, index=True)
    kind = Column(String, nullable=False)
    language = Column(String, nullable=True)
    # "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted"
    status = Column(String, nullable=False, default="queued", index=True)
    stage = Column(String, nullable=True)
    progress = Column(Float, nullable=False, default=0.0)
    message = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    error_code = Column(String, nullable=True)
    params = Column(JSON, nullable=False, default=dict)
    steps = Column(JSON, nullable=False, default=list)
    done_steps = Column(JSON, nullable=False, default=list)
    result = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)


class DubExport(Base):
    """A finished export file."""

    __tablename__ = "dub_exports"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    project_id = Column(String, ForeignKey("dub_projects.id"), nullable=False, index=True)
    job_id = Column(String, ForeignKey("dub_jobs.id"), nullable=True)
    format = Column(String, nullable=False)
    languages = Column(JSON, nullable=False, default=list)
    path = Column(Text, nullable=False)
    size = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
