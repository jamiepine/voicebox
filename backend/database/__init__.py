"""Database package — ORM models, session management, and migrations.

Re-exports all public symbols so that ``from .database import get_db``
and ``from .database import Generation as DBGeneration`` continue to work
without changing any importers.
"""

from .models import (
    Base,
    AudiobookChapter,
    AudiobookChunk,
    AudiobookProject,
    AudioChannel,
    Capture,
    CaptureSettings,
    ChannelDeviceMapping,
    CloudSettings,
    DubExport,
    DubJob,
    DubLine,
    DubLineTranslation,
    DubProject,
    DubSpeaker,
    EffectPreset,
    Generation,
    GenerationSettings,
    GenerationVersion,
    MCPClientBinding,
    ProfileChannelMapping,
    ProfileSample,
    Project,
    SetupState,
    Story,
    StoryItem,
    VoiceProfile,
)
from .session import engine, SessionLocal, _db_path, init_db, get_db

__all__ = [
    # Models
    "Base",
    "AudiobookChapter",
    "AudiobookChunk",
    "AudiobookProject",
    "AudioChannel",
    "Capture",
    "CaptureSettings",
    "ChannelDeviceMapping",
    "CloudSettings",
    "DubExport",
    "DubJob",
    "DubLine",
    "DubLineTranslation",
    "DubProject",
    "DubSpeaker",
    "EffectPreset",
    "Generation",
    "GenerationSettings",
    "GenerationVersion",
    "MCPClientBinding",
    "ProfileChannelMapping",
    "ProfileSample",
    "Project",
    "SetupState",
    "Story",
    "StoryItem",
    "VoiceProfile",
    # Session
    "engine",
    "SessionLocal",
    "_db_path",
    "init_db",
    "get_db",
]
