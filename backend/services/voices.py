"""One voice list for every API surface: saved profiles plus engine preset voices.

``GET /v1/audio/voices`` and the ``voicebox_list_voices`` MCP tool both read
it. Every ``id`` it returns is accepted as ``voice`` by
``POST /v1/audio/speech``: a profile id as is, and a built-in preset voice as
``<engine>:<voice_id>`` (for example ``kokoro:af_heart``).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from sqlalchemy.orm import Session

PRESET_SEPARATOR = ":"


def engine_preset_voices() -> list[dict[str, Any]]:
    """Built-in voices of the preset engines, whether or not a profile uses them."""
    from ..backends.kokoro_backend import KOKORO_VOICES
    from ..backends.qwen_custom_voice_backend import QWEN_CUSTOM_VOICES

    voices = [
        {"engine": "kokoro", "voice_id": vid, "name": name, "gender": gender, "language": lang, "description": None}
        for vid, name, gender, lang in KOKORO_VOICES
    ]
    voices.extend(
        {
            "engine": "qwen_custom_voice",
            "voice_id": vid,
            "name": name,
            "gender": gender,
            "language": lang,
            "description": desc,
        }
        for vid, name, gender, lang, desc in QWEN_CUSTOM_VOICES
    )
    return voices


def preset_voice_id(engine: str, voice_id: str) -> str:
    return f"{engine}{PRESET_SEPARATOR}{voice_id}"


def find_preset_voice(voice: str) -> dict[str, Any] | None:
    """Look up ``<engine>:<voice_id>``; the voice id part is case-insensitive."""
    engine, sep, voice_id = voice.partition(PRESET_SEPARATOR)
    if not sep:
        return None
    for preset in engine_preset_voices():
        if preset["engine"] == engine.strip().lower() and preset["voice_id"].lower() == voice_id.strip().lower():
            return preset
    return None


def preset_as_profile(preset: dict[str, Any]) -> SimpleNamespace:
    """A transient, unsaved profile so the speech pipeline can render a preset voice."""
    return SimpleNamespace(
        id=preset_voice_id(preset["engine"], preset["voice_id"]),
        name=preset["name"],
        language=preset["language"],
        voice_type="preset",
        preset_engine=preset["engine"],
        preset_voice_id=preset["voice_id"],
        design_prompt=None,
        default_engine=preset["engine"],
        effects_chain=None,
    )


def list_voices(db: Session) -> list[dict[str, Any]]:
    """Saved profiles first (newest first), then every engine preset voice."""
    from ..database import VoiceProfile as DBVoiceProfile
    from . import profiles as profiles_service

    entries: list[dict[str, Any]] = []
    rows = (
        db.query(DBVoiceProfile)
        .filter(DBVoiceProfile.dub_project_id.is_(None))
        .order_by(DBVoiceProfile.created_at.desc())
        .all()
    )
    for profile in rows:
        entries.append(
            {
                "id": profile.id,
                "object": "voice",
                "name": profile.name,
                "language": profile.language,
                "engine": profiles_service.default_engine_for_profile(profile),
                "kind": getattr(profile, "voice_type", None) or "cloned",
                "source": "profile",
                "description": profile.description,
            }
        )
    for preset in engine_preset_voices():
        entries.append(
            {
                "id": preset_voice_id(preset["engine"], preset["voice_id"]),
                "object": "voice",
                "name": preset["name"],
                "language": preset["language"],
                "engine": preset["engine"],
                "kind": "preset",
                "source": "engine",
                "gender": preset["gender"],
                "description": preset["description"],
            }
        )
    return entries


def profile_names(db: Session) -> list[str]:
    """Saved profile names, for error messages that list the valid voices."""
    from ..database import VoiceProfile as DBVoiceProfile

    return [row[0] for row in db.query(DBVoiceProfile.name).order_by(DBVoiceProfile.name).all()]
