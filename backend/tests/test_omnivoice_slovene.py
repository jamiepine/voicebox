"""Slovene is a generation option for OmniVoice, not a global engine capability."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend.backends import get_tts_model_configs
from backend.models import GenerationRequest, TranscriptionRequest, VoiceProfileCreate
from backend.services.engine_capabilities import check_generation_controls


def test_slovene_is_an_omnivoice_generation_option():
    data = GenerationRequest(profile_id="profile", text="Dober dan.", language="sl")
    engines = {
        config.engine for config in get_tts_model_configs() if data.language in config.languages
    }
    assert engines == {"omnivoice"}

    controls = dict(
        model_size=None,
        language=data.language,
        instruct=None,
        personality=False,
        profile=SimpleNamespace(personality=None),
    )
    check_generation_controls(engine="omnivoice", **controls)
    with pytest.raises(ValueError, match="can't speak language 'sl'"):
        check_generation_controls(engine="qwen", **controls)


def test_slovene_generation_does_not_change_other_language_contracts():
    with pytest.raises(ValidationError):
        VoiceProfileCreate(name="Profile", language="sl")
    with pytest.raises(ValidationError):
        TranscriptionRequest(language="sl")
    with pytest.raises(ValidationError):
        GenerationRequest(profile_id="profile", text="Hello.", language="xx")
