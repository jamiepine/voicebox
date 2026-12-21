"""Generation languages specific to OmniVoice."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend.backends import get_tts_model_configs
from backend.models import GenerationRequest, TranscriptionRequest, VoiceProfileCreate
from backend.services.engine_capabilities import check_generation_controls


@pytest.mark.parametrize(("language", "text"), [("sl", "Dober dan."), ("lt", "Laba diena.")])
def test_omnivoice_generation_option(language: str, text: str):
    data = GenerationRequest(profile_id="profile", text=text, language=language)
    engines = {config.engine for config in get_tts_model_configs() if data.language in config.languages}
    assert engines == {"omnivoice"}

    controls = dict(
        model_size=None,
        language=data.language,
        instruct=None,
        personality=False,
        profile=SimpleNamespace(personality=None),
    )
    check_generation_controls(engine="omnivoice", **controls)
    with pytest.raises(ValueError, match=f"can't speak language '{language}'"):
        check_generation_controls(engine="qwen", **controls)


@pytest.mark.parametrize("language", ["sl", "lt"])
def test_omnivoice_generation_does_not_change_other_language_contracts(language: str):
    with pytest.raises(ValidationError):
        VoiceProfileCreate(name="Profile", language=language)
    with pytest.raises(ValidationError):
        TranscriptionRequest(language=language)


def test_generation_rejects_unknown_language():
    with pytest.raises(ValidationError):
        GenerationRequest(profile_id="profile", text="Hello.", language="xx")
