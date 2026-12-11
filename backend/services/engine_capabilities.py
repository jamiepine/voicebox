"""What each TTS engine can do, and the request checks that follow from it.

The Generate box reads ``GET /engines`` to grey out or disable the controls an
engine can't honour, and ``check_generation_controls`` refuses a request that
sets one anyway, so no control is ever dropped silently on the server.
"""

from __future__ import annotations

from typing import Any, Optional

# Paralinguistic tags the app offers in the composer's tag menu. An engine
# that doesn't perform a tag reads "[laugh]" out as text.
PARALINGUISTIC_TAGS: tuple[str, ...] = (
    "laugh",
    "chuckle",
    "gasp",
    "cough",
    "sigh",
    "groan",
    "sniff",
    "shush",
    "clear throat",
    "angry",
    "crying",
    "dramatic",
    "fear",
    "happy",
    "narration",
    "sarcastic",
    "surprised",
    "whispering",
    "advertisement",
)

ENGINE_PARALINGUISTIC_TAGS: dict[str, tuple[str, ...]] = {
    "chatterbox_turbo": PARALINGUISTIC_TAGS,
}

# Engines whose voices are a fixed set of built-in speakers.
PRESET_VOICE_ENGINES = frozenset({"kokoro", "qwen_custom_voice"})

# How an instruct-capable engine reads the field: free prose ("speak in an
# angry tone") or OmniVoice's closed list of attributes.
INSTRUCT_STYLES: dict[str, str] = {
    "qwen_custom_voice": "prose",
    "qwen_voice_design": "prose",
    "omnivoice": "attributes",
}


def _voice_types(engine: str) -> list[str]:
    from .profiles import CLONING_ENGINES, DESIGN_ENGINES

    types = []
    if engine in CLONING_ENGINES:
        types.append("cloned")
    if engine in PRESET_VOICE_ENGINES:
        types.append("preset")
    if engine in DESIGN_ENGINES:
        types.append("designed")
    return types


def build_engine_capabilities() -> list[dict[str, Any]]:
    """One entry per TTS engine, in the order the app lists them."""
    from ..backends import enabled_tts_engines, engine_unavailable_reason, get_tts_model_configs

    configs = get_tts_model_configs()
    engines = []
    for engine, display_name in enabled_tts_engines().items():
        models = [c for c in configs if c.engine == engine]
        instruct = any(c.supports_instruct for c in models)
        engines.append(
            {
                "engine": engine,
                "display_name": display_name,
                "models": [
                    {
                        "model_name": c.model_name,
                        "display_name": c.display_name,
                        "model_size": c.model_size if len(models) > 1 else None,
                        "languages": list(c.languages),
                    }
                    for c in models
                ],
                "instruct": instruct,
                "instruct_style": INSTRUCT_STYLES.get(engine) if instruct else None,
                "paralinguistic_tags": list(ENGINE_PARALINGUISTIC_TAGS.get(engine, ())),
                "voice_types": _voice_types(engine),
                "unavailable_reason": engine_unavailable_reason(engine),
            }
        )
    return engines


def _engine_names(engines: list[str]) -> str:
    from ..backends import enabled_tts_engines

    return ", ".join(enabled_tts_engines().get(e, e) for e in engines)


def check_generation_controls(
    *,
    engine: str,
    model_size: Optional[str],
    language: str,
    instruct: Optional[str],
    personality: bool,
    profile,
) -> None:
    """Raise ``ValueError`` naming the fix when the request sets a control this engine would drop."""
    from ..backends import EXPERIMENTAL_TTS_ENGINES, enabled_tts_engines, get_tts_model_configs, is_tts_engine_enabled

    if not is_tts_engine_enabled(engine):
        name = EXPERIMENTAL_TTS_ENGINES.get(engine, engine)
        raise ValueError(
            f"{name} is not switched on. Start Voicebox with VOICEBOX_EXPERIMENTAL_ENGINES={engine} to try it."
        )

    name = enabled_tts_engines().get(engine, engine)
    models = [c for c in get_tts_model_configs() if c.engine == engine]

    if instruct and instruct.strip() and not any(c.supports_instruct for c in models):
        takers = [e for e in enabled_tts_engines() if e in INSTRUCT_STYLES]
        raise ValueError(
            f"{name} doesn't follow delivery instructions, so 'instruct' would be ignored. "
            f"Leave it empty, or use an engine that follows them: {_engine_names(takers)}."
        )

    if models:
        sized = [c for c in models if c.model_size == model_size] if len(models) > 1 else models
        languages = sized[0].languages if sized else models[0].languages
        if language not in languages:
            raise ValueError(
                f"{name} can't speak language '{language}'. Choose one of: {', '.join(languages)}."
            )

    if personality and not (getattr(profile, "personality", None) or "").strip():
        raise ValueError(
            "This voice has no personality, so 'personality' would be ignored. "
            "Add one to the voice, or leave 'personality' off."
        )
