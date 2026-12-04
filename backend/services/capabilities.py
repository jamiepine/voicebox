"""The capability document served at ``GET /.well-known/voicebox``.

Agents and SDK wrappers read it to find the OpenAI-compatible base URL, the
MCP endpoint, the auth rules and the formats this server can produce, without
probing each route. The ``voicebox_capabilities`` MCP tool returns the same
document.
"""

from __future__ import annotations

from typing import Any

SCHEMA_VERSION = 1

OPENAI_ENDPOINTS: tuple[tuple[str, str, str], ...] = (
    ("POST", "/v1/audio/speech", "Text to speech in a voice profile or preset voice."),
    ("POST", "/v1/audio/transcriptions", "Speech to text with the local Whisper (multipart upload)."),
    ("GET", "/v1/audio/voices", "Saved voice profiles and built-in preset voices."),
    ("GET", "/v1/models", "Model ids accepted by the speech and transcription routes."),
    ("GET", "/v1/models/{model_id}", "One model id."),
)


def build_capabilities(base_url: str) -> dict[str, Any]:
    """Describe this server. ``base_url`` is the origin the caller reached, without a trailing slash."""
    from .. import __version__
    from ..backends import enabled_tts_engines, get_stt_model_configs
    from ..routes.openai_compat import (
        OPENAI_MODEL_ALIASES,
        OPENAI_STT_ALIASES,
        TRANSCRIPTION_FORMATS,
        TRANSCRIPTION_INPUT_EXTS,
        _available_formats,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "name": "Voicebox",
        "version": __version__,
        "base_url": base_url,
        "auth": {
            "mode": "none",
            "description": (
                "No API keys; an Authorization header is accepted and ignored. Browser requests must "
                "name an allowed Host and Origin (VOICEBOX_ALLOWED_HOSTS, VOICEBOX_CORS_ORIGINS)."
            ),
        },
        "openai": {
            "base_url": f"{base_url}/v1",
            "endpoints": [
                {"method": method, "path": path, "description": description}
                for method, path, description in OPENAI_ENDPOINTS
            ],
            "error_format": "openai",
        },
        "mcp": {
            "url": f"{base_url}/mcp",
            "transport": "streamable-http",
            "stdio_shim": "voicebox-mcp",
            "client_id_header": "X-Voicebox-Client-Id",
        },
        "speech": {
            "models": [*OPENAI_MODEL_ALIASES, *enabled_tts_engines()],
            "response_formats": _available_formats(),
            "voice_id_formats": ["<profile id or name>", "<engine>:<voice_id>"],
        },
        "transcription": {
            "models": [*OPENAI_STT_ALIASES, *(cfg.model_size for cfg in get_stt_model_configs())],
            "response_formats": list(TRANSCRIPTION_FORMATS),
            "input_formats": [ext.lstrip(".") for ext in TRANSCRIPTION_INPUT_EXTS],
            "timestamps": False,
        },
    }
