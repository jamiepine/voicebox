"""Capability discovery at a well-known URL."""

from fastapi import APIRouter, Request

from ..services.capabilities import build_capabilities

router = APIRouter(tags=["discovery"])


@router.get("/.well-known/voicebox")
async def well_known_voicebox(request: Request):
    """What this server offers: OpenAI-compatible routes, MCP URL, auth mode and formats."""
    return build_capabilities(str(request.base_url).rstrip("/"))


@router.get("/engines")
async def list_engine_capabilities():
    """What each TTS engine can do: languages per model, instruct, paralinguistic tags and voice types."""
    from ..services.engine_capabilities import build_engine_capabilities

    return {"engines": build_engine_capabilities()}
