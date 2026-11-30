"""Capability discovery at a well-known URL."""

from fastapi import APIRouter, Request

from ..services.capabilities import build_capabilities

router = APIRouter(tags=["discovery"])


@router.get("/.well-known/voicebox")
async def well_known_voicebox(request: Request):
    """What this server offers: OpenAI-compatible routes, MCP URL, auth mode and formats."""
    return build_capabilities(str(request.base_url).rstrip("/"))
