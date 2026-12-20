"""First-run setup endpoints: status, system check, starter profile, completion."""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .. import models
from ..database import get_db
from ..services import setup as setup_service

router = APIRouter(prefix="/setup", tags=["setup"])


class StarterProfileRequest(BaseModel):
    tier: str = Field(..., pattern="^(light|balanced|best)$")


@router.get("/status", response_model=models.SetupStatusResponse)
async def get_setup_status(db: Session = Depends(get_db)):
    """Whether first-run setup has been finished, skipped, or never run."""
    return setup_service.to_status(setup_service.get_state(db))


@router.get("/check", response_model=models.SetupCheckResponse)
async def get_setup_check(refresh: bool = False):
    """Run the system check and size the starter tiers for this machine.

    ``refresh=true`` re-runs the GPU self-test when this build has one.
    """
    return await setup_service.run_check(refresh=refresh)


@router.post("/starter-profile", response_model=models.VoiceProfileResponse)
async def create_starter_profile(request: StarterProfileRequest, db: Session = Depends(get_db)):
    """Create (or reuse) the preset profile for a starter tier's voice."""
    tier = setup_service.get_tier(request.tier)
    if tier is None:
        raise HTTPException(status_code=400, detail=f"Unknown tier: {request.tier}")
    try:
        return await setup_service.ensure_starter_profile(db, tier)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/complete", response_model=models.SetupStatusResponse)
async def complete_setup(request: models.SetupCompleteRequest, db: Session = Depends(get_db)):
    """Mark setup finished or skipped so it does not open on the next launch."""
    return setup_service.to_status(setup_service.complete(db, request))
