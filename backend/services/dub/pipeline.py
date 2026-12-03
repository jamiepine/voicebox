"""Which stages each job kind runs, in order."""

from __future__ import annotations

from ...database import DubProject

# Importing the stage modules registers their stages with the job runner.
from . import prepare  # noqa: F401


def analyze_steps(project: DubProject) -> list[str]:
    """Prepare the media and build the transcript lines."""
    return ["prepare"]
