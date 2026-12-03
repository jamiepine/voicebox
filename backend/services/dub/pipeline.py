"""Which stages each job kind runs, in order."""

from __future__ import annotations

from ...database import DubProject

# Importing the stage modules registers their stages with the job runner.
from . import prepare, separate, transcribe, translate  # noqa: F401


def analyze_steps(project: DubProject, has_subtitles: bool = False) -> list[str]:
    """Prepare the media and build the lines.

    Subtitles, when given, replace transcription: their cues become the lines.
    """
    if project.source_kind == "subtitles":
        return ["subtitles"]
    if has_subtitles:
        return ["prepare", "separate", "subtitles"]
    return ["prepare", "separate", "transcribe", "lines"]

