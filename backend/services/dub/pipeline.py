"""Which stages each job kind runs, in order."""

from __future__ import annotations

from ...database import DubProject

# Importing the stage modules registers their stages with the job runner.
from . import export, generate, mix, prepare, separate, transcribe, translate, voice  # noqa: F401


def analyze_steps(project: DubProject, has_subtitles: bool = False) -> list[str]:
    """Prepare the media and build the lines.

    Subtitles, when given, replace transcription: their cues become the lines.
    """
    if project.source_kind == "subtitles":
        return ["subtitles"]
    if has_subtitles:
        return ["prepare", "separate", "subtitles"]
    return ["prepare", "separate", "transcribe", "lines"]


def generate_steps() -> list[str]:
    """Voice the lines in the job's language: clone, synthesize, fit, auto-fit, mix."""
    return ["clone", "generate", "fit", "autofit", "mix"]


def dub_steps(languages: list[str], translate_first: bool = True) -> list[str]:
    """Everything after analysis, for an end-to-end dub of each language."""
    steps = ["clone"]
    for language in languages:
        if translate_first:
            steps.append(f"translate@{language}")
        steps += [f"generate@{language}", f"fit@{language}", f"autofit@{language}", f"mix@{language}"]
    return steps
