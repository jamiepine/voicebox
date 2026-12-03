"""Read a free-text voice description into structured attributes.

Used by the ``voicebox_describe_voice`` MCP tool, which shows an agent how
Voicebox reads a description before ``voicebox_design_voice`` saves it. The
design engine itself takes the whole description as its prompt; these
attributes are a preview and a checklist, not a second model.
"""

from __future__ import annotations

import re
from typing import Any

MAX_DESCRIPTION_CHARS = 2000  # VoiceProfileCreate.design_prompt max_length

# Each table is checked in order and the first hit wins, so multi-word and
# more specific phrases come before the single words they contain.
_GENDER = (
    ("neutral", ("gender-neutral", "androgynous", "non-binary", "nonbinary")),
    ("female", ("woman", "women", "female", "girl", "lady", "feminine", "she", "her", "grandmother", "mother")),
    ("male", ("man", "men", "male", "boy", "guy", "gentleman", "masculine", "he", "his", "grandfather", "father")),
)
_AGE = (
    ("child", ("child", "kid", "little girl", "little boy", "toddler")),
    ("elderly", ("elderly", "older", "old", "aged", "senior", "grandfather", "grandmother", "seventies", "eighties")),
    ("middle-aged", ("middle-aged", "middle aged", "mature", "forties", "fifties")),
    ("young adult", ("young", "youthful", "teen", "teenage", "teenager", "twenties", "college")),
)
_PITCH = (
    ("low", ("deep", "low-pitched", "low pitched", "low", "bass", "baritone")),
    ("high", ("high-pitched", "high pitched", "squeaky", "soprano", "falsetto", "high")),
)
_PACE = (
    ("slow", ("slow", "slowly", "unhurried", "measured", "deliberate", "drawl", "leisurely")),
    ("fast", ("fast", "quick", "quickly", "rapid", "rapidly", "brisk", "hurried")),
)
_ACCENTS = (
    "american",
    "british",
    "english",
    "scottish",
    "irish",
    "welsh",
    "australian",
    "canadian",
    "new zealand",
    "south african",
    "indian",
    "southern",
    "texan",
    "new york",
    "french",
    "german",
    "italian",
    "spanish",
    "mexican",
    "russian",
    "japanese",
    "chinese",
    "korean",
    "nigerian",
    "jamaican",
    "cockney",
    "posh",
)
_TONES = (
    "warm",
    "calm",
    "gravelly",
    "raspy",
    "husky",
    "breathy",
    "soft",
    "gentle",
    "bright",
    "cheerful",
    "authoritative",
    "confident",
    "friendly",
    "smooth",
    "rich",
    "crisp",
    "clear",
    "nasal",
    "sarcastic",
    "serious",
    "playful",
    "energetic",
    "whispery",
    "harsh",
    "mellow",
    "sultry",
    "robotic",
    "soothing",
    "dramatic",
    "excited",
    "tired",
    "sad",
    "angry",
    "nervous",
    "wise",
    "stern",
    "formal",
    "casual",
    "melancholic",
    "upbeat",
    "resonant",
)


def _contains(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", text) is not None


def _first(text: str, table) -> str | None:
    for label, phrases in table:
        if any(_contains(text, phrase) for phrase in phrases):
            return label
    return None


def describe_voice(description: str) -> dict[str, Any]:
    """Return the attributes Voicebox reads from ``description`` and tips for what is missing.

    Raises ``ValueError`` for an empty or over-long description.
    """
    cleaned = " ".join((description or "").split())
    if not cleaned:
        raise ValueError(
            "The description is empty. Describe who is speaking and how, for example "
            "'A warm, gravelly older man with a slow Scottish accent'."
        )
    if len(cleaned) > MAX_DESCRIPTION_CHARS:
        raise ValueError(f"The description is {len(cleaned)} characters; the limit is {MAX_DESCRIPTION_CHARS}.")

    text = cleaned.lower()
    accent = next((a for a in _ACCENTS if _contains(text, a)), None)
    attributes = {
        "gender": _first(text, _GENDER),
        "age": _first(text, _AGE),
        "pitch": _first(text, _PITCH),
        "pace": _first(text, _PACE),
        "accent": accent,
        "tone": [t for t in _TONES if _contains(text, t)],
    }

    tips = []
    if attributes["gender"] is None:
        tips.append("Say who is speaking (a man, a woman, a child) for a more stable voice.")
    if attributes["age"] is None:
        tips.append("Add an age (young, middle-aged, older).")
    if not attributes["tone"] and attributes["pitch"] is None:
        tips.append("Add a quality of the voice, such as warm, deep, bright or raspy.")

    return {"description": cleaned, "attributes": attributes, "tips": tips}


# Starting points offered above the description box when designing a voice.
# Each one differs from the others in at least two of gender, age, pitch, pace
# and accent so a preview of each sounds clearly different. The app shows a
# translated label per id; the description itself is what the engine reads,
# and it stays in English because that is what the design model follows best.
STARTING_POINTS: tuple[tuple[str, str], ...] = (
    (
        "narrator",
        "A warm middle-aged man with a deep, rich voice and an unhurried American accent, "
        "narrating a nature documentary.",
    ),
    (
        "newsreader",
        "A confident middle-aged woman with a clear, crisp voice and a brisk, formal British "
        "accent, reading the evening headlines.",
    ),
    (
        "bedtime",
        "A gentle elderly grandmother with a soft voice and a light Irish accent, telling a "
        "bedtime story slowly.",
    ),
    (
        "whisper",
        "A young woman with a whispery, breathy, low voice and a faint French accent, speaking "
        "slowly and close to the microphone.",
    ),
    (
        "sage",
        "An old man with a gravelly, low voice and a measured Scottish accent, wise and calm.",
    ),
    (
        "hype",
        "An energetic young man with a bright, high voice and an Australian accent, talking "
        "fast like a sports commentator.",
    ),
    (
        "kid",
        "A cheerful child with a high-pitched voice and an American accent, speaking quickly "
        "and full of excitement.",
    ),
    (
        "villain",
        "A middle-aged man with a high, nasal voice and a posh English accent, speaking "
        "quickly with cold, sarcastic precision.",
    ),
    (
        "helpdesk",
        "A friendly young woman with a bright, upbeat voice and a Canadian accent, speaking at "
        "a quick, easy pace.",
    ),
    (
        "meditation",
        "A calm, soothing woman in her fifties with a low, mellow voice and an Indian accent, "
        "speaking slowly with long pauses.",
    ),
    (
        "radio",
        "A husky young man with a low, smooth voice and a lazy Southern drawl, hosting a "
        "late-night radio show.",
    ),
    (
        "professor",
        "An older woman with a high, crisp voice and a formal South African accent, lecturing "
        "at a brisk pace.",
    ),
    (
        "gamer",
        "A teenage boy with a nasal, excited voice and a New York accent, talking rapidly "
        "while streaming a game.",
    ),
)


def starting_points() -> list[dict[str, Any]]:
    """Each starting point with the attributes Voicebox reads from its description."""
    return [
        {"id": point_id, **describe_voice(description)}
        for point_id, description in STARTING_POINTS
    ]
