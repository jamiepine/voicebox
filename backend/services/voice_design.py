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
