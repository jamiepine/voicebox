"""Translate dub lines with an LLM, keeping every answer tied to its line.

Lines go out in batches of about 20, with three lines of context on each side,
the speaker names, the glossary and a character budget per line. The model
must answer with JSON keyed by line id, and copy the first two words of each
line's source next to its translation. Small models like to merge a sentence
that runs over two lines and then slide every later answer up by one; the
copied words expose that, so a misaligned answer counts as missing. Missing
lines are retried once on their own and then marked failed, never shifted
onto their neighbours.

The bring-your-own endpoint (Settings -> LLM) is used when it is set.
Otherwise the built-in Qwen3 model runs locally, and the project carries a
notice that its quality is basic.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import unicodedata

from sqlalchemy.orm import Session

from ...database import DubLine, DubLineTranslation, DubProject
from . import projects, timing
from .jobs import JobContext, StageError, stage

logger = logging.getLogger(__name__)

BATCH_SIZE = 20
CONTEXT_LINES = 3
SHORTEN_FACTOR = 0.9

LANGUAGE_NAMES = {
    "ar": "Arabic", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "fi": "Finnish", "fr": "French", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian",
    "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ko": "Korean", "ms": "Malay", "nl": "Dutch",
    "no": "Norwegian", "pl": "Polish", "pt": "Portuguese", "pt-BR": "Brazilian Portuguese", "ro": "Romanian",
    "ru": "Russian", "sv": "Swedish", "sw": "Swahili", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian",
    "vi": "Vietnamese", "zh": "Chinese (Simplified)",
}

BUILTIN_NOTICE = (
    "Translated with the built-in Qwen3 model because no LLM is set up. It's fine for major "
    "languages and weak for rarer ones. Set up an LLM in Settings for better translations."
)

SYSTEM_PROMPT = (
    "You translate dialogue for dubbing. Translate each line's text into the target language so it "
    "sounds natural when spoken aloud, keeps the meaning, tone and register, and fits the speaker. "
    "Each line has max_chars: aim to stay at or under it, because the translation must be spoken in "
    "the same time as the original; prefer a shorter natural phrasing to a literal one. Use the "
    "context lines only to understand the scene; do not translate them. Translate every line on its "
    "own: never move words between lines, never merge or skip lines, even when a sentence continues on "
    "the next line. Apply the glossary exactly, and leave names listed under keep unchanged. Reply with "
    "JSON only, no commentary, in the form "
    '{"translations": [{"id": "<line id>", "src": "<first two words of that line\'s source text>", '
    '"text": "<translation>"}]} with exactly one entry per line id.'
)

SHORTEN_PROMPT = (
    "You shorten dubbing translations. For each line, rewrite text in the same language so it is at "
    "most max_chars characters, keeps the meaning and register, and sounds natural spoken aloud. "
    "Drop filler and secondary detail and prefer short words; a looser paraphrase is better than a "
    "line that runs long. If max_chars can't be reached, return the shortest natural version you can, "
    "always shorter than the current text. "
    "Apply the glossary and keep listed names unchanged. Reply with JSON only: "
    '{"translations": [{"id": "<line id>", "text": "<shorter text>"}]} with one entry per line id.'
)


def language_name(code: str | None) -> str:
    if not code:
        return "the original language"
    return LANGUAGE_NAMES.get(code) or LANGUAGE_NAMES.get(code.split("-")[0]) or code


# -- the model ----------------------------------------------------------------


def llm_status(project_options=None) -> dict:
    """Which LLM translation would use right now."""
    from ...backends import _custom_llm_endpoint, _custom_llm_model, get_llm_backend_for_engine
    from ...backends import get_backend_type

    if _custom_llm_endpoint and _custom_llm_model:
        return {"kind": "custom", "model": _custom_llm_model, "ready": True, "notice": None}
    size = builtin_size(project_options)
    try:
        cached = get_llm_backend_for_engine("qwen_llm")._is_model_cached(size)
    except Exception:  # noqa: BLE001
        cached = False
    return {
        "kind": "builtin",
        "model": f"qwen3-{size.lower()}",
        "size": size,
        "ready": cached,
        "backend": get_backend_type(),
        "notice": BUILTIN_NOTICE,
    }


def builtin_size(project_options=None) -> str:
    requested = getattr(project_options, "translation_model", None) if project_options else None
    return requested or "4B"


async def _resolve_backend(project: DubProject):
    """(backend, origin, model_size) for this project, or a StageError with an install action."""
    from ...backends import get_llm_backend, load_llm_model
    from ...backends.openai_compat_backend import OpenAICompatLLMBackend

    backend = get_llm_backend()
    if isinstance(backend, OpenAICompatLLMBackend):
        return backend, "llm", None
    size = builtin_size(projects.options_of(project))
    if not backend._is_model_cached(size):
        raise StageError(
            f"No LLM is set up and the built-in Qwen3 {size} model isn't downloaded. Set up an LLM in "
            f"Settings, download Qwen3 {size} in Models, or paste a translation.",
            code="model_missing",
            action={"kind": "install_model", "model": f"qwen3-{size.lower()}", "alternative": "setup_llm"},
        )
    await load_llm_model(backend, size)
    return backend, "builtin", size


# -- prompts and replies ------------------------------------------------------


def glossary_for(project: DubProject, language: str) -> tuple[list[dict], list[str]]:
    pairs, keep = [], []
    for entry in project.glossary or []:
        if entry.get("language") and entry["language"] != language:
            continue
        if entry.get("keep"):
            keep.append(entry["source"])
        elif entry.get("target"):
            pairs.append({"source": entry["source"], "target": entry["target"]})
    return pairs, keep


def build_payload(
    project: DubProject,
    language: str,
    batch: list[DubLine],
    before: list[DubLine],
    after: list[DubLine],
    ids: dict[str, str],
    budgets: dict[str, int],
    speaker_names: dict[str | None, str],
) -> dict:
    pairs, keep = glossary_for(project, language)
    source_language = project.source_language or project.detected_language

    def ctx(line: DubLine) -> dict:
        return {"speaker": speaker_names.get(line.speaker_id, "Speaker"), "text": line.source_text}

    payload = {
        "source_language": language_name(source_language),
        "target_language": language_name(language),
        "lines": [
            {
                "id": ids[line.id],
                "speaker": speaker_names.get(line.speaker_id, "Speaker"),
                "text": line.source_text,
                "max_chars": budgets[line.id],
                **({"direction": line.direction} if line.direction else {}),
            }
            for line in batch
        ],
    }
    if before:
        payload["context_before"] = [ctx(line) for line in before]
    if after:
        payload["context_after"] = [ctx(line) for line in after]
    if pairs:
        payload["glossary"] = pairs
    if keep:
        payload["keep"] = keep
    return payload


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_reply(text: str) -> dict[str, str]:
    """{id: text} from a model reply; tolerates fences, thinking blocks and chatter around the JSON."""
    return {key: entry["text"] for key, entry in parse_entries(text).items()}


def parse_entries(text: str) -> dict[str, dict]:
    """{id: {"text": str, "src": str | None}} from a model reply."""
    text = _THINK.sub("", text or "").strip()
    text = _FENCE.sub("", text).strip()
    start = text.find("{")
    candidates = []
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:index + 1])
                    break
        start = text.find("{", start + 1) if not candidates else -1
    for blob in candidates:
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            continue
        entries = data.get("translations") if isinstance(data, dict) else None
        if entries is None and isinstance(data, dict):
            entries = [{"id": k, "text": v} for k, v in data.items() if isinstance(v, str)]
        result: dict[str, dict] = {}
        for entry in entries or []:
            if isinstance(entry, dict) and "id" in entry and isinstance(entry.get("text"), str):
                src = entry.get("src")
                result[str(entry["id"])] = {
                    "text": entry["text"].strip(),
                    "src": src.strip() if isinstance(src, str) else None,
                }
        return result
    return {}


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def echo_matches(echo: str | None, source_text: str) -> bool:
    """Whether the copied source words belong to this line (and not a neighbour).

    No echo can't be checked and passes; an echo passes when its first word is
    among the line's first three words.
    """
    if not echo:
        return True
    echoed, source = _words(echo), _words(source_text)
    if not echoed or not source:
        return True
    return echoed[0] in source[:3]


def length_suspect(text: str, source_text: str, budget: int | None) -> bool:
    """A translation far longer or shorter than its line usually belongs to another line."""
    src = len(source_text.strip())
    if src < 12:
        return False
    limit = max(src * 2.5, (budget or 0) * 2.0, 40)
    return len(text) > limit or len(text) < src * 0.2


# Target scripts: a translation into these languages must contain these characters.
_SCRIPT_RANGES = {
    "ja": [(0x3040, 0x30FF), (0x4E00, 0x9FFF)],
    "zh": [(0x4E00, 0x9FFF)],
    "ko": [(0xAC00, 0xD7AF), (0x1100, 0x11FF)],
    "ru": [(0x0400, 0x04FF)], "uk": [(0x0400, 0x04FF)],
    "el": [(0x0370, 0x03FF)],
    "ar": [(0x0600, 0x06FF)],
    "he": [(0x0590, 0x05FF)],
    "hi": [(0x0900, 0x097F)],
    "th": [(0x0E00, 0x0E7F)],
}


def _share_in(text: str, ranges) -> float:
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    if not letters:
        return 1.0
    hits = sum(1 for c in letters if any(lo <= ord(c) <= hi for lo, hi in ranges))
    return hits / len(letters)


def script_problem(language: str, text: str, source_text: str) -> bool:
    """True when the translation looks like it's in the wrong language or script."""
    code = language.split("-")[0]
    if not text.strip():
        return False
    if code in _SCRIPT_RANGES:
        return _share_in(text, _SCRIPT_RANGES[code]) < 0.3
    # Latin-script targets: flag non-Latin output, and a verbatim copy of a long source line.
    latin = [(0x0041, 0x024F)]
    if _share_in(text, latin) < 0.5:
        return True
    return len(source_text) > 20 and text.strip().lower() == source_text.strip().lower()


# -- the stages -----------------------------------------------------------------


def _speaker_names(db: Session, project: DubProject) -> dict[str | None, str]:
    return {s.id: s.name for s in projects.speakers_of(db, project.id)}


def line_budgets(db: Session, project: DubProject, language: str) -> dict[str, int]:
    lines = projects.lines_of(db, project.id)
    slot_by_id = timing.slots(lines)
    rates = {s.id: (s.rates or {}).get(language) for s in projects.speakers_of(db, project.id)}
    return {
        line.id: timing.budget_chars(slot_by_id[line.id], rates.get(line.speaker_id) or timing.default_rate(language))
        for line in lines
    }


async def _ask(backend, size, system: str, payload: dict, expected: set[str], max_tokens: int,
               sources: dict[str, str] | None = None) -> dict[str, str]:
    """Answers for ``expected`` ids; with ``sources``, answers whose echo doesn't match are dropped."""
    prompt = json.dumps(payload, ensure_ascii=False)
    reply = await backend.generate(prompt, system=system, max_tokens=max_tokens, temperature=0.3, model_size=size)
    answers = {}
    for key, entry in parse_entries(reply).items():
        if key not in expected or not entry["text"]:
            continue
        if sources is not None and not echo_matches(entry["src"], sources.get(key, "")):
            logger.info("Translation for %s echoed %r, which isn't its source; retrying it", key, entry["src"])
            continue
        answers[key] = entry["text"]
    return answers


def _max_tokens(batch: list[DubLine], budgets: dict[str, int]) -> int:
    chars = sum(max(len(line.source_text), budgets[line.id]) for line in batch)
    return min(256 + chars * 3, 6000)


async def translate_lines(
    ctx: JobContext | None,
    db: Session,
    project: DubProject,
    language: str,
    lines: list[DubLine],
    *,
    shorten: bool = False,
) -> dict:
    """Translate (or shorten) ``lines`` into ``language``; returns counts."""
    backend, origin, size = await _resolve_backend(project)
    if origin == "builtin":
        projects.add_warning(project, "builtin_llm", BUILTIN_NOTICE)
    else:
        projects.clear_warning(project, "builtin_llm")
    db.commit()

    all_lines = projects.lines_of(db, project.id)
    index_of = {line.id: i for i, line in enumerate(all_lines)}
    budgets = line_budgets(db, project, language)
    names = _speaker_names(db, project)
    rows = {line.id: projects.translation_for(db, line, language) for line in lines}
    for line in lines:
        rows[line.id].budget_chars = budgets[line.id]
    db.commit()

    ordered = sorted(lines, key=lambda line: index_of[line.id])
    batches = [ordered[i:i + BATCH_SIZE] for i in range(0, len(ordered), BATCH_SIZE)]
    done = failed = 0
    errors: list[str] = []
    for number, batch in enumerate(batches):
        if ctx is not None:
            await ctx.progress(number / max(len(batches), 1), f"{'Shortening' if shorten else 'Translating'} "
                               f"{done + failed + 1}–{done + failed + len(batch)} of {len(ordered)}")
        ids = {line.id: f"L{index_of[line.id] + 1}" for line in batch}
        back = {v: k for k, v in ids.items()}
        if shorten:
            limits = {line.id: max(int(budgets[line.id] * SHORTEN_FACTOR), 4) for line in batch}
            pairs, keep = glossary_for(project, language)
            payload = {
                "language": language_name(language),
                "lines": [{"id": ids[line.id], "text": rows[line.id].text, "chars": len(rows[line.id].text),
                           "max_chars": limits[line.id]}
                          for line in batch],
                **({"glossary": pairs} if pairs else {}),
                **({"keep": keep} if keep else {}),
            }
            system = SHORTEN_PROMPT
        else:
            first, last = index_of[batch[0].id], index_of[batch[-1].id]
            before = all_lines[max(first - CONTEXT_LINES, 0):first]
            after = all_lines[last + 1:last + 1 + CONTEXT_LINES]
            payload = build_payload(project, language, batch, before, after, ids, budgets, names)
            system = SYSTEM_PROMPT
        expected = set(back)
        sources = None if shorten else {ids[line.id]: line.source_text for line in batch}
        answers: dict[str, str] = {}
        error: str | None = None
        for attempt in range(2):
            missing = expected - set(answers)
            if not missing:
                break
            if attempt:
                payload = {**payload, "lines": [entry for entry in payload["lines"] if entry["id"] in missing]}
            try:
                got = await _ask(backend, size, system, payload, missing, _max_tokens(batch, budgets), sources)
                answers.update(got)
                error = None
            except Exception as exc:  # noqa: BLE001 - recorded per line
                error = str(exc) or exc.__class__.__name__
                logger.warning("Translation batch failed: %s", error)
                if attempt == 0:
                    await asyncio.sleep(1.5)
        for line in batch:
            row = rows[line.id]
            text = answers.get(ids[line.id])
            if text:
                if shorten:
                    row.suggestion = text
                else:
                    row.text = text
                    row.origin = origin
                    row.status = "ready"
                    row.error = None
                    row.suggestion = None
                    row.flags = []
                    if script_problem(language, text, line.source_text):
                        row.flags.append("wrong_language")
                    elif length_suspect(text, line.source_text, row.budget_chars):
                        row.flags.append("length_mismatch")
                done += 1
            else:
                if not shorten:
                    row.status = "failed"
                row.error = error or "The model's reply didn't include this line, or didn't line up with it."
                failed += 1
        if error:
            errors.append(error)
        db.commit()
        if ctx is not None:
            ctx.check_cancel()

    if origin == "builtin":
        await asyncio.to_thread(backend.unload_model)
    if ordered and done == 0 and errors:
        raise StageError(f"Translation failed: {errors[-1]}", code="llm_failed", action={"kind": "setup_llm"})
    return {"done": done, "failed": failed, "origin": origin}


def lines_to_translate(db: Session, project: DubProject, language: str, line_ids: list[str] | None,
                       overwrite: bool = False) -> list[DubLine]:
    lines = projects.lines_of(db, project.id)
    translations = projects.translations_of(db, project.id, language)
    chosen = []
    for line in lines:
        if not line.source_text.strip():
            continue
        if line_ids is not None:
            if line.id in line_ids and not line.locked:
                chosen.append(line)
            continue
        if line.locked:
            continue
        row = translations.get(line.id)
        if overwrite or row is None or row.status != "ready" or not row.text:
            chosen.append(line)
    return chosen


@stage("translate", "Translating")
async def run_translate(ctx: JobContext) -> None:
    project = ctx.project()
    language = ctx.language
    lines = lines_to_translate(ctx.db, project, language, ctx.params.get("line_ids"), ctx.params.get("overwrite", False))
    if not lines:
        await ctx.progress(1.0)
        return
    result = await translate_lines(ctx, ctx.db, project, language, lines)
    job = ctx.job()
    job.result = {**(job.result or {}), "translate": result}
    ctx.db.commit()
    await ctx.progress(1.0)


@stage("shorten", "Shortening")
async def run_shorten(ctx: JobContext) -> None:
    project = ctx.project()
    language = ctx.language
    wanted = set(ctx.params.get("line_ids") or [])
    translations = projects.translations_of(ctx.db, project.id, language)
    lines = [
        line for line in projects.lines_of(ctx.db, project.id)
        if line.id in wanted and not line.locked and translations.get(line.id) and translations[line.id].text
    ]
    if lines:
        result = await translate_lines(ctx, ctx.db, project, language, lines, shorten=True)
        job = ctx.job()
        job.result = {**(job.result or {}), "shorten": result}
        ctx.db.commit()
    await ctx.progress(1.0)


# -- paste -----------------------------------------------------------------------

_NUMBERED = re.compile(r"^\s*\[?(\d{1,5})[\].):\t-]?\s+(.*\S)\s*$")


def plan_paste(db: Session, project: DubProject, language: str, text: str) -> dict:
    """Map pasted text onto lines: by time overlap (SRT/VTT), by number, or by position.

    Returns rows of {line_id, position, before, after} plus what didn't match.
    """
    from . import subtitles

    lines = projects.lines_of(db, project.id)
    translations = projects.translations_of(db, project.id, language)
    mapping: dict[str, str] = {}
    unmatched: list[str] = []
    if subtitles.looks_like_subtitles(text):
        shape = "timed"
        cues = subtitles.parse(text)
        used = set()
        for line in lines:
            hits = []
            for i, cue in enumerate(cues):
                overlap = min(line.end, cue.end) - max(line.start, cue.start)
                cue_len = max(cue.end - cue.start, 0.001)
                if overlap > 0 and (overlap / cue_len >= 0.5 or overlap / max(line.end - line.start, 0.001) >= 0.5):
                    hits.append(i)
            hits = [i for i in hits if i not in used]
            if hits:
                used.update(hits)
                mapping[line.id] = " ".join(cues[i].text for i in hits)
        unmatched = [cues[i].text for i in range(len(cues)) if i not in used]
    else:
        rows = [row for row in text.replace("\r", "").split("\n") if row.strip()]
        numbered = [(_NUMBERED.match(row)) for row in rows]
        if rows and all(numbered):
            shape = "numbered"
            for match in numbered:
                position = int(match.group(1)) - 1
                if 0 <= position < len(lines):
                    mapping[lines[position].id] = match.group(2).strip()
                else:
                    unmatched.append(match.group(2).strip())
        else:
            shape = "plain"
            for line, row in zip(lines, rows):
                mapping[line.id] = row.strip()
            unmatched = [row.strip() for row in rows[len(lines):]]
    preview = []
    for line in lines:
        current = translations.get(line.id)
        preview.append({
            "line_id": line.id,
            "position": line.position,
            "source_text": line.source_text,
            "before": current.text if current else "",
            "after": mapping.get(line.id),
            "matched": line.id in mapping,
            "locked": bool(line.locked),
        })
    return {"shape": shape, "rows": preview, "unmatched": unmatched,
            "matched": sum(1 for row in preview if row["matched"])}


def apply_paste(db: Session, project: DubProject, language: str, text: str, origin: str = "paste") -> dict:
    plan = plan_paste(db, project, language, text)
    by_id = {line.id: line for line in projects.lines_of(db, project.id)}
    applied = 0
    for row in plan["rows"]:
        if not row["matched"] or row["locked"]:
            continue
        line = by_id[row["line_id"]]
        translation = projects.translation_for(db, line, language)
        translation.text = row["after"]
        translation.origin = origin
        translation.status = "ready" if row["after"] else "none"
        translation.error = None
        translation.suggestion = None
        translation.flags = ["wrong_language"] if script_problem(language, row["after"], line.source_text) else []
        applied += 1
    db.commit()
    plan["applied"] = applied
    return plan
