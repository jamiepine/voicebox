"""Script-zip import, TTS text sanitising and chunk planning for long-form audiobook generation.

Pure standard library (``inflect`` is used lazily when present) so it can be unit-tested without
torch. Preview a script zip from the repo root with::

    python -m backend.utils.script_text revised.zip --out preview/
"""

import argparse
import functools
import io
import json
import math
import os
import re
import sys
import unicodedata
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import IO, Any, Literal, Self, get_args
from xml.etree import ElementTree

StutterStyle = Literal["drop", "comma", "ellipsis", "keep"]
ChunkKind = Literal["heading", "body"]
Boundary = Literal["sentence", "paragraph", "heading", "end"]
BOUNDARIES: tuple[str, ...] = get_args(Boundary)

MAX_ZIP_ENTRIES = 500
MAX_ZIP_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_DOCX_BYTES = 20 * 1024 * 1024
MAX_DOCX_PART_BYTES = 64 * 1024 * 1024
MAX_CHANGES = 2000

CODEC_FRAMES_PER_SECOND = 12  # Qwen3-TTS 12 Hz codec: one new token per frame
TOKEN_HEADROOM = 1.6
TOKEN_OVERHEAD = 48
MIN_NEW_TOKENS = 96
MAX_NEW_TOKENS = 4096


@dataclass
class ChapterSource:
    """One chapter found in a script zip.

    Attributes:
        key: Stable id: folder path inside the zip (after wrapper strip), or the docx stem for root files.
        title: Folder name with a trailing " Expand" removed, whitespace-normalised.
        folder: Folder path inside the zip ("" for a docx at the zip root).
        docx_names: Zip entries the text came from, in the order they were concatenated.
        paragraphs: Raw paragraph text with empty paragraphs dropped.
        warnings: Problems specific to this chapter.
    """

    key: str
    title: str
    folder: str
    docx_names: list[str]
    paragraphs: list[str]
    warnings: list[str] = field(default_factory=list)


@dataclass
class Change:
    """One edit made by the sanitizer, for the review UI."""

    rule: str
    before: str
    after: str
    paragraph: int


@dataclass
class SanitizeOptions:
    """Options for :func:`sanitize_paragraphs`.

    Attributes:
        stutter_style: How deliberate stutters like "ev-evaluate" are rendered: "drop" -> "evaluate",
            "comma" -> "ev, evaluate", "ellipsis" -> "ev... evaluate", "keep" leaves the hyphen.
        expand_numbers: Spell out digits and the symbols % $ & + = / @ as words.
        expand_abbreviations: Expand e.g., i.e., vs., etc., Mr., Dr. and similar.
        split_fused_headings: Detect Title-Case headings fused into the following sentence.
        lexicon: Whole-word, case-sensitive replacements applied before every other rule.
    """

    stutter_style: StutterStyle = "drop"
    expand_numbers: bool = True
    expand_abbreviations: bool = True
    split_fused_headings: bool = True
    lexicon: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.stutter_style not in get_args(StutterStyle):
            raise ValueError(f"Unknown stutter_style {self.stutter_style!r}")
        self.lexicon = dict(self.lexicon or {})

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any] | None) -> Self:
        """Build options from a settings dict, ignoring unknown keys and ``None`` values."""
        return cls(**_known_fields(cls, settings))


@dataclass
class Sentence:
    """A sentence of clean text."""

    text: str
    is_heading: bool


@dataclass
class SanitizedParagraph:
    """A paragraph of clean text split into sentences."""

    sentences: list[Sentence]


@dataclass
class SanitizeResult:
    """Output of :func:`sanitize_paragraphs`.

    Attributes:
        paragraphs: Clean paragraphs, split into sentences with heading flags.
        clean_text: Paragraphs joined by a blank line, sentences by a space (what the user edits).
        changes: Edits made, capped at ``MAX_CHANGES`` entries.
        warnings: Things the user may want to review.
        removed_chars: Characters removed as unpronounceable, with counts.
    """

    paragraphs: list[SanitizedParagraph]
    clean_text: str
    changes: list[Change]
    warnings: list[str]
    removed_chars: dict[str, int]


@dataclass
class ChunkPlan:
    """One TTS generation unit.

    Attributes:
        boundary: What follows the chunk: "sentence" (it ends mid-paragraph), "paragraph" (it ends a
            paragraph), "heading" (the next chunk opens a new section) or "end" (last chunk). The
            stitcher turns it into a pause with the project's current gap settings;
            ``pause_after_ms`` is that pause for the options the plan was made with.
    """

    index: int
    text: str
    chars: int
    words: int
    kind: ChunkKind
    pause_after_ms: int
    max_new_tokens: int
    est_seconds: float
    boundary: Boundary = "sentence"


@dataclass
class PlanOptions:
    """Options for :func:`plan_chunks`."""

    target_chars: int = 400
    min_chars: int = 150
    max_chars: int = 600
    sentence_gap_ms: int = 550
    paragraph_gap_ms: int = 850
    heading_gap_ms: int = 1300
    words_per_second: float = 2.6

    def __post_init__(self) -> None:
        if self.max_chars < 1:
            raise ValueError("max_chars must be at least 1")
        if self.words_per_second <= 0:
            raise ValueError("words_per_second must be positive")

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any] | None) -> Self:
        """Build options from a settings dict, ignoring unknown keys and ``None`` values."""
        return cls(**_known_fields(cls, settings))


def _known_fields(cls: type, settings: Mapping[str, Any] | None) -> dict[str, Any]:
    names = {f.name for f in fields(cls)}
    return {key: value for key, value in (settings or {}).items() if key in names and value is not None}


def _natural_key(text: str) -> list[Any]:
    """Sort key that orders "Chapter 2" before "Chapter 10"."""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", text)]


def _local_name(tag: Any) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


# Elements whose text must not be read: deleted/moved-away revisions, field codes, and property
# blocks (w:pPr/w:tabs/w:tab defines tab stops, which would otherwise become spaces).
_DOCX_SKIP = frozenset({"delText", "instrText", "del", "moveFrom", "pPr", "rPr", "sectPr", "Fallback"})
_DOCX_SPACE = frozenset({"tab", "br", "cr"})


def _docx_runs(element: ElementTree.Element, parts: list[str], nested: list[str]) -> None:
    for child in element:
        name = _local_name(child.tag)
        if name in _DOCX_SKIP:
            continue
        if name == "p":
            # A paragraph inside a paragraph is a text box; emit it after its anchor paragraph.
            inner_nested: list[str] = []
            inner_parts: list[str] = []
            _docx_runs(child, inner_parts, inner_nested)
            text = "".join(inner_parts).strip()
            if text:
                nested.append(text)
            nested.extend(inner_nested)
        elif name == "t":
            parts.append(child.text or "")
        elif name in _DOCX_SPACE:
            parts.append(" ")
        elif name == "noBreakHyphen":
            parts.append("-")
        else:
            _docx_runs(child, parts, nested)


def _docx_paragraph_list(element: ElementTree.Element, out: list[str]) -> None:
    for child in element:
        name = _local_name(child.tag)
        if name == "Fallback":
            continue
        if name == "p":
            parts: list[str] = []
            nested: list[str] = []
            _docx_runs(child, parts, nested)
            text = "".join(parts).strip()
            if text:
                out.append(text)
            out.extend(nested)
        else:
            _docx_paragraph_list(child, out)


def _docx_main_part(docx: zipfile.ZipFile) -> zipfile.ZipInfo:
    names = set(docx.namelist())
    part = "word/document.xml"
    if part not in names:
        try:
            types_info = docx.getinfo("[Content_Types].xml")
        except KeyError as e:
            raise ValueError("not a Word document (no word/document.xml)") from e
        if types_info.file_size > MAX_DOCX_PART_BYTES:
            raise ValueError("[Content_Types].xml is too large")
        try:
            types_root = ElementTree.fromstring(docx.read(types_info))
        except ElementTree.ParseError as e:
            raise ValueError("not a Word document (unreadable [Content_Types].xml)") from e
        part = ""
        for override in types_root:
            if override.get("ContentType", "").endswith(".main+xml") and "word" in override.get("ContentType", ""):
                candidate = override.get("PartName", "").lstrip("/")
                if candidate in names:
                    part = candidate
                    break
        if not part:
            raise ValueError("not a Word document (no main document part)")
    info = docx.getinfo(part)
    if info.file_size > MAX_DOCX_PART_BYTES:
        raise ValueError(f"{part} is too large ({info.file_size} bytes)")
    return info


def docx_paragraphs(data: bytes) -> list[str]:
    """Extract paragraph text from a .docx file held in memory.

    Body paragraphs (including those inside tables, content controls and text boxes) are returned
    in document order. Runs are joined, tabs and line breaks become spaces, and deleted revisions
    and field codes are skipped. Headers, footers and footnotes are ignored.

    Args:
        data: The .docx file contents.

    Returns:
        Non-empty paragraph strings, stripped of surrounding whitespace.

    Raises:
        ValueError: If the data is not a readable Word document.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as docx:
            xml_bytes = docx.read(_docx_main_part(docx))
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, zlib.error) as e:
        raise ValueError(f"not a valid .docx file ({e})") from e
    try:
        root = ElementTree.fromstring(xml_bytes)
    except ElementTree.ParseError as e:
        raise ValueError(f"unreadable document XML ({e})") from e
    body = next((child for child in root if _local_name(child.tag) == "body"), root)
    paragraphs: list[str] = []
    _docx_paragraph_list(body, paragraphs)
    return paragraphs


_JUNK_NAMES = frozenset({".ds_store", "thumbs.db", "desktop.ini"})
_EXPAND_SUFFIX_RE = re.compile(r"\s+expand\s*$", re.IGNORECASE)


def _zip_entry_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if not info.flag_bits & 0x800:
        # Without the UTF-8 flag zipfile decodes names as cp437, but most tools actually wrote UTF-8.
        try:
            name = name.encode("cp437").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return name.replace("\\", "/")


def _is_junk_entry(parts: list[str]) -> bool:
    base = parts[-1]
    return (
        "__MACOSX" in parts
        or base.startswith(("~$", "._"))
        or base.lower() in _JUNK_NAMES
        or any(part.startswith(".") for part in parts[:-1])
    )


def _chapter_title(name: str) -> str:
    title = " ".join(_EXPAND_SUFFIX_RE.sub("", name).split())
    return title or " ".join(name.split())


def read_script_zip(
    path_or_bytes: str | os.PathLike[str] | bytes | bytearray | IO[bytes],
) -> tuple[list[ChapterSource], list[str]]:
    """Read a zip of chapter folders, each holding a .docx voiceover script.

    Nothing is extracted to disk. Junk entries (``__MACOSX/``, ``~$`` lock files, ``.DS_Store``)
    and non-.docx files are skipped. Each .docx belongs to the chapter named after its immediate
    parent folder; several .docx in one folder are concatenated in natural name order, and a .docx
    at the zip root is a chapter of its own titled by its file stem. One wrapper folder shared by
    every script (``revised/<Chapter>/<x>.docx``) is stripped from keys, and a .docx directly inside
    it counts as a root file. Chapters are naturally sorted by key.

    Args:
        path_or_bytes: Path to the zip, its bytes, or a binary file object.

    Returns:
        Tuple of (chapters, warnings about the zip as a whole).

    Raises:
        ValueError: If the data is not a zip, exceeds the entry/size caps, or holds no readable scripts.
    """
    if isinstance(path_or_bytes, bytes | bytearray | memoryview):
        path_or_bytes = io.BytesIO(bytes(path_or_bytes))
    try:
        archive = zipfile.ZipFile(path_or_bytes)
    except zipfile.BadZipFile as e:
        raise ValueError("Not a valid zip file") from e

    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise ValueError(f"Zip has {len(infos)} entries; the limit is {MAX_ZIP_ENTRIES}")
        total_size = sum(info.file_size for info in infos)
        if total_size > MAX_ZIP_UNCOMPRESSED_BYTES:
            raise ValueError(f"Zip expands to {total_size} bytes; the limit is {MAX_ZIP_UNCOMPRESSED_BYTES}")

        warnings: list[str] = []
        ignored: list[str] = []
        scripts: list[tuple[list[str], zipfile.ZipInfo, str]] = []
        for info in infos:
            name = _zip_entry_name(info)
            if info.is_dir() or name.endswith("/"):
                continue
            parts = [part for part in name.split("/") if part not in ("", ".")]
            if not parts:
                continue
            if ".." in parts:
                warnings.append(f"Skipped unsafe path {name!r}")
                continue
            if _is_junk_entry(parts):
                continue
            if not parts[-1].lower().endswith(".docx"):
                ignored.append(name)
                continue
            if info.file_size > MAX_DOCX_BYTES:
                raise ValueError(f"{name} is {info.file_size} bytes; the limit per script is {MAX_DOCX_BYTES}")
            scripts.append((parts, info, name))

        if ignored:
            shown = ", ".join(ignored[:5]) + (", ..." if len(ignored) > 5 else "")
            warnings.append(f"Ignored {len(ignored)} non-.docx file(s): {shown}")
        if not scripts:
            raise ValueError("No .docx scripts found in the zip")

        # Strip the wrapper folder every script shares when chapter folders sit below it; a script
        # directly inside the wrapper is then a root-level chapter. A zip holding just
        # "Chapter A/x.docx" keeps "Chapter A" as its chapter.
        strip = 1 if len({parts[0] for parts, _, _ in scripts}) == 1 and any(len(p) >= 3 for p, _, _ in scripts) else 0

        groups: dict[str, list[tuple[list[str], zipfile.ZipInfo, str]]] = {}
        titles: dict[str, str] = {}
        folders: dict[str, str] = {}
        roots: list[tuple[list[str], zipfile.ZipInfo, str]] = []
        for parts, info, name in scripts:
            if len(parts) - strip == 1:
                roots.append((parts, info, name))
                continue
            key = "/".join(parts[strip:-1])
            titles.setdefault(key, _chapter_title(parts[-2]))
            folders.setdefault(key, key)
            groups.setdefault(key, []).append((parts, info, name))
        # Root scripts are keyed after every folder, so "Chapter 1.docx" beside "Chapter 1/" becomes
        # "Chapter 1 (2)" whatever the entry order.
        for parts, info, name in sorted(roots, key=lambda entry: (_natural_key(entry[2]), entry[2])):
            stem = parts[-1][: -len(".docx")]
            key = stem
            suffix = 2
            while key in groups:
                key = f"{stem} ({suffix})"
                suffix += 1
            titles[key] = _chapter_title(stem)
            folders[key] = ""
            groups[key] = [(parts, info, name)]

        chapters: list[ChapterSource] = []
        for key in sorted(groups, key=_natural_key):
            entries = sorted(groups[key], key=lambda entry: _natural_key(entry[0][-1]))
            chapter_warnings: list[str] = []
            if len(entries) > 1:
                chapter_warnings.append(f"{len(entries)} .docx files in this folder were joined in name order")
            paragraphs: list[str] = []
            used: list[str] = []
            for parts, info, name in entries:
                try:
                    extracted = docx_paragraphs(archive.read(info))
                except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, zlib.error, ValueError) as e:
                    warnings.append(f"Skipped {name}: {e}")
                    continue
                if not extracted:
                    chapter_warnings.append(f"{parts[-1]} contains no text")
                paragraphs.extend(extracted)
                used.append(name)
            if not paragraphs:
                warnings.append(f"Skipped chapter {titles[key]!r}: no readable text")
                continue
            chapters.append(
                ChapterSource(
                    key=key,
                    title=titles[key],
                    folder=folders[key],
                    docx_names=used,
                    paragraphs=paragraphs,
                    warnings=chapter_warnings,
                )
            )

    if not chapters:
        raise ValueError("None of the .docx scripts in the zip contain readable text")
    return chapters, warnings


_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)  # fmt: skip
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_SCALES = ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (10**3, "thousand"))
_BUILTIN_NUMBER_LIMIT = 10**15
_ORDINAL_IRREGULAR = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def _below_hundred(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return f"{_TENS[tens]} {_ONES[ones]}" if ones else _TENS[tens]


def _below_thousand(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    words = []
    if hundreds:
        words.append(f"{_ONES[hundreds]} hundred")
    if rest:
        if hundreds:
            words.append("and")
        words.append(_below_hundred(rest))
    return " ".join(words)


@functools.lru_cache(maxsize=1)
def _inflect_engine() -> Any:
    try:
        import inflect  # lazy: optional dependency, only needed for numbers >= 10**15
    except ImportError:
        return None
    return inflect.engine()


def _digit_words(digits: str) -> str:
    return " ".join(_ONES[int(d)] for d in digits if d.isdigit())


def number_to_words(n: int) -> str:
    """Spell an integer the way it should be spoken ("one thousand two hundred and fifty").

    Numbers below 10**15 use the built-in speller so output is identical with or without
    ``inflect``; larger ones use ``inflect`` when installed, else they are read digit by digit.
    """
    if n < 0:
        return f"minus {number_to_words(-n)}"
    if n == 0:
        return "zero"
    if n >= _BUILTIN_NUMBER_LIMIT:
        engine = _inflect_engine()
        spelled = ""
        if engine is not None:
            try:
                spelled = engine.number_to_words(n)
            except Exception:  # inflect rejects some huge values; digit-by-digit is still speakable
                spelled = ""
        if spelled:
            return " ".join(re.sub(r"[-,]", " ", spelled).split())
        return _digit_words(str(n))
    words = []
    for scale, name in _SCALES:
        if n >= scale:
            count, n = divmod(n, scale)
            words.append(f"{_below_thousand(count)} {name}")
    if n:
        if words and n < 100:
            words.append("and")
        words.append(_below_thousand(n))
    return " ".join(words)


def _year_words(year: int) -> str:
    if 2000 <= year <= 2009:
        return "two thousand" if year == 2000 else f"two thousand {_ONES[year - 2000]}"
    century, rest = divmod(year, 100)
    head = _below_hundred(century)
    if rest == 0:
        return f"{head} hundred"
    if rest < 10:
        return f"{head} oh {_ONES[rest]}"
    return f"{head} {_below_hundred(rest)}"


def _decimal_words(whole: int, fraction: str) -> str:
    return f"{number_to_words(whole)} point {_digit_words(fraction)}"


def _ordinal_words(n: int) -> str:
    words = number_to_words(n)
    head, _, last = words.rpartition(" ")
    if last in _ORDINAL_IRREGULAR:
        last = _ORDINAL_IRREGULAR[last]
    elif last.endswith("y"):
        last = f"{last[:-1]}ieth"
    else:
        last = f"{last}th"
    return f"{head} {last}" if head else last


def _plural_words(words: str) -> str:
    head, _, last = words.rpartition(" ")
    last = f"{last[:-1]}ies" if last.endswith("y") else f"{last}s"
    return f"{head} {last}" if head else last


def max_new_tokens_for_words(words: int, words_per_second: float = 2.6) -> int:
    """Token budget for a chunk: expected codec frames with 60% headroom, clamped to [96, 4096]."""
    tokens = math.ceil(words / words_per_second * CODEC_FRAMES_PER_SECOND * TOKEN_HEADROOM) + TOKEN_OVERHEAD
    return max(MIN_NEW_TOKENS, min(MAX_NEW_TOKENS, tokens))


_KEEP_HYPHEN = "\ue000"  # private-use placeholder protecting kept stutter hyphens from the compound rule


class _ChangeLog:
    def __init__(self) -> None:
        self.changes: list[Change] = []
        self.dropped = 0
        self.removed: Counter[str] = Counter()
        self.urls = 0

    def add(self, rule: str, before: str, after: str, paragraph: int) -> None:
        before = before.strip()
        after = after.replace(_KEEP_HYPHEN, "-").strip()
        if before == after:
            return
        if len(self.changes) < MAX_CHANGES:
            self.changes.append(Change(rule=rule, before=before, after=after, paragraph=paragraph))
        else:
            self.dropped += 1


def _sub(
    log: _ChangeLog,
    rule: str,
    pattern: re.Pattern[str],
    repl: str | Callable[[re.Match[str]], str],
    text: str,
    paragraph: int,
) -> str:
    """``pattern.sub`` that records every replacement in the change log."""

    def replace(match: re.Match[str]) -> str:
        new = repl(match) if callable(repl) else match.expand(repl)
        log.add(rule, match.group(0), new, paragraph)
        return new

    return pattern.sub(replace, text)


def _sub_until_stable(
    log: _ChangeLog,
    rule: str,
    pattern: re.Pattern[str],
    repl: str | Callable[[re.Match[str]], str],
    text: str,
    paragraph: int,
) -> str:
    for _ in range(10):
        new = _sub(log, rule, pattern, repl, text, paragraph)
        if new == text:
            break
        text = new
    return text


def _char_key(ch: str) -> str:
    return ch if ch.isprintable() and not ch.isspace() else f"U+{ord(ch):04X}"


_WS_RE = re.compile(r"\s+")
_PRE_NFKC = str.maketrans({"\u00b4": "'", "\u02bc": "'", "\u2032": "'"})
_POST_NFKC = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2212": "-",
        "\u2044": "/",
        "\u2215": "/",
        "\u3002": ".",
        "\u0964": ".",
        "\u0965": ".",
        "\u061f": "?",
        "\u060c": ",",
        "\u061b": ";",
        "\u3001": ",",
    }
)
_REMOVED_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cs", "Cn"})


def _normalize_unicode(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 1: NFKC, drop invisible characters (zero-width, soft hyphen, BOM), single spaces."""
    out = []
    for ch in text:
        if ch.isspace():
            out.append(" ")
            continue
        if unicodedata.category(ch) in _REMOVED_CATEGORIES:
            key = _char_key(ch)
            log.removed[key] += 1
            log.add("unicode", key, "", paragraph)
            continue
        mapped = unicodedata.normalize("NFKC", ch.translate(_PRE_NFKC)).translate(_POST_NFKC)
        if mapped != ch:
            log.add("unicode", ch, mapped, paragraph)
        out.append(mapped)
    text = unicodedata.normalize("NFKC", "".join(out)).translate(_POST_NFKC)
    return _WS_RE.sub(" ", text).strip()


def _compile_lexicon(lexicon: Mapping[str, str]) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    entries = {str(key).strip(): str(value) for key, value in lexicon.items() if key and str(key).strip()}
    if not entries:
        return None, {}
    alternatives = "|".join(re.escape(key) for key in sorted(entries, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)"), entries


_URL_RE = re.compile(r"(?:\bhttps?://|\bwww\.)[^\s<>\"]*[^\s<>\".,;:!?)\]}']", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _remove_urls(text: str, paragraph: int, log: _ChangeLog) -> str:
    """URLs and emails are removed (with a warning) before other rules can mangle them."""

    def drop(_match: re.Match[str]) -> str:
        log.urls += 1
        return " "

    text = _sub(log, "url", _URL_RE, drop, text, paragraph)
    return _sub(log, "url", _EMAIL_RE, drop, text, paragraph)


_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")
_BULLET_RE = re.compile(
    "^(?:[\u2022\u00b7\u25aa\u25ba\u2023\u25e6\u25cf\u25cb\u25a0\u25a1\u27a2\u27a4\u2713\u2714\u2043\u2219]+"
    "|[-*\u2013\u2014]+(?=\\s))\\s*"
)
_NUMBERING_RE = re.compile(r"^\(?\d{1,3}[.)]\s+")
_HASH_HEADING_RE = re.compile(r"^#+\s*")
_EMPHASIS_RE = re.compile(r"\*+|`+|~~")
_INNER_UNDERSCORE_RE = re.compile(r"(?<=[^\W_])_+(?=[^\W_])")
_UNDERSCORE_RE = re.compile(r"_+")
_HASH_RE = re.compile(r"#(?!\d)")
_BRACKETS_RE = re.compile(r"\[[^\[\]]*\]|\{[^{}]*\}")
_PARENS_RE = re.compile(r"\(([^()]*)\)")


def _paren_aside(match: re.Match[str]) -> str:
    inner = match.group(1).strip()
    return f", {inner}, " if inner else " "


def _strip_markup(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 3: markdown/HTML, stage directions, parentheses, bullets and list numbering."""
    text = _sub(log, "markup", _HTML_TAG_RE, " ", text, paragraph)
    text = _sub(log, "markup", _BULLET_RE, "", text, paragraph)
    text = _sub(log, "markup", _NUMBERING_RE, "", text, paragraph)
    text = _sub(log, "markup", _HASH_HEADING_RE, "", text, paragraph)
    text = _sub(log, "markup", _EMPHASIS_RE, "", text, paragraph)
    text = _sub(log, "markup", _INNER_UNDERSCORE_RE, " ", text, paragraph)
    text = _sub(log, "markup", _UNDERSCORE_RE, "", text, paragraph)
    text = _sub(log, "markup", _HASH_RE, "", text, paragraph)
    text = _sub_until_stable(log, "markup", _BRACKETS_RE, " ", text, paragraph)
    return _sub_until_stable(log, "markup", _PARENS_RE, _paren_aside, text, paragraph)


_DOUBLE_QUOTES_RE = re.compile("[\"\u201c\u201d\u201e\u201f\u00ab\u00bb\u2039\u203a\u301d\u301e]")
_SINGLE_QUOTES_RE = re.compile("[\u2018\u2019\u201a\u201b]")
_APOSTROPHE_RE = re.compile("'")


def _keep_apostrophe(match: re.Match[str]) -> str:
    """Keep an apostrophe inside a word (it's) or after a plural possessive (students'), else drop it."""
    text = match.string
    i = match.start()
    prev = text[i - 1] if i > 0 else ""
    nxt = text[i + 1] if i + 1 < len(text) else ""
    if prev.isalnum() and nxt.isalpha():
        return "'"
    if prev in ("s", "S") and not nxt.isalnum() and i >= 2 and text[i - 2].isalpha():
        return "'"
    return ""


def _normalize_quotes(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 4: drop double quotes, straighten single quotes, keep only word apostrophes."""
    text = _sub(log, "quotes", _DOUBLE_QUOTES_RE, "", text, paragraph)
    text = _sub(log, "quotes", _SINGLE_QUOTES_RE, "'", text, paragraph)
    return _sub(log, "quotes", _APOSTROPHE_RE, _keep_apostrophe, text, paragraph)


_NUMBER_RANGE_RE = re.compile(r"(?<![\w.,-])(\d+(?:[.,]\d+)*)\s*[-\u2012\u2013\u2014]\s*(\d+(?:[.,]\d+)*)(?![\w-])")
_DASH_RE = re.compile(r"\s*(?:[\u2012\u2013\u2014\u2015]+|-{2,})\s*")
_SPACED_HYPHEN_RE = re.compile(r"(?<=\S)\s+-\s+(?=\S)")


def _normalize_dashes(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 5: numeric ranges become "N to M"; dashes between words become a comma pause."""
    text = _sub(log, "dashes", _NUMBER_RANGE_RE, r"\1 to \2", text, paragraph)
    text = _sub(log, "dashes", _DASH_RE, ", ", text, paragraph)
    return _sub(log, "dashes", _SPACED_HYPHEN_RE, ", ", text, paragraph)


# The scripts contain deliberate stutters ("ev-evaluate", "Ima-Imagine", "re-review"): a 1-6 letter
# fragment, a hyphen, and a word that starts with that fragment. A real prefix compound almost never
# has that shape ("re-evaluate", "co-op", "e-commerce", "well-known" do not), so the plain startswith
# test is used. The few genuine compounds that do match are listed here, and a lone capital before a
# lower-case word mid-sentence ("a T-test", "S-shaped") is skipped; anything else can be protected
# with a lexicon entry, which runs first.
_STUTTER_RE = re.compile(r"(?<![\w'])([A-Za-z]{1,6})-(?=([A-Za-z]{2,})(?![A-Za-z0-9]))")
_STUTTER_EXCEPTIONS = frozenset(
    {
        "re-read",
        "re-reads",
        "re-reading",
        "re-record",
        "re-records",
        "re-recorded",
        "re-recording",
        "re-register",
        "re-registered",
        "re-release",
        "re-released",
        "co-conspirator",
        "co-conspirators",
        "co-counsel",
        "per-person",
        "ex-executive",
        "no-nonsense",
        "pre-prepared",
        "sub-subcommittee",
        "sub-subcommittees",
        "sub-subsection",
        "sub-subsections",
    }
)
_PREVIOUS_SEGMENT_RE = re.compile(r"([A-Za-z]+)-$")


def _starts_sentence(before: str) -> bool:
    """True when the text that follows ``before`` begins a sentence."""
    stripped = before.rstrip()
    return not stripped or stripped[-1] in ".!?"


def _render_stutter(first: str, second: str, style: StutterStyle, at_sentence_start: bool) -> str:
    if style == "drop":
        if at_sentence_start and first[0].isupper() and second[0].islower():
            return second[0].upper() + second[1:]
        return second
    if style == "comma":
        return f"{first}, {second}"
    if style == "ellipsis":
        return f"{first}... {second}"
    return f"{first}{_KEEP_HYPHEN}{second}"


def _apply_stutters_once(text: str, paragraph: int, style: StutterStyle, log: _ChangeLog) -> str:
    # Manual splice instead of re.sub: the lookahead keeps a non-stutter like "cost-con" from
    # consuming the start of the stutter "con-consider" that follows it.
    out = []
    pos = 0
    for match in _STUTTER_RE.finditer(text):
        if match.start() < pos:
            continue
        first, second = match.group(1), match.group(2)
        token = f"{first}-{second}"
        if len(first) >= len(second) or not second.lower().startswith(first.lower()):
            continue
        if token.lower() in _STUTTER_EXCEPTIONS:
            continue
        before = text[: match.start()]
        previous = _PREVIOUS_SEGMENT_RE.search(before)
        if previous and previous.group(1).lower() == second.lower():
            continue  # the middle of "one-on-one", not a stutter
        at_sentence_start = _starts_sentence(before)
        if len(first) == 1 and first.isupper() and second[0].islower() and not at_sentence_start:
            continue  # "a T-test", "the S-shaped curve", "C-corporation"
        replacement = _render_stutter(first, second, style, at_sentence_start)
        log.add("stutter", token, replacement, paragraph)
        out.append(text[pos : match.start()])
        out.append(replacement)
        pos = match.end() + len(second)
    out.append(text[pos:])
    return "".join(out)


def _apply_stutters(text: str, paragraph: int, style: StutterStyle, log: _ChangeLog) -> str:
    """Rule 6: render deliberate stutters per ``stutter_style`` (repeated for "e-e-evaluate")."""
    for _ in range(3):
        new = _apply_stutters_once(text, paragraph, style, log)
        if new == text:
            break
        text = new
    return text


_COMPOUND_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)+")
_STRAY_HYPHEN_RE = re.compile(r"([^\W_]*)-+(?!\d)")


def _join_compounds(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 7: compound hyphens become spaces; stray hyphens ("Medium- and") are dropped."""
    text = _sub(log, "compound", _COMPOUND_RE, lambda m: m.group(0).replace("-", " "), text, paragraph)
    text = _sub(log, "compound", _STRAY_HYPHEN_RE, lambda m: f"{m.group(1)} ", text, paragraph)
    return text.replace(_KEEP_HYPHEN, "-")


# "40/hour" but not "Q1/Q2": a plain number, a slash, and a unit word with no digits after it.
_PER_RE = re.compile(r"(?<![A-Za-z\d.,])(\d+(?:[.,]\d+)*)\s*/\s*(?=[A-Za-z]+(?!\w))")
# A spaced scale suffix ("$3 m") only counts at the end of the text or before punctuation.
_CURRENCY_RE = re.compile(
    r"([$\u00a3\u20ac\u00a5])\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
    r"(?:\s?(thousand|million|billion|trillion)\b|(?:\s(?=(?:bn|[kmb])(?:$|[.,;:!?])))?(bn|k|m|b)\b)?",
    re.IGNORECASE,
)
_CURRENCY_NAMES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "\u00a3": ("pound", "pounds", "penny", "pence"),
    "\u20ac": ("euro", "euros", "cent", "cents"),
    "\u00a5": ("yen", "yen", "", ""),
}
_SCALE_SUFFIXES = {"k": "thousand", "m": "million", "b": "billion", "bn": "billion"}
_PERCENT_RE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s?%")
_PERCENT_SIGN_RE = re.compile(r"\s*%")
_ORDINAL_RE = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_DECADE_RE = re.compile(r"(?<!\d)(\d{4}|\d{2})'?s\b")
_TIME_RE = re.compile(r"(?<![\d:.])(\d{1,2}):(\d{2})(?![\d:])")
_RATIO_RE = re.compile(r"(?<![\d:.,])(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)(?![\d:])")
_YEAR_RANGE_RE = re.compile(r"(?<![\d/])((?:19|20)\d{2})/(\d{2})(?![\d/])")
_FRACTION_RE = re.compile(r"(?<![\d/])(\d{1,6})/(\d{1,6})(?![\d/])")
_COMMON_FRACTIONS = {
    (1, 2): "one half",
    (1, 3): "one third",
    (2, 3): "two thirds",
    (1, 4): "one quarter",
    (3, 4): "three quarters",
}
_SYMBOL_PATTERNS = (
    (re.compile(r"\s*&\s*"), " and "),
    (re.compile(r"\s*\+\s*"), " plus "),
    (re.compile(r"\s*=\s*"), " equals "),
    (re.compile(r"\s*@\s*"), " at "),
    (re.compile("\\s*\u00d7\\s*"), " times "),
    (re.compile("\\s*\u00b0"), " degrees "),
    (re.compile(r"#\s*"), " number "),
    (re.compile(r"~\s*(?=\d)"), " about "),
    (re.compile(r"\s<\s"), " less than "),
    (re.compile(r"\s>\s"), " greater than "),
)
_AND_OR_RE = re.compile(r"\band\s*/\s*or\b", re.IGNORECASE)
_SLASH_RE = re.compile(r"(?<=[^\W_])\s*/\s*(?=[^\W_])")
_MINUS_RE = re.compile(r"(?<![\w.])-(?=\d)")
_LEADING_DECIMAL_RE = re.compile(r"(?<![\w.])\.(\d+)")
_NUMBER_RE = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")


def _currency_words(match: re.Match[str]) -> str:
    symbol, whole, fraction, scale_word, suffix = match.groups()
    one, many, cent_one, cent_many = _CURRENCY_NAMES[symbol]
    amount = int(whole.replace(",", ""))
    scale = (scale_word or _SCALE_SUFFIXES.get((suffix or "").lower(), "")).lower()
    if scale:
        number = _decimal_words(amount, fraction) if fraction else number_to_words(amount)
        return f" {number} {scale} {many} "
    if fraction and len(fraction) == 2 and cent_one:
        cents = int(fraction)
        parts = []
        if amount or not cents:
            parts.append(f"{number_to_words(amount)} {one if amount == 1 else many}")
        if cents:
            parts.append(f"{number_to_words(cents)} {cent_one if cents == 1 else cent_many}")
        return f" {' and '.join(parts)} "
    if fraction:
        return f" {_decimal_words(amount, fraction)} {many} "
    return f" {number_to_words(amount)} {one if amount == 1 else many} "


def _percent_words(match: re.Match[str]) -> str:
    whole = int(match.group(1).replace(",", ""))
    number = _decimal_words(whole, match.group(2)) if match.group(2) else number_to_words(whole)
    return f" {number} percent "


def _ordinal_match_words(match: re.Match[str]) -> str:
    return f" {_ordinal_words(int(match.group(1).replace(',', '')))} "


def _decade_words(match: re.Match[str]) -> str:
    value = int(match.group(1))
    if value % 10:
        return match.group(0)
    words = _year_words(value) if 1000 <= value <= 2099 else number_to_words(value)
    return f" {_plural_words(words)} "


def _time_words(match: re.Match[str]) -> str:
    hours, minutes = int(match.group(1)), int(match.group(2))
    if hours > 24 or minutes > 59:
        return match.group(0)
    if minutes == 0:
        return f" {number_to_words(hours)} o'clock "
    if minutes < 10:
        return f" {number_to_words(hours)} oh {_ONES[minutes]} "
    return f" {number_to_words(hours)} {number_to_words(minutes)} "


def _fraction_words(match: re.Match[str]) -> str:
    numerator, denominator = int(match.group(1)), int(match.group(2))
    common = _COMMON_FRACTIONS.get((numerator, denominator))
    if common:
        return f" {common} "
    return f" {number_to_words(numerator)} over {number_to_words(denominator)} "


def _ratio_side_words(value: str) -> str:
    whole, _, fraction = value.partition(".")
    return _decimal_words(int(whole), fraction) if fraction else number_to_words(int(whole))


def _ratio_words(match: re.Match[str]) -> str:
    """A colon pair that is not a clock time ("3:1", "1.5:1") is read as a ratio."""
    return f" {_ratio_side_words(match.group(1))} to {_ratio_side_words(match.group(2))} "


def _year_range_words(match: re.Match[str]) -> str:
    """Read "2023/24" as "twenty twenty three to twenty twenty four"; a wide gap stays a fraction."""
    start = int(match.group(1))
    end = start - start % 100 + int(match.group(2))
    if end <= start:
        end += 100
    if end - start > 10:
        return _fraction_words(match)
    return f" {_year_words(start)} to {_year_words(end)} "


def _plain_number_words(match: re.Match[str]) -> str:
    whole, fraction = match.group(1), match.group(2)
    if fraction is not None:
        return f" {_decimal_words(int(whole.replace(',', '')), fraction)} "
    if "," not in whole:
        if len(whole) == 4 and 1900 <= int(whole) <= 2099:
            return f" {_year_words(int(whole))} "
        if (len(whole) > 1 and whole.startswith("0")) or len(whole) > 15:
            return f" {_digit_words(whole)} "
    return f" {number_to_words(int(whole.replace(',', '')))} "


def _expand_numbers(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 8: currency, percentages, ordinals, years, times, fractions, symbols and digits to words."""
    text = _sub(log, "numbers", _PER_RE, r"\1 per ", text, paragraph)
    text = _sub(log, "numbers", _CURRENCY_RE, _currency_words, text, paragraph)
    text = _sub(log, "numbers", _PERCENT_RE, _percent_words, text, paragraph)
    text = _sub(log, "numbers", _PERCENT_SIGN_RE, " percent ", text, paragraph)
    text = _sub(log, "numbers", _ORDINAL_RE, _ordinal_match_words, text, paragraph)
    text = _sub(log, "numbers", _DECADE_RE, _decade_words, text, paragraph)
    text = _sub(log, "numbers", _TIME_RE, _time_words, text, paragraph)
    text = _sub(log, "numbers", _RATIO_RE, _ratio_words, text, paragraph)
    text = _sub(log, "numbers", _YEAR_RANGE_RE, _year_range_words, text, paragraph)
    text = _sub(log, "numbers", _FRACTION_RE, _fraction_words, text, paragraph)
    for pattern, words in _SYMBOL_PATTERNS:
        text = _sub(log, "symbols", pattern, words, text, paragraph)
    text = _sub(log, "symbols", _AND_OR_RE, "and or", text, paragraph)
    text = _sub(log, "symbols", _SLASH_RE, " or ", text, paragraph)
    text = _sub(log, "numbers", _MINUS_RE, " minus ", text, paragraph)
    text = _sub(
        log, "numbers", _LEADING_DECIMAL_RE, lambda m: f" point {_digit_words(m.group(1))} ", text, paragraph
    )
    return _sub(log, "numbers", _NUMBER_RE, _plain_number_words, text, paragraph)


_SENTENCE_START_RE = re.compile(r"\s+[A-Z]")


def _abbreviation(spoken: str, *, may_end_sentence: bool) -> Callable[[re.Match[str]], str]:
    def replace(match: re.Match[str]) -> str:
        rest = match.string[match.end() :]
        if may_end_sentence and (not rest.strip() or _SENTENCE_START_RE.match(rest)):
            return f"{spoken}."
        return spoken

    return replace


def _saint_or_street(match: re.Match[str]) -> str:
    before = match.string[: match.start()].rstrip()
    previous_word = before.rsplit(" ", 1)[-1] if before else ""
    if not _SENTENCE_START_RE.match(match.string[match.end() :]):
        return "Street"
    if not previous_word[:1].isupper() or _starts_sentence(before[: len(before) - len(previous_word)]):
        return "Saint"  # "in St. Louis", "Visit St. Louis"
    # A capitalised word on both sides ("on Main St. Then I left") means the period also ends the sentence.
    return "Street."


_ABBREVIATIONS = (
    (re.compile(r"\be\.\s?g\.", re.IGNORECASE), _abbreviation("for example", may_end_sentence=False)),
    (re.compile(r"\bi\.\s?e\.", re.IGNORECASE), _abbreviation("that is", may_end_sentence=False)),
    (re.compile(r"\betc\.", re.IGNORECASE), _abbreviation("et cetera", may_end_sentence=True)),
    (re.compile(r"\bvs\.?(?=\s)", re.IGNORECASE), _abbreviation("versus", may_end_sentence=False)),
    (re.compile(r"\bapprox\.", re.IGNORECASE), _abbreviation("approximately", may_end_sentence=False)),
    (re.compile(r"\ba\.\s?m\.", re.IGNORECASE), _abbreviation("A M", may_end_sentence=True)),
    (re.compile(r"\bp\.\s?m\.", re.IGNORECASE), _abbreviation("P M", may_end_sentence=True)),
    (re.compile(r"\bMrs\."), _abbreviation("Missus", may_end_sentence=False)),
    (re.compile(r"\bMr\."), _abbreviation("Mister", may_end_sentence=False)),
    (re.compile(r"\bMs\."), _abbreviation("Miz", may_end_sentence=False)),
    (re.compile(r"\bDr\."), _abbreviation("Doctor", may_end_sentence=False)),
    (re.compile(r"\bProf\."), _abbreviation("Professor", may_end_sentence=False)),
    (re.compile(r"\bSt\.(?=\s|$)"), _saint_or_street),
)


def _expand_abbreviations(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 9: spoken forms of common abbreviations."""
    for pattern, replace in _ABBREVIATIONS:
        text = _sub(log, "abbreviations", pattern, replace, text, paragraph)
    return text


_DOTTED_ELLIPSIS_RE = re.compile(r"\.(?:\s\.){2,}")
_LONG_ELLIPSIS_RE = re.compile(r"\.{4,}")
_MULTI_TERMINAL_RE = re.compile(r"[!?]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?])")
_SPACE_AFTER_PUNCT_RE = re.compile(r"([,;:!?])(?=[^\W\d_])")
_SPACE_AFTER_ELLIPSIS_RE = re.compile(r"(\.\.\.)(?=[^\W_])")
_GLUED_SENTENCE_RE = re.compile(r"(?<=[a-z]{2})\.(?=[A-Z][a-z])")


def _normalize_punctuation(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 10: ellipses, repeated !/?, and spacing around punctuation. ``;`` and ``:`` are kept."""
    text = _sub(log, "punctuation", _DOTTED_ELLIPSIS_RE, "...", text, paragraph)
    text = _sub(log, "punctuation", _LONG_ELLIPSIS_RE, "...", text, paragraph)
    text = _sub(
        log, "punctuation", _MULTI_TERMINAL_RE, lambda m: "?" if "?" in m.group(0) else "!", text, paragraph
    )
    text = _WS_RE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _SPACE_AFTER_PUNCT_RE.sub(r"\1 ", text)
    text = _SPACE_AFTER_ELLIPSIS_RE.sub(r"\1 ", text)
    return _GLUED_SENTENCE_RE.sub(". ", text)


_ALLOWED_CHARS = frozenset(" .,;:!?'-0123456789")
_CLAUSE_RUN_RE = re.compile(r"([,;:])(?:\s*[,;:])+")
_CLAUSE_BEFORE_TERMINAL_RE = re.compile(r"[,;:]+\s*(?=[.!?])")
_DOUBLE_DOT_RE = re.compile(r"(?<!\.)\.\.(?!\.)")
_TERMINAL_DOT_RE = re.compile(r"([!?])\.(?!\.)")
_APOSTROPHE_RUN_RE = re.compile(r"'{2,}")
_LEADING_PUNCT_RE = re.compile(r"^[\s.,;:!?'-]+")


def _is_allowed(ch: str, out: list[str]) -> bool:
    if ch in _ALLOWED_CHARS or ch.isalpha():
        return True
    # Combining marks carry vowels in Devanagari, Arabic etc.; keep them when attached to a letter.
    return (
        unicodedata.category(ch).startswith("M")
        and bool(out)
        and (out[-1].isalpha() or unicodedata.category(out[-1]).startswith("M"))
    )


def _apply_whitelist(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 13: keep letters, digits and ``.,;:!?'-``; remove and count everything else; tidy up."""
    out: list[str] = []
    for ch in text:
        if _is_allowed(ch, out):
            out.append(ch)
            continue
        key = _char_key(ch)
        log.removed[key] += 1
        log.add("whitelist", key, "", paragraph)
        out.append(" ")
    text = _WS_RE.sub(" ", "".join(out))
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _sub(log, "punctuation", _CLAUSE_RUN_RE, r"\1", text, paragraph)
    text = _sub(log, "punctuation", _CLAUSE_BEFORE_TERMINAL_RE, "", text, paragraph)
    text = _sub(log, "punctuation", _DOUBLE_DOT_RE, ".", text, paragraph)
    text = _sub(log, "punctuation", _TERMINAL_DOT_RE, r"\1", text, paragraph)
    text = _APOSTROPHE_RUN_RE.sub("'", text)
    text = _SPACE_AFTER_PUNCT_RE.sub(r"\1 ", text)
    text = _LEADING_PUNCT_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()


def _clean_paragraph(
    text: str,
    paragraph: int,
    opts: SanitizeOptions,
    lexicon: tuple[re.Pattern[str] | None, dict[str, str]],
    log: _ChangeLog,
) -> str:
    text = _normalize_unicode(text, paragraph, log)
    lexicon_re, entries = lexicon
    if lexicon_re is not None:
        text = _sub(log, "lexicon", lexicon_re, lambda m: entries[m.group(0)], text, paragraph)
    text = _remove_urls(text, paragraph, log)
    text = _strip_markup(text, paragraph, log)
    text = _normalize_quotes(text, paragraph, log)
    text = _normalize_dashes(text, paragraph, log)
    text = _apply_stutters(text, paragraph, opts.stutter_style, log)
    text = _join_compounds(text, paragraph, log)
    if opts.expand_numbers:
        text = _expand_numbers(text, paragraph, log)
    if opts.expand_abbreviations:
        text = _expand_abbreviations(text, paragraph, log)
    text = _normalize_punctuation(text, paragraph, log)
    # The whitelist runs per paragraph before sentence splitting (rule 11) so a removed character
    # can never leave an empty or punctuation-only sentence behind.
    return _apply_whitelist(text, paragraph, log)


_TERMINAL = ".!?"


def _join_continuations(items: list[tuple[int, str]], log: _ChangeLog) -> list[tuple[int, str]]:
    """Join a paragraph that breaks mid-sentence ("Welcome, everyone! Today," + "we're going...")."""
    joined: list[tuple[int, str]] = []
    for paragraph, text in items:
        if joined:
            previous_index, previous = joined[-1]
            if previous[-1] not in _TERMINAL and text[0].islower():
                log.add("paragraph_join", f"{previous[-30:]} \u00b6 {text[:30]}", f"{previous[-30:]} {text[:30]}", paragraph)
                joined[-1] = (previous_index, f"{previous} {text}")
                continue
        joined.append((paragraph, text))
    return joined


def _ensure_terminal(text: str, paragraph: int, log: _ChangeLog) -> str:
    """Rule 12: every paragraph ends with terminal punctuation."""
    if text[-1] in _TERMINAL:
        return text
    stripped = text.rstrip(",;:- ") or text
    start = max(0, len(stripped) - 24)
    log.add("terminal", text[start:], f"{stripped[start:]}.", paragraph)
    return f"{stripped}."


_SENTENCE_GAP_RE = re.compile(r"(?<=[.!?])\s+")
_DOTTED_ACRONYM_RE = re.compile(r"(?:[A-Za-z]\.){2,}")
_LEADING_LETTERS_RE = re.compile(r"[A-Za-z]+")
_NO_SPLIT_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "prof", "vs", "approx", "fig", "mt"})
# These can also end a sentence ("on Main St. Then I left", "Acme Inc. It grew"); like a dotted acronym
# ("the U.K. Then go") they only split before a word that typically opens a sentence.
_SENTENCE_FINAL_ABBREVIATIONS = frozenset({"st", "jr", "sr", "inc", "ltd", "corp", "dept"})
_SENTENCE_OPENERS = frozenset(
    {
        "The", "A", "An", "This", "That", "These", "Those", "It", "It's", "Its", "I", "I'm", "We", "We're",
        "You", "You're", "He", "She", "They", "They're", "There", "There's", "Here", "Here's", "Then", "So",
        "But", "And", "Now", "Let's", "If", "When", "What", "Why", "How", "In", "On", "At", "For", "As",
        "After", "Before", "Our", "Their", "His", "Her", "My", "Your",
    }
)  # fmt: skip


def _is_non_terminal_period(before: str, after: str) -> bool:
    last = before.rsplit(" ", 1)[-1]
    if last.endswith("..."):
        # "Ima... Imagine" is an ellipsis-style stutter, not a sentence end.
        fragment = last[:-3]
        word = _LEADING_LETTERS_RE.match(after)
        return bool(
            fragment.isalpha()
            and word
            and len(fragment) < len(word.group(0))
            and word.group(0).lower().startswith(fragment.lower())
        )
    if not last.endswith("."):
        return False
    abbreviation = last[:-1].lower()
    if abbreviation in _NO_SPLIT_ABBREVIATIONS:
        return True
    if _DOTTED_ACRONYM_RE.fullmatch(last) or abbreviation in _SENTENCE_FINAL_ABBREVIATIONS:
        return after.split(" ", 1)[0].strip(".,;:!?") not in _SENTENCE_OPENERS
    return False


def _split_sentences(text: str) -> list[str]:
    """Split on ``(?<=[.!?])\\s+`` before a capital (or caseless letter/digit), guarding abbreviations."""
    sentences = []
    start = 0
    for gap in _SENTENCE_GAP_RE.finditer(text):
        following = text[gap.end() : gap.end() + 1]
        if not following or not (following.isdigit() or (following.isalpha() and not following.islower())):
            continue
        if _is_non_terminal_period(text[start : gap.start()], text[gap.end() :]):
            continue
        sentence = text[start : gap.start()].strip()
        if sentence:
            sentences.append(sentence)
        start = gap.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


_SMALL_WORDS = frozenset(
    "a an and as at but by for in of on or the to vs with is are not do does versus per".split()
)
_NUMBER_WORDS = frozenset(_ONES + _TENS[2:] + ("hundred", "thousand", "million", "billion", "trillion", "point"))
_NON_HEADING_STARTERS = frozenset(
    {
        "We", "We're", "We've", "We'll", "Let's", "Let", "Now", "So", "This", "It", "It's", "Here", "Here's",
        "There", "There's", "That", "That's", "These", "Those", "They", "They're", "I", "I'm", "I'll", "I've",
        "You", "You're", "You'll", "You've", "Your", "Our", "He", "She", "Well", "But", "And", "Or", "Then",
        "Also", "Okay", "OK", "Alright", "Yes", "No", "Great", "Remember", "Notice", "Because", "Today",
        "First", "Next", "Finally", "Again", "Just",
    }
)  # fmt: skip
_TOKEN_STRIP = ".,;:!?'\"()-"
_MIN_HEADING_WORDS = 2
_MAX_HEADING_WORDS = 14
_HEADING_UPPER_RATIO = 0.6


def _is_stutter_fragment(tokens: list[str], i: int) -> bool:
    if not tokens[i].endswith(("...", ",")) or i + 1 >= len(tokens):
        return False
    fragment = tokens[i].rstrip(".,").lower()
    following = tokens[i + 1].strip(_TOKEN_STRIP).lower()
    return fragment.isalpha() and len(fragment) < len(following) and following.startswith(fragment)


def _word_groups(tokens: list[str]) -> list[str]:
    """Words for heading tests; a run of number words ("Eighty Two Thousand") or of spelled-out
    letters ("E F N") counts as one word, so long amounts do not push a heading past the limit. A
    stutter fragment ("Ima..." or "Ima," before "Imagine") is skipped, so every stutter style sees
    the same words."""
    cores = [
        core
        for i, core in enumerate(token.strip(_TOKEN_STRIP) for token in tokens)
        if core and not _is_stutter_fragment(tokens, i)
    ]
    groups: list[str] = []
    previous_kind = None
    for i, core in enumerate(cores):
        lower = core.lower()
        if lower in _NUMBER_WORDS:
            kind = "number"
        elif (
            lower == "and"
            and previous_kind == "number"
            and i + 1 < len(cores)
            and cores[i + 1].lower() in _NUMBER_WORDS
        ):
            kind = "number"
        elif len(core) == 1 and core.isupper():
            kind = "letter"
        else:
            kind = None
        if kind is not None and kind == previous_kind:
            continue
        groups.append(core)
        previous_kind = kind
    return groups


def _is_heading_sentence(sentence: str) -> bool:
    """Title-Case heuristic for a heading fused into the start of a paragraph.

    2-14 words, at least 60% of non-small words capitalised, no comma, ends with "." (or "?",
    for headings like "Which Budget Method Starts From Zero?"), and not opening with a pronoun or
    discourse adverb ("We", "Let's", "Now", "So", ...).
    """
    text = sentence.strip()
    if not text or text[-1] not in ".?" or text.endswith("..") or "," in text:
        return False
    tokens = text[:-1].split()
    if not tokens or re.sub(r"[^\w']", "", tokens[0]) in _NON_HEADING_STARTERS:
        return False
    groups = _word_groups(tokens)
    if not _MIN_HEADING_WORDS <= len(groups) <= _MAX_HEADING_WORDS:
        return False
    counted = [group for group in groups if group.lower() not in _SMALL_WORDS]
    if not counted:
        return False
    upper = sum(1 for group in counted if group[0].isupper() or group[0].isdigit())
    return upper >= _HEADING_UPPER_RATIO * len(counted)


def _assign_headings(paragraphs: list[SanitizedParagraph]) -> None:
    """Rule 11: flag the chapter title and headings fused into the start of a paragraph."""
    for number, paragraph in enumerate(paragraphs):
        if not paragraph.sentences:
            continue
        first = paragraph.sentences[0]
        if first.is_heading:
            continue
        # A lone sentence ("Product B.", "Project A.") is body text; a fused heading always has
        # the section's first sentence after it. The chapter's opening sentence is its title.
        if number == 0 or (len(paragraph.sentences) >= 2 and _is_heading_sentence(first.text)):
            first.is_heading = True


_ALL_CAPS_RE = re.compile(r"\b[A-Z]{2,}\b")
_LETTER_RUN_RE = re.compile(r"(?<![\w'])[A-Z](?: [A-Z](?![\w']))+")


def _collect_warnings(clean_text: str, opts: SanitizeOptions, log: _ChangeLog) -> list[str]:
    warnings = []
    if not clean_text:
        warnings.append("No readable text after cleaning")
    if log.urls:
        warnings.append(f"Removed {log.urls} URL(s) or email address(es); they are not read aloud")
    acronyms = sorted(set(_ALL_CAPS_RE.findall(clean_text)) - set(opts.lexicon))
    if acronyms:
        shown = ", ".join(acronyms[:12]) + (", ..." if len(acronyms) > 12 else "")
        warnings.append(f"All-caps words may need a lexicon entry to be pronounced as intended: {shown}")
    runs = sorted(set(_LETTER_RUN_RE.findall(clean_text)))
    if runs:
        shown = ", ".join(runs[:12]) + (", ..." if len(runs) > 12 else "")
        warnings.append(f"Spelled-out letter runs (check 'A' is not read as the article): {shown}")
    if log.dropped:
        warnings.append(f"{log.dropped} further changes were made but not listed (limit {MAX_CHANGES})")
    return warnings


def _format_clean_text(paragraphs: list[SanitizedParagraph]) -> str:
    return "\n\n".join(" ".join(sentence.text for sentence in paragraph.sentences) for paragraph in paragraphs)


def sanitize_paragraphs(paragraphs: list[str], opts: SanitizeOptions | None = None) -> SanitizeResult:
    """Turn raw script paragraphs into TTS-safe text.

    Rules run in a fixed order and log every edit: unicode clean-up, lexicon, URL removal, markup,
    quotes, dashes, stutters, compound hyphens, numbers and symbols, abbreviations, punctuation,
    the character whitelist, joining paragraphs that break mid-sentence, terminal punctuation,
    sentence splitting and heading detection.

    Args:
        paragraphs: Raw paragraph strings, e.g. from :func:`docx_paragraphs`.
        opts: Sanitizer options. Defaults to ``SanitizeOptions()``.

    Returns:
        The clean paragraphs, their text, the change log, warnings and removed-character counts.
    """
    opts = opts or SanitizeOptions()
    log = _ChangeLog()
    lexicon = _compile_lexicon(opts.lexicon)

    cleaned = []
    for index, raw in enumerate(paragraphs):
        text = _clean_paragraph(raw or "", index, opts, lexicon, log)
        if text:
            cleaned.append((index, text))

    result_paragraphs: list[SanitizedParagraph] = []
    source_indices: list[int] = []
    for index, text in _join_continuations(cleaned, log):
        sentences = [Sentence(text=s, is_heading=False) for s in _split_sentences(_ensure_terminal(text, index, log))]
        if sentences:
            result_paragraphs.append(SanitizedParagraph(sentences=sentences))
            source_indices.append(index)

    if opts.split_fused_headings:
        _assign_headings(result_paragraphs)
        for paragraph, index in zip(result_paragraphs, source_indices, strict=True):
            heading = paragraph.sentences[0]
            if heading.is_heading:
                log.add("heading", heading.text, f"[heading] {heading.text}", index)

    clean_text = _format_clean_text(result_paragraphs)
    return SanitizeResult(
        paragraphs=result_paragraphs,
        clean_text=clean_text,
        changes=log.changes,
        warnings=_collect_warnings(clean_text, opts, log),
        removed_chars=dict(log.removed),
    )


_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n")


def _flush_lines(lines: list[str], sentences: list[Sentence]) -> None:
    if lines:
        sentences.extend(Sentence(text=s, is_heading=False) for s in _split_sentences(" ".join(lines)))
        lines.clear()


def parse_clean_text(clean_text: str, *, detect_headings: bool = True) -> list[SanitizedParagraph]:
    """Split user-edited clean text back into paragraphs and sentences.

    Paragraphs are separated by blank lines. A line on its own that ends without terminal
    punctuation (and is not continued by a lowercase line) is a heading; otherwise headings are
    detected exactly as in :func:`sanitize_paragraphs`, so unedited clean text round-trips.

    Args:
        clean_text: Text in the format of ``SanitizeResult.clean_text``.
        detect_headings: Set False to mirror ``SanitizeOptions(split_fused_headings=False)``.

    Returns:
        Paragraphs of sentences, each paragraph ending with terminal punctuation.
    """
    text = clean_text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs: list[SanitizedParagraph] = []
    for block in _BLANK_LINE_RE.split(text):
        lines = [" ".join(line.split()) for line in block.split("\n")]
        lines = [line for line in lines if line]
        sentences: list[Sentence] = []
        pending: list[str] = []
        for i, line in enumerate(lines):
            next_line = lines[i + 1] if i + 1 < len(lines) else ""
            unpunctuated = line[-1].isalnum()
            if (
                detect_headings
                and unpunctuated
                and not next_line[:1].islower()
                and len(_word_groups(line.split())) <= _MAX_HEADING_WORDS
            ):
                _flush_lines(pending, sentences)
                sentences.append(Sentence(text=f"{line}.", is_heading=True))
                continue
            if unpunctuated and next_line[:1].isupper():
                line = f"{line}."
            pending.append(line)
        _flush_lines(pending, sentences)
        if not sentences:
            continue
        last = sentences[-1]
        if last.text[-1] not in _TERMINAL:
            last.text = f"{last.text.rstrip(',;:- ') or last.text}."
        paragraphs.append(SanitizedParagraph(sentences=sentences))
    if detect_headings:
        _assign_headings(paragraphs)
    return paragraphs


@dataclass
class _Unit:
    text: str
    is_heading: bool
    paragraph_end: bool


_PARAGRAPH_BREAK_TOLERANCE = 0.35
_MIN_CLAUSE_PIECE_FRACTION = 3  # a clause cut must keep at least 1/3 of max_chars, else cut at a space


def _split_long_sentence(text: str, max_chars: int) -> list[str]:
    """Split a sentence longer than ``max_chars`` at the last ``;:,`` that fits, then the last space."""
    pieces = []
    rest = text.strip()
    while len(rest) > max_chars:
        window = rest[:max_chars]
        cut = max(window.rfind(";"), window.rfind(":"), window.rfind(","))
        if cut > 0 and cut + 1 >= max_chars // _MIN_CLAUSE_PIECE_FRACTION:
            piece = rest[: cut + 1]
        else:
            space = window.rfind(" ")
            piece = rest[:space] if space > 0 else window
        pieces.append(piece.strip())
        rest = rest[len(piece) :].strip()
    if rest:
        pieces.append(rest)
    return pieces


def _plan_units(paragraphs: list[SanitizedParagraph], max_chars: int) -> list[_Unit]:
    units = []
    for paragraph in paragraphs:
        sentences = [sentence for sentence in paragraph.sentences if sentence.text.strip()]
        for i, sentence in enumerate(sentences):
            pieces = _split_long_sentence(sentence.text, max_chars)
            for k, piece in enumerate(pieces):
                units.append(
                    _Unit(
                        text=piece,
                        is_heading=sentence.is_heading and k == 0,
                        paragraph_end=i == len(sentences) - 1 and k == len(pieces) - 1,
                    )
                )
    return units


def _joined_length(units: list[_Unit]) -> int:
    return sum(len(unit.text) for unit in units) + max(0, len(units) - 1)


def _closest_break(candidates: list[tuple[int, int, bool]], ideal: float) -> int:
    return min(candidates, key=lambda candidate: (abs(candidate[1] - ideal), candidate[0]))[0]


def _pack_section(units: list[_Unit], *, target: int, min_chars: int, max_chars: int) -> list[list[_Unit]]:
    """Pack a section's sentences into chunks of balanced size (see the module contract)."""
    n = max(1, math.ceil(_joined_length(units) / target))
    chunks: list[list[_Unit]] = []
    start = 0
    while start < len(units):
        remaining = _joined_length(units[start:])
        remaining_chunks = max(1, n - len(chunks), math.ceil(remaining / max_chars))
        ideal = remaining / remaining_chunks
        low = ideal * (1 - _PARAGRAPH_BREAK_TOLERANCE)
        high = ideal * (1 + _PARAGRAPH_BREAK_TOLERANCE)
        # Each candidate break: end index, chunk length, whether it ends a paragraph.
        candidates: list[tuple[int, int, bool]] = []
        length = 0
        end = start
        while end < len(units):
            added = len(units[end].text) + (1 if end > start else 0)
            if end > start and length + added > max_chars:
                break
            length += added
            end += 1
            candidates.append((end, length, units[end - 1].paragraph_end))
            if length > high:
                break
        if len(candidates) > 1:
            # A heading stays in the same chunk as the body sentence that follows it.
            candidates = [c for c in candidates if not units[c[0] - 1].is_heading]
        preferred = [c for c in candidates if c[2] and low <= c[1] <= high]
        stop = _closest_break(preferred or candidates, ideal)
        chunks.append(units[start:stop])
        start = stop
    if len(chunks) >= 2:
        last, previous = chunks[-1], chunks[-2]
        if _joined_length(last) < min_chars and _joined_length(previous) + 1 + _joined_length(last) <= max_chars:
            chunks[-2:] = [previous + last]
    return chunks


def plan_chunks(paragraphs: list[SanitizedParagraph], opts: PlanOptions | None = None) -> list[ChunkPlan]:
    """Group sentences into TTS chunks.

    Sentences are never split unless one alone exceeds ``max_chars``. Every heading starts a new
    chunk and stays with the body sentences after it. Within a section, chunks are balanced around
    ``section_chars / ceil(section_chars / target_chars)``, preferring paragraph ends within ±35% of
    that size; a trailing chunk under ``min_chars`` is merged into its predecessor when it fits.

    Args:
        paragraphs: Clean paragraphs from :func:`sanitize_paragraphs` or :func:`parse_clean_text`.
        opts: Planner options. Defaults to ``PlanOptions()``.

    Returns:
        Chunks in reading order with pauses, token budgets and duration estimates.
    """
    opts = opts or PlanOptions()
    max_chars = max(1, opts.max_chars)
    target = max(1, min(opts.target_chars, max_chars))
    min_chars = max(0, min(opts.min_chars, max_chars))

    sections: list[list[_Unit]] = []
    for unit in _plan_units(paragraphs, max_chars):
        if unit.is_heading or not sections:
            sections.append([])
        sections[-1].append(unit)

    groups: list[list[_Unit]] = []
    for section in sections:
        groups.extend(_pack_section(section, target=target, min_chars=min_chars, max_chars=max_chars))

    plans = []
    for i, group in enumerate(groups):
        text = " ".join(unit.text for unit in group)
        words = len(text.split())
        boundary: Boundary
        if i == len(groups) - 1:
            boundary = "end"
        elif groups[i + 1][0].is_heading or all(unit.is_heading for unit in group):
            boundary = "heading"
        elif group[-1].paragraph_end:
            boundary = "paragraph"
        else:
            boundary = "sentence"
        plans.append(
            ChunkPlan(
                index=i,
                text=text,
                chars=len(text),
                words=words,
                kind="heading" if group[0].is_heading else "body",
                pause_after_ms=boundary_gap_ms(
                    boundary,
                    sentence_gap_ms=opts.sentence_gap_ms,
                    paragraph_gap_ms=opts.paragraph_gap_ms,
                    heading_gap_ms=opts.heading_gap_ms,
                ),
                max_new_tokens=max_new_tokens_for_words(words, opts.words_per_second),
                est_seconds=round(words / opts.words_per_second, 2),
                boundary=boundary,
            )
        )
    return plans


def boundary_gap_ms(
    boundary: str | None,
    *,
    sentence_gap_ms: int,
    paragraph_gap_ms: int,
    heading_gap_ms: int,
) -> int:
    """Silence after a chunk for its boundary; "end" is 0 and an unknown boundary is a sentence gap."""
    if boundary == "end":
        return 0
    if boundary == "heading":
        return max(0, int(heading_gap_ms))
    if boundary == "paragraph":
        return max(0, int(paragraph_gap_ms))
    return max(0, int(sentence_gap_ms))


# v1 stored only the planned pause; a pause at least the old paragraph default meant a paragraph end.
LEGACY_PARAGRAPH_GAP_MS = 450


def infer_boundary(*, is_last: bool, next_kind: str | None, pause_after_ms: int | None) -> Boundary:
    """Boundary of a chunk planned before boundaries were stored (used by the v2 backfill)."""
    if is_last:
        return "end"
    if next_kind == "heading":
        return "heading"
    if (pause_after_ms or 0) >= LEGACY_PARAGRAPH_GAP_MS:
        return "paragraph"
    return "sentence"


# -- Stutters in rendered chunk text --------------------------------------------------------------


@dataclass
class Stutter:
    """A deliberate stutter in chunk text, in any rendered style ("ev... evaluate", "ev, evaluate",
    "ev-evaluate").

    Attributes:
        fragment: The cut-off start ("ev").
        word: The corrected word that follows ("evaluate").
        char_start: Offset of the fragment in the text.
        word_start: Offset of the corrected word in the text.
    """

    fragment: str
    word: str
    char_start: int
    word_start: int = -1


_RENDERED_STUTTER_RE = re.compile(r"(?<![\w'])([A-Za-z]{1,6})(\.\.\.\s*|,\s+|-)(?=([A-Za-z]+(?:'[A-Za-z]+)?)(?!\w))")
# Real words that often precede a word starting with the same letters ("No, not", "So, sometimes",
# "Well, welcome"); after a comma they are ordinary speech, not a stutter.
_COMMA_STUTTER_STOPWORDS = frozenset(
    """a an i o oh ok no so to in on at be we he me my by do go up if of or us it is as am and but for
    not now all any can our out you yes the one two see her him his she was are how who why new well
    then than that this they them here there what when with just also too off own way""".split()
)


def find_stutters(text: str) -> list[Stutter]:
    """Find deliberate stutters in chunk text, in the order they are spoken.

    Recognises every rendering the sanitizer produces: ``frag... word``, ``frag, word`` and
    ``frag-word``, where the word starts with the fragment (case-insensitive) and is longer. A
    comma form whose fragment is itself a common word ("No, not") and hyphenated compounds the
    sanitizer also keeps ("re-read", "a T-test") are not stutters. In a chain ("e... e...
    evaluate") only the fragment right before the full word counts.

    Args:
        text: Clean chunk text.

    Returns:
        Stutters with the offsets of their fragment and corrected word.
    """
    found: list[Stutter] = []
    for match in _RENDERED_STUTTER_RE.finditer(text or ""):
        fragment, separator, word = match.group(1), match.group(2), match.group(3)
        letters = word.replace("'", "")
        if len(fragment) >= len(letters) or not letters.lower().startswith(fragment.lower()):
            continue
        if separator.startswith(","):
            if fragment.lower() in _COMMA_STUTTER_STOPWORDS:
                continue
        elif separator == "-":
            if f"{fragment}-{word}".lower() in _STUTTER_EXCEPTIONS:
                continue
            before = text[: match.start()]
            if len(fragment) == 1 and fragment.isupper() and word[0].islower() and not _starts_sentence(before):
                continue
        found.append(Stutter(fragment=fragment, word=word, char_start=match.start(), word_start=match.end()))
    return found


# -- Word error rate --------------------------------------------------------------------------------

_WER_SANITIZE_OPTIONS = SanitizeOptions(stutter_style="drop", split_fused_headings=False)
_MAX_FRAGMENT_LETTERS = 6
_WER_STRIP_RE = re.compile(r"[^\w' ]+|_")


def normalise_for_wer(text: str) -> list[str]:
    """Words of ``text`` in a form where a script and a Whisper transcript can be compared.

    Stutter fragments are dropped, digits and symbols are spelled out with the sanitizer's own
    speller (Whisper writes "256", "$40", "80%" where the script says "two hundred and fifty
    six"), then the text is lower-cased and punctuation removed (apostrophes inside words stay).
    """
    s = text or ""
    for stutter in reversed(find_stutters(s)):
        s = s[: stutter.char_start] + s[stutter.word_start :]
    s = sanitize_paragraphs([s], _WER_SANITIZE_OPTIONS).clean_text.lower().replace("...", " ")
    s = _WER_STRIP_RE.sub(" ", s)
    words = [word.strip("'") for word in s.split() if word.strip("'")]
    # Whisper renders a fragment its own way ("IMA. Imagine", "Ev, evaluate"): drop any short word
    # that the next word starts with. Applied to both sides, so a real "no not" cancels out.
    return [
        word
        for i, word in enumerate(words)
        if not (
            i + 1 < len(words)
            and len(word) <= _MAX_FRAGMENT_LETTERS
            and len(word) < len(words[i + 1])
            and words[i + 1].startswith(word)
        )
    ]


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, 1):
        current = [i] + [0] * len(hypothesis)
        for j, hyp_word in enumerate(hypothesis, 1):
            current[j] = min(
                previous[j] + 1,  # deletion
                current[j - 1] + 1,  # insertion
                previous[j - 1] + (ref_word != hyp_word),  # substitution
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level Levenshtein distance between script and transcript, divided by the script's word count.

    Both sides go through :func:`normalise_for_wer`. An empty reference scores 0 against an empty
    transcript and 1 against anything else.
    """
    ref = normalise_for_wer(reference)
    hyp = normalise_for_wer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


# -- Expressiveness pass (per-chunk temperature) ---------------------------------------------------

# Feature weights, as signed deltas from the base temperature. Qwen3-TTS samples codec tokens at
# temperature 0.9 by default; slightly higher reads livelier, lower reads steadier.
TEMP_QUESTION_STEP = 0.035  # per sentence ending in "?"
TEMP_QUESTION_CAP = 0.07
TEMP_EXCLAMATION_STEP = 0.04  # per "!"
TEMP_EXCLAMATION_CAP = 0.06
TEMP_CUE_STEP = 0.015  # per rhetorical / emphatic cue
TEMP_CUE_CAP = 0.05
TEMP_HEADING_BONUS = 0.02  # a chunk that opens a section
# Number-word density -> delta, highest threshold first: calculations need a stable delivery.
# Kept mild: at a flat 0.9 the Learning Curves chapter read every figure correctly (Whisper WER
# 0.67%), and v2 re-checks each take with Whisper, so heavy cooling only made calculations flat.
TEMP_NUMBER_DENSITY_STEPS = ((0.25, -0.06), (0.15, -0.035), (0.08, -0.015))
TEMP_ENUMERATION_MIN = 2  # "First, ... Second, ..." in one chunk
TEMP_ENUMERATION_DELTA = -0.02
# Final delta = weights . (previous, own, next); a missing neighbour counts as the chunk itself.
TEMP_SMOOTHING = (0.2, 0.6, 0.2)

TEMP_CUES = (
    "here's", "imagine", "remember", "important", "notice", "trap", "great work", "welcome", "well,",
    "no.", "now,", "so,", "alright", "let's",
)  # fmt: skip
_CUE_RES = tuple(
    re.compile(rf"(?<![\w']){re.escape(cue)}" + (r"(?![\w'])" if cue[-1].isalpha() else ""), re.IGNORECASE)
    for cue in TEMP_CUES
)
_ENUMERATION_RE = re.compile(r"(?<![\w'])(?:First|Second|Third|Fourth|Fifth|Finally),")
_TEMP_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_DENSITY_NUMBER_WORDS = _NUMBER_WORDS | frozenset(
    """percent dollar dollars cent cents pound pounds euro euros yen half halves quarter quarters
    thirds fourths fifths tenths minus plus times equals""".split()
)


@dataclass
class TemperatureOptions:
    """Options for :func:`plan_temperatures` (see the ``TEMP_*`` constants for the feature weights).

    Attributes:
        base: Temperature of a neutral chunk.
        expressiveness: Scales every chunk's deviation from ``base`` (0 = flat, 2 = double).
        t_min: Lowest temperature handed out.
        t_max: Highest temperature handed out.
    """

    base: float = 0.9
    expressiveness: float = 1.0
    t_min: float = 0.72
    t_max: float = 1.05

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any] | None) -> Self:
        """Build options from project settings keys (``temperature_base``, ``expressiveness``, ...)."""
        names = {
            "temperature_base": "base",
            "expressiveness": "expressiveness",
            "temperature_min": "t_min",
            "temperature_max": "t_max",
        }
        values = {
            names[key]: float(value) for key, value in (settings or {}).items() if key in names and value is not None
        }
        return cls(**values)


@dataclass
class TemperatureChoice:
    """Temperature picked for one chunk, with a short human explanation."""

    value: float
    note: str


def _format_delta(delta: float) -> str:
    text = f"{delta:+.3f}".rstrip("0")
    return text[:-1] if text.endswith(".") else text


# Number-ish words that are usually prose on their own ("the one that", "half the team",
# "three times", "plus"). They only count toward number density inside a numeric run.
_AMBIGUOUS_NUMBER_WORDS = frozenset("one half halves quarter quarters times plus minus equals point".split())


def _numeric_token_count(words: list[str]) -> int:
    """Count tokens that are part of spoken numbers / calculations.

    A token counts when it is a digit string, or a number/unit word inside a run of at least two
    such words ("two hundred", "eighty percent", "sixty four"), or an unambiguous number word on
    its own ("four units"). Lone "one", "half", "times", ... are prose and do not count.
    """
    flags = [w.isdigit() or w.lower() in _DENSITY_NUMBER_WORDS for w in words]
    count = 0
    i = 0
    while i < len(words):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < len(words) and flags[j]:
            j += 1
        run = words[i:j]
        if len(run) >= 2:
            count += len(run)
        elif run[0].isdigit() or run[0].lower() not in _AMBIGUOUS_NUMBER_WORDS:
            count += 1
        i = j
    return count


def _chunk_features(text: str, kind: str) -> list[tuple[str, float]]:
    """Signed temperature deltas for one chunk, as (label, delta) pairs."""
    features: list[tuple[str, float]] = []
    questions = text.count("?")
    if questions:
        features.append(("questions", min(TEMP_QUESTION_CAP, TEMP_QUESTION_STEP * questions)))
    exclamations = text.count("!")
    if exclamations:
        features.append(("exclamations", min(TEMP_EXCLAMATION_CAP, TEMP_EXCLAMATION_STEP * exclamations)))
    cues = sum(len(pattern.findall(text)) for pattern in _CUE_RES)
    if cues:
        features.append(("emphatic", min(TEMP_CUE_CAP, TEMP_CUE_STEP * cues)))
    if kind == "heading":
        features.append(("section opener", TEMP_HEADING_BONUS))
    words = _TEMP_WORD_RE.findall(text)
    if words:
        density = _numeric_token_count(words) / len(words)
        for threshold, delta in TEMP_NUMBER_DENSITY_STEPS:
            if density >= threshold:
                features.append(("calc-heavy" if delta <= TEMP_NUMBER_DENSITY_STEPS[0][1] else "numbers", delta))
                break
    if len(_ENUMERATION_RE.findall(text)) >= TEMP_ENUMERATION_MIN:
        features.append(("enumeration", TEMP_ENUMERATION_DELTA))
    return features


def plan_temperatures(
    texts: list[str],
    kinds: list[str] | None = None,
    opts: TemperatureOptions | None = None,
) -> list[TemperatureChoice]:
    """Preset a sampling temperature per chunk so a long read is neither monotone nor erratic.

    Each chunk gets a signed delta from its own features (questions, exclamations, emphatic cues,
    section openers raise it; number-heavy calculations and enumerations lower it; see the
    ``TEMP_*`` constants). Deltas are smoothed with the neighbours (``TEMP_SMOOTHING``) to avoid
    abrupt jumps, scaled by ``expressiveness``, added to ``base``, clamped to ``[t_min, t_max]`` and
    rounded to 0.01.

    Args:
        texts: Chunk texts in reading order.
        kinds: Chunk kinds ("heading" / "body"), same length as ``texts``; defaults to all body.
        opts: Options; defaults to ``TemperatureOptions()``.

    Returns:
        One choice per chunk; ``note`` lists the chunk's own features ("questions +0.07,
        calc-heavy -0.07") or says "neutral".
    """
    opts = opts or TemperatureOptions()
    kinds = list(kinds) if kinds is not None else ["body"] * len(texts)
    if len(kinds) != len(texts):
        raise ValueError("texts and kinds must have the same length")
    low, high = min(opts.t_min, opts.t_max), max(opts.t_min, opts.t_max)

    features = [_chunk_features(text or "", kind or "body") for text, kind in zip(texts, kinds, strict=True)]
    own = [sum(delta for _, delta in feature) for feature in features]
    w_prev, w_own, w_next = TEMP_SMOOTHING
    choices = []
    for i, delta in enumerate(own):
        previous = own[i - 1] if i > 0 else delta
        following = own[i + 1] if i + 1 < len(own) else delta
        smoothed = w_prev * previous + w_own * delta + w_next * following
        value = round(min(high, max(low, opts.base + opts.expressiveness * smoothed)), 2)
        if features[i]:
            note = ", ".join(f"{label} {_format_delta(d)}" for label, d in features[i])
        elif abs(smoothed) >= 0.005:
            note = f"neutral, neighbours {_format_delta(round(smoothed, 3))}"
        else:
            note = "neutral"
        choices.append(TemperatureChoice(value=value, note=note))
    return choices


def _slugify(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()[:60] or "chapter"


def _parse_lexicon_args(items: list[str], parser: argparse.ArgumentParser) -> dict[str, str]:
    lexicon = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            parser.error(f"--lexicon expects WORD=SPOKEN, got {item!r}")
        lexicon[key.strip()] = value.strip()
    return lexicon


def main(argv: list[str] | None = None) -> int:
    """Command-line preview: per-chapter stats, plus clean text and chunk plans when ``--out`` is given."""
    parser = argparse.ArgumentParser(
        prog="python -m backend.utils.script_text",
        description="Preview how a zip of .docx scripts is split into chapters, cleaned and chunked for TTS.",
    )
    parser.add_argument("zip_path", help="zip of chapter folders, each holding one .docx script")
    parser.add_argument("--out", help="directory for <NN>-<title>.txt clean text and .json chunk plans")
    parser.add_argument("--stutter-style", choices=get_args(StutterStyle), default="drop")
    parser.add_argument("--no-numbers", action="store_true", help="do not spell out digits and symbols")
    parser.add_argument("--no-abbreviations", action="store_true", help="do not expand abbreviations")
    parser.add_argument("--no-headings", action="store_true", help="do not detect fused headings")
    parser.add_argument("--lexicon", action="append", default=[], metavar="WORD=SPOKEN")
    parser.add_argument("--target-chars", type=int, default=PlanOptions.target_chars)
    parser.add_argument("--min-chars", type=int, default=PlanOptions.min_chars)
    parser.add_argument("--max-chars", type=int, default=PlanOptions.max_chars)
    parser.add_argument("--temperature-base", type=float, default=TemperatureOptions.base)
    parser.add_argument(
        "--expressiveness",
        type=float,
        default=TemperatureOptions.expressiveness,
        help="scale of per-chunk temperature deviations (0 = flat)",
    )
    args = parser.parse_args(argv)

    sanitize_opts = SanitizeOptions(
        stutter_style=args.stutter_style,
        expand_numbers=not args.no_numbers,
        expand_abbreviations=not args.no_abbreviations,
        split_fused_headings=not args.no_headings,
        lexicon=_parse_lexicon_args(args.lexicon, parser),
    )
    plan_opts = PlanOptions(target_chars=args.target_chars, min_chars=args.min_chars, max_chars=args.max_chars)
    temperature_opts = TemperatureOptions(base=args.temperature_base, expressiveness=args.expressiveness)

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")

    try:
        chapters, zip_warnings = read_script_zip(args.zip_path)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    out_dir = Path(args.out) if args.out else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    total_words = 0
    total_seconds = 0.0
    total_chunks = 0
    for number, chapter in enumerate(chapters, 1):
        result = sanitize_paragraphs(chapter.paragraphs, sanitize_opts)
        chunks = plan_chunks(result.paragraphs, plan_opts)
        words = sum(chunk.words for chunk in chunks)
        seconds = sum(chunk.est_seconds for chunk in chunks)
        headings = sum(1 for p in result.paragraphs for s in p.sentences if s.is_heading)
        largest = max((chunk.chars for chunk in chunks), default=0)
        total_words += words
        total_seconds += seconds
        total_chunks += len(chunks)
        print(
            f"{number:>2}. {chapter.title[:52]:<52} {words:>6} words {len(chunks):>4} chunks "
            f"(max {largest:>3} chars) ~{seconds / 60:5.1f} min  {headings:>3} headings "
            f"{len(result.changes):>4} changes"
        )
        for warning in chapter.warnings + result.warnings:
            print(f"      ! {warning}")
        entry = {
            "number": number,
            "key": chapter.key,
            "title": chapter.title,
            "docx_names": chapter.docx_names,
            "words": words,
            "chunks": len(chunks),
            "est_seconds": round(seconds, 1),
            "headings": headings,
            "warnings": chapter.warnings + result.warnings,
            "removed_chars": result.removed_chars,
        }
        summary.append(entry)
        if out_dir is not None:
            stem = f"{number:02d}-{_slugify(chapter.title)}"
            (out_dir / f"{stem}.txt").write_text(result.clean_text + "\n", encoding="utf-8")
            temperatures = plan_temperatures(
                [chunk.text for chunk in chunks], [chunk.kind for chunk in chunks], temperature_opts
            )
            plan = {
                **entry,
                "changes": [asdict(change) for change in result.changes],
                "chunk_plan": [
                    {**asdict(chunk), "temperature": choice.value, "temperature_note": choice.note}
                    for chunk, choice in zip(chunks, temperatures, strict=True)
                ],
            }
            (out_dir / f"{stem}.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"{len(chapters)} chapters, {total_words} words, {total_chunks} chunks, "
        f"~{total_seconds / 3600:.1f} h of audio at {plan_opts.words_per_second} words/s"
    )
    for warning in zip_warnings:
        print(f"! {warning}")
    if out_dir is not None:
        (out_dir / "summary.json").write_text(
            json.dumps({"chapters": summary, "warnings": zip_warnings}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Wrote clean text and chunk plans to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
